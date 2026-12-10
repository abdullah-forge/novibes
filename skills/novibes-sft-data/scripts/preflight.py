"""preflight: checks every rendered row token by token before GPU time is spent, then writes the sft-data receipt.

Usage: python preflight.py               dry run: every gate, plus 3 samples with their loss mask; writes nothing
       python preflight.py --apply       also write preflight.json and the receipt
Options: --ws DIR             workspace folder (default: novibes)
         --waive GATE=REASON  accept a failing gate on purpose (truncated_under_1pct only); the reason is recorded
Reads 05L-sft-data/messages and convert.json (from convert.py), render/{train,valid}.jsonl and render.json (from
templates/render.py, or your own renderer writing the same fields). It converts the split files again and
compares, so the messages hold only 04-split train and valid rows. In the samples, [[...]] marks trained tokens.
Exit: 0 ok | 1 a gate failed | 2 usage (nothing converted or rendered yet) | 3 split receipt missing or stale
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from bisect import bisect_left, bisect_right
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convert as C  # noqa: E402
import receipt as R  # noqa: E402

STAGE = C.STAGE
WAIVABLE = ("truncated_under_1pct",)
TRUNCATED = 0.01
MARKER = re.compile(r"<\|[\w.-]{1,40}\|>|<(?:start|end)_of_turn>|\[/?INST\]|</?s>")
FOREIGN = ("<|", "<start_of_turn>", "<end_of_turn>")  # only special tokens look like this; [INST] may be plain text
ORDER = ("schema_valid", "no_eval_overlap", "messages_come_from_split", "render_matches_messages",
         "every_message_rendered", "markers_are_single_tokens", "one_bos", "eos_labelled", "assistant_only_loss",
         "every_row_trains", "truncated_under_1pct")


# ---- the render rule: render.py labels with these, preflight checks with them ----

def digest(msgs: list) -> str:
    return hashlib.sha256(json.dumps(msgs, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def locate(text: str, offs: list, msgs: list) -> list:
    """[(start, end) or None]: where each message's text (trimmed) sits in the rendered text, found in order.
    An occurrence counts only if no token runs across its edges into template text, so the answer "a" is not
    found inside the role name "assistant"."""
    starts = [a for a, _ in offs]

    def edge(p, start):  # the token that starts last before p is the one that could run across p
        k = bisect_left(starts, p) - 1
        a, b = offs[k] if k >= 0 else (p, p)
        return not a < p < b or (text[a:p] if start else text[p:b]).isspace()

    out, cur = [], 0
    for m in msgs:
        want = m["content"].strip()
        at = text.find(want, cur)
        while at >= 0 and not (edge(at, True) and edge(at + len(want), False)):
            at = text.find(want, at + 1)
        out.append(None if at < 0 else (at, at + len(want)))
        cur = cur if at < 0 else at + len(want)
    return out


def turns(text: str, ids: list, offs: list, msgs: list, stops, where=None) -> list[tuple]:
    """(first token, last token, stop token or None, ran out) for each assistant message found in the text. The
    stop token is the first id in stops after its text and before the next message; ran out: the tokens ended
    before the next message did (a truncated row)."""
    where = locate(text, offs, msgs) if where is None else where
    starts, ends = [a for a, _ in offs], [b for _, b in offs]
    out = []
    for k, (m, span) in enumerate(zip(msgs, where)):
        if m["role"] != "assistant" or span is None:
            continue
        i, j = bisect_right(ends, span[0]), bisect_left(starts, span[1]) - 1
        if i > j:
            continue  # none of its text is left
        limit = next((s[0] for s in where[k + 1:] if s), len(text))
        stop, p = None, j + 1
        while p < len(ids) and starts[p] < limit:
            if ids[p] in stops:
                stop = p
                break
            p += 1
        out.append((i, j, stop, stop is None and p == len(ids)))
    return out


def labels(text: str, ids: list, offs: list, msgs: list, stops) -> list[int]:
    """An assistant message's tokens, and the template tokens after it up to and including its stop token, keep
    their id (the loss counts there); every other token is -100."""
    return mask(ids, turns(text, ids, offs, msgs, stops))


def mask(ids: list, tt: list) -> list[int]:
    want = [-100] * len(ids)
    for i, j, stop, _ in tt:
        end = (j if stop is None else stop) + 1
        want[i:end] = ids[i:end]
    return want


# ---- checks ----

def shape(r: dict, i: int, msgs: list, max_length: int) -> str | None:
    """Why a rendered row cannot be checked against messages[i], or None."""
    if not isinstance(r, dict) or r.get("row") != i or r.get("messages_sha256") != digest(msgs):
        return "it is not a row rendered from these messages (convert.py ran again?); rerun render.py"
    ids, lab, offs, text, n = (r.get(k) for k in ("input_ids", "labels", "offsets", "text", "length"))
    ints = lambda v: isinstance(v, list) and all(type(x) is int for x in v)  # noqa: E731
    if not (isinstance(text, str) and type(n) is int and ints(ids) and ints(lab) and isinstance(offs, list)
            and all(isinstance(o, list) and len(o) == 2 and ints(o) for o in offs)):
        return "it lacks text, input_ids, labels, offsets or length"
    if not len(ids) == len(lab) == len(offs) == min(n, max_length):
        return f"input_ids, labels and offsets must each hold min(length, {max_length}) tokens"
    return None


def problems(r: dict, msgs: list, head: dict, stops: set) -> dict:
    """{gate id: what is wrong} for one rendered row."""
    text, ids, offs, lab = r["text"], r["input_ids"], r["offsets"], r["labels"]
    out, cut = {}, r["length"] > len(ids)
    where = locate(text, offs, msgs)
    if None in where:
        k = where.index(None)
        out["every_message_rendered"] = (f"message {k + 1} ({msgs[k]['role']}) is not in the rendered text: the "
                                         "template dropped, moved or changed it" + (
                                             " (try convert.py --merge-system)" if msgs[0]["role"] == "system" else ""))
    content = [s for s in where if s]
    at = {a: p for p, (a, b) in enumerate(offs) if b > a}
    for mt in MARKER.finditer(text, 0, offs[-1][1] if offs else 0):
        s, e = mt.span()
        if any(a <= s < b for a, b in content):
            continue
        known, p = head["markers"].get(mt.group()), at.get(s)
        if known is None and mt.group().startswith(FOREIGN):
            out["markers_are_single_tokens"] = (f"the template writes {mt.group()} but this tokenizer has no such "
                                                "token: the chat template is from another model")
            break
        if known is not None and (p is None or offs[p][1] != e or ids[p] != known):
            out["markers_are_single_tokens"] = f"{mt.group()} is split into several tokens instead of id {known}"
            break
    bos = head.get("bos_id")
    if bos is not None and ids[:2] == [bos, bos]:
        out["one_bos"] = "BOS twice at the start (the template writes it and the tokenizer added another)"
    tt = turns(text, ids, offs, msgs, stops, where)
    for i, j, stop, ran_out in tt:
        if stop is None and not (ran_out and cut):
            out["eos_labelled"] = "no stop token after an assistant answer: the model would not learn to stop"
            break
        if stop is not None and lab[stop] != ids[stop]:
            out["eos_labelled"] = "the stop token after an assistant answer is masked (-100): it is never learned"
            break
    trained = [p for p, v in enumerate(lab) if v != -100]
    if not trained:
        out["every_row_trains"] = "no token is trained" + (" (the answer starts after max_length)" if cut else "")
    elif any(lab[p] != ids[p] for p in trained):
        shifted = all(p + 1 < len(ids) and lab[p] == ids[p + 1] for p in trained)
        out["assistant_only_loss"] = ("labels are shifted by one (labels[i] = input_ids[i+1]); keep them aligned "
                                      "with input_ids, the trainer shifts them" if shifted else
                                      "some labels are not the id of their own token")
    else:
        want = mask(ids, tt)
        stop_at = {t[2] for t in tt}
        extra = [p for p in trained if want[p] == -100]
        lost = [p for p, v in enumerate(want) if v != -100 and lab[p] == -100 and p not in stop_at]
        if extra:
            a, b = offs[extra[0]]
            out["assistant_only_loss"] = (f"{len(extra)} prompt or template token(s) are trained, first "
                                          f"{text[a:b]!r}: the model would learn to write the user's side")
        elif lost:
            out["assistant_only_loss"] = f"{len(lost)} answer token(s) are not trained"
    return out


def sample(r: dict, width: int = 700) -> str:
    """The rendered text with [[...]] around trained tokens; long rows keep their start and end."""
    text, offs, lab = r["text"], r["offsets"], r["labels"]
    spans, p = [], 0
    while p < len(lab):
        if lab[p] == -100:
            p += 1
            continue
        q = p
        while q + 1 < len(lab) and lab[q + 1] != -100:
            q += 1
        spans.append((offs[p][0], offs[q][1]))
        p = q + 1
    end = offs[-1][1] if offs else 0
    out, cur = [], 0
    for a, b in spans:
        out += [text[cur:a], "[[", text[a:b], "]]"]
        cur = b
    shown = "".join(out) + text[cur:end] + (f" <<cut at max_length: {r['length'] - len(lab)} more tokens>>"
                                            if r["length"] > len(lab) else "")
    return shown if len(shown) <= 2 * width else shown[:width] + " <<...>> " + shown[-width:]


def lines(path: Path):
    """Each non-blank line as JSON (the raw text if it is not JSON), read one at a time: rendered rows are big."""
    with open(path, encoding="utf-8") as f:
        for x in f:
            if x.strip():
                try:
                    yield json.loads(x)
                except ValueError:
                    yield x


def percentile(values: list, q: float) -> int:
    s = sorted(values)
    return s[min(len(s) - 1, int(q * len(s)))] if s else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ws", default=R.NAME, help="workspace folder (default: %(default)s)")
    ap.add_argument("--waive", action="append", default=[], metavar="GATE=REASON", help="accept a failing gate")
    ap.add_argument("--apply", action="store_true", help="write preflight.json and the receipt")
    args = ap.parse_args()
    waived = R.waivers(args.waive, WAIVABLE)

    ws = Path(args.ws)
    files, _ = C.split_files(ws)
    out = ws / STAGE
    try:
        conv = json.loads((out / "convert.json").read_text(encoding="utf-8"))
        head = json.loads((out / "render.json").read_text(encoding="utf-8"))
        msgs = {s: list(lines(out / "messages" / f"{s}.jsonl")) for s in files}
        if gone := [s for s in files if not (out / "render" / f"{s}.jsonl").is_file()]:
            raise OSError(f"no render/{gone[0]}.jsonl")
    except (OSError, ValueError) as e:
        R.die(f"cannot read the sft-data files ({e}): run convert.py --apply, then templates/render.py", R.USAGE)
    max_length, stops = head.get("max_length"), head.get("stop_ids")
    if not (type(max_length) is int and max_length > 0 and isinstance(stops, list) and isinstance(head.get("markers"), dict)):
        R.die("render.json needs max_length, stop_ids and markers (write it with templates/render.py)", R.USAGE)
    stops = set(stops)

    changed = [e["path"] for e in conv["evals"] if not Path(e["path"]).is_file()
               or R.sha256_file(e["path"]) != e["sha256"]]
    index = C.eval_index([e["path"] for e in conv["evals"]])[0] if conv["evals"] and not changed else {}
    kept, invalid, hits = C.convert(files, conv["target"], conv["prompt"], conv["merge_system"], index)
    gates = C.gates(kept, invalid, hits, conv["evals"], conv["drop_invalid"], conv["drop_contaminated"])
    if changed:
        gates[1] = R.gate("no_eval_overlap", False, f"benchmark file(s) changed or gone since convert.py: "
                          f"{', '.join(changed)}; rerun convert.py")
    files_msgs = {s: [m.get("messages") if isinstance(m, dict) else m for m in rows] for s, rows in msgs.items()}
    differ = [s for s in files if [(m.get("row"), m.get("messages")) if isinstance(m, dict) else m
                                   for m in msgs[s]] != kept.get(s)]
    gates.append(R.gate("messages_come_from_split", not differ,
                        f"messages/{differ[0]}.jsonl is not what convert.py makes from the split's {differ[0]} file "
                        "(edited, or the split changed): rerun convert.py --apply and render.py" if differ else
                        "the messages are exactly the split's train and valid rows, converted"))

    found, counts, lengths, total, trained, samples = {}, Counter(), [], 0, Counter(), []
    for s in sorted(set(files) - set(differ)):  # rows that are not the split's are not worth rendering checks
        n = len(files_msgs[s])
        pick = {0, n // 2, n - 1} if s == "train" else set()
        rows = 0
        for i, r in enumerate(lines(out / "render" / f"{s}.jsonl")):
            rows += 1
            if i >= n:
                continue
            m = files_msgs[s][i]
            total += 1
            if why := shape(r, i, m, max_length):
                counts["render_matches_messages"] += 1
                found.setdefault("render_matches_messages", (s, i, why))
                continue
            if i in pick:
                samples.append((i, r))
            lengths.append(r["length"])
            trained[s] += sum(v != -100 for v in r["labels"])
            counts["truncated_under_1pct"] += r["length"] > max_length
            counts["no_bos"] += head.get("bos_id") is not None and r["input_ids"][:1] != [head["bos_id"]]
            for gid, why in problems(r, m, head, stops).items():
                counts[gid] += 1
                found.setdefault(gid, (s, i, why))
        if rows != n:
            found["render_matches_messages"] = (s, None, f"render/{s}.jsonl has {rows} rows, messages has {n}: "
                                                         "rerun render.py")
    for gid in ORDER[3:-1]:
        unchecked = f" (not checked for {', '.join(differ)}: see messages_come_from_split)" if differ else ""
        s, i, why = found.get(gid, (None, None, OK_TEXT[gid] + unchecked))
        gates.append(R.gate(gid, gid not in found, why if i is None else f"{counts[gid]} row(s); first, {s} row "
                                                                         f"{i}: {why}"))
    share = counts["truncated_under_1pct"] / total if total else 0
    gates.append(R.gate("truncated_under_1pct", share <= TRUNCATED,
                        f"{counts['truncated_under_1pct']} of {total} rows ({share:.1%}) are longer than max_length "
                        f"{max_length}: raise --max-length, shorten or drop long rows, or waive with a reason"
                        if share > TRUNCATED else f"{counts['truncated_under_1pct']} of {total} rows ({share:.1%}) "
                        f"cut at max_length {max_length}"))
    notes = R.waive(gates, waived)
    passed = all(g["pass"] for g in gates)
    if counts["no_bos"]:
        notes.append(f"{counts['no_bos']} row(s) do not start with BOS (id {head['bos_id']}): fine if the chat "
                     "template never writes one, as inference will not either")
    print(f"{R.skill(STAGE)} preflight: {'apply' if args.apply else 'dry run (nothing written)'}  (tokenizer: "
          f"{head.get('tokenizer')}, max_length {max_length})")
    print(f"  rows: " + ", ".join(f"{s} {len(rows)}" for s, rows in files_msgs.items()) + f"; tokens p50 "
          f"{percentile(lengths, 0.5)}, p95 {percentile(lengths, 0.95)}, max {max(lengths, default=0)}; trained "
          f"tokens: " + ", ".join(f"{s} {n}" for s, n in sorted(trained.items())))
    for k, r in samples if "render_matches_messages" not in found else []:
        print(f"  --- sample: train row {k} ([[...]] is trained) ---")
        print("    " + sample(r).replace("\n", "\n    "))
    for g in gates:
        print(f"  {'ok  ' if g['pass'] else 'FAIL'} {g['id']:<26} {g['detail']}")
    for note in notes:
        print(f"  note: {note}")
    if not args.apply:
        print(f"next: {'run preflight.py --apply' if passed else 'fix the problem above, render again and rerun the dry run'}")
        return R.OK if passed else R.GATE_FAILED

    outputs = [out / "messages" / f"{s}.jsonl" for s in sorted(files)] + [out / "convert.json"] + \
              [out / "render" / f"{s}.jsonl" for s in sorted(files)] + [out / "render.json"]
    outputs += [out / "removed.jsonl"] if (out / "removed.jsonl").exists() else []
    if passed:
        outputs.append(R.write_json(out / "preflight.json", {
            "tokenizer": head.get("tokenizer"), "chat_template_sha256": head.get("chat_template_sha256"),
            "max_length": max_length, "rows": {s: len(r) for s, r in files_msgs.items()},
            "tokens": {"p50": percentile(lengths, 0.5), "p95": percentile(lengths, 0.95),
                       "p99": percentile(lengths, 0.99), "max": max(lengths, default=0)},
            "truncated": counts["truncated_under_1pct"], "trained_tokens": dict(trained),
            "waivers": {g["id"]: g["waived"] for g in gates if g.get("waived")}}))
    rec = R.write_receipt(ws, STAGE, gates, inputs=[*files.values(), *[e["path"] for e in conv["evals"]
                                                                        if Path(e["path"]).is_file()]],
                          outputs=outputs, upstream=["04-split"],
                          metrics={"rows": {s: len(r) for s, r in files_msgs.items()}, "max_length": max_length,
                                   "truncated": counts["truncated_under_1pct"], "tokenizer": head.get("tokenizer"),
                                   "waived": [g["id"] for g in gates if g.get("waived")]})
    print(f"receipt: {(out / 'RECEIPT.json').as_posix()} (status: {rec['status']})")
    if rec["status"] != "pass":
        return R.GATE_FAILED
    print(f"next: {R.skill('06L-ft-plan')}. The trainer reads render/train.jsonl as it is and never applies a chat "
          "template itself, so these checked tokens are the ones that train.")
    return R.OK


OK_TEXT = {
    "render_matches_messages": "every rendered row matches its messages, with ids, labels and offsets aligned",
    "every_message_rendered": "every message's text is in its rendered row, in order",
    "markers_are_single_tokens": "every chat marker in the template is one special token of this tokenizer",
    "one_bos": "no row starts with a doubled BOS",
    "eos_labelled": "every assistant answer ends in a stop token that is trained",
    "assistant_only_loss": "only assistant answers and their stop tokens are trained",
    "every_row_trains": "every row trains at least one token",
}

if __name__ == "__main__":
    sys.exit(main())
