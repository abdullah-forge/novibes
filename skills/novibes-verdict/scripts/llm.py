"""verdict for fine-tunes ("Reviewer 2"): the tuned model against its own base on valid, then the sealed test set,
opened once: a 13-word check of train against test, and base vs tuned with a paired interval. The ruling is
computed here, from numbers, never by the agent.

Usage: python llm.py --python EXE            dry run: base and tuned answers on valid; the test set stays sealed
       python llm.py --python EXE --apply    then the test set (opened once, logged), the ruling and VERDICT.md
Options: --ws DIR              workspace folder (default: novibes)
         --python EXE          the training environment's Python (it runs the trainer's --generate mode)
         --claimed NUMBER      the score that was reported, shown next to the honest one on the card
         --waive GATE=REASON   accept test_opened_once on purpose; the reason goes on the card
Answers come from the trainer the 07L-ft-run receipt hashed, greedy, at most plan.max_new_tokens, for the last
assistant message of each conversation. The brief's metric scores each answer against the reference: exact_match
(the same words after case, width and punctuation are folded) or token_f1 (word overlap). Intervals are paired
bootstraps of tuned minus base, resampling the brief's entity_key, so one customer's many chats count once.
Exit: 0 SHIP | 1 DON'T SHIP or INCONCLUSIVE | 2 usage | 3 an upstream receipt is missing or stale
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import answers as A  # noqa: E402
import chat as CH  # noqa: E402
import claims as C  # noqa: E402
import receipt as R  # noqa: E402
import referee as RF  # noqa: E402
import svg  # noqa: E402
import table as T  # noqa: E402
import vault as V  # noqa: E402
import verdict as VD  # noqa: E402

STAGE, UPSTREAM = "09-verdict", "07L-ft-run"
ATTACKS = ("prompts_match_training", "tuned_beats_base", "no_train_test_overlap")
COMMON = 0.05  # a 13-word run in this share of train rows is the data's own wording


def compare(metric: str, items: list, base: dict, tuned: dict) -> dict:
    refs, units = [it["ref"] for it in items], [it["unit"] for it in items]
    sb = [A.score(metric, base[it["id"]]["text"], r) for it, r in zip(items, refs)]
    st = [A.score(metric, tuned[it["id"]]["text"], r) for it, r in zip(items, refs)]
    return {"items": len(items), "units": len(set(units)), "tuned": A.interval(st, units), "base": A.interval(sb, units),
            "gain": A.interval([t - b for t, b in zip(st, sb)], units)}


def said(c: dict) -> str:
    t, b, g = c["tuned"], c["base"], c["gain"]
    return (f"tuned {t[0]} vs base {b[0]}, gain {g[0]:+} [{g[1]}, {g[2]}] over {c['items']} answers from "
            f"{c['units']} units")


def contamination(train: list, test: list) -> tuple[list, int]:
    """([(train row, test item, the shared 13 words)], test items that cannot be checked). A run is common wording
    (a greeting, a canned reply), not a copy, when 3 or more test items have it, or 3 or more train rows and at
    least COMMON of them: a small test set cannot show on its own that a phrase is everywhere."""
    grams = lambda msgs: set(CH.runs(CH.words(" ".join(m["content"] for m in msgs))))  # noqa: E731
    te = [(key, grams(msgs)) for key, msgs in test]
    seen = Counter(h for _, g in te for h in g)
    used = Counter(h for _, msgs in train for h in grams(msgs) & seen.keys())  # counts only test runs: small
    common = max(CH.TEMPLATE, COMMON * len(train))
    idx, unchecked = {}, 0
    for key, g in te:
        own = [h for h in g if seen[h] < CH.TEMPLATE and used[h] < common]
        unchecked += not own
        for h in own:
            idx.setdefault(h, key)
    return [(row, hit[1], hit[0]) for row, msgs in train if (hit := CH.overlap(msgs, idx))], unchecked


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ws", default=R.NAME, help="workspace folder (default: %(default)s)")
    ap.add_argument("--python", required=True, help="the training environment's Python")
    ap.add_argument("--claimed", help="the reported score, e.g. 0.62")
    ap.add_argument("--apply", action="store_true", help="open the test set (once, logged) and write the verdict")
    ap.add_argument("--waive", action="append", default=[], metavar="GATE=REASON")
    args = ap.parse_args()
    waivers = R.waivers(args.waive, ("test_opened_once",))
    if args.claimed is not None and not C.NUMBER.fullmatch(args.claimed):
        R.die(f"--claimed {args.claimed!r}: give the number as it was reported, e.g. 0.62 or 62%", R.USAGE)

    ws = Path(args.ws)
    run_rec = R.require(ws, UPSTREAM)[0]
    root = ws.resolve().parent
    brief = json.loads((ws / "00-start" / "brief.json").read_text(encoding="utf-8"))
    metric = A.metric(brief)
    trainer = root / run_rec["inputs"][0]["path"]
    conv = json.loads((ws / "05L-sft-data" / "convert.json").read_text(encoding="utf-8"))
    valid, valid_file = A.valid_items(ws, brief)

    gates, out = [], {"ruling": None, "metric": metric, "claimed": args.claimed, "valid": None, "test": None}
    tmp = Path(tempfile.mkdtemp(prefix=f"{R.NAME}-verdict-"))  # outside the project; removed below
    try:
        gen = A.Answers(args.python, trainer, ws, tmp)
        base_v, tuned_v = gen(valid, "--base"), gen(valid)
        out["valid"] = compare(metric, valid, base_v, tuned_v)
        off = [it["id"] for it in valid if tuned_v[it["id"]].get("prefix_ok") is False]
        gates.append(R.gate("prompts_match_training", not off,
                            f"{len(off)} of {len(valid)} valid prompts are rendered at inference in a way the training "
                            f"text does not start with (first: {off[0]}): the chat template adds or drops something "
                            "(a system line, a thinking block) between training and use" if off else
                            "every inference prompt is the start of its training text"))
        g = out["valid"]["gain"]
        gates.append(R.gate("tuned_beats_base", g[1] > 0,
                            f"valid: {said(out['valid'])}: the interval reaches 0, so the fine-tune is not shown to "
                            "help over the base model with the same prompt" if g[1] <= 0 else f"valid: {said(out['valid'])}"))
        events = R.ledger_read(ws)[0]
        since = max((i for i, e in enumerate(events) if e.get("event") == "receipt" and e.get("stage") == "04-split"),
                    default=-1)
        before = sum(1 for e in events[since + 1:] if e.get("event") == "unseal")
        gates.append(R.gate("test_opened_once", not before, f"the test set was opened {before}x before this verdict: "
                            "choices made after a look may fit it" if before else "no open before this verdict"))
        gates.append(RF.gate(ws))
        notes = R.waive(gates, waivers)

        if args.apply and all(g["pass"] for g in gates if g["id"] in (*ATTACKS, "referee_locked")):
            vault = json.loads((ws / "04-split" / "vault.json").read_text(encoding="utf-8"))
            try:
                plain = V.unseal(vault, V.workspace_key(ws))
            except (LookupError, ValueError) as e:
                R.die(f"cannot open the test set: {e}", R.GATE_FAILED)
            R.ledger_append(ws, {"event": "unseal", "reason": R.skill(STAGE), "out": "memory",
                                 "sha256": hashlib.sha256(plain).hexdigest()})
            rows = T.parse(io.StringIO(plain.decode("utf-8-sig"), newline=""), vault["format"], "test")[1]
            conv_test = [(n, row, CH.to_messages(row, conv["target"], conv["prompt"], conv["merge_system"])) for n, row in rows]
            ok = [(n, row, m) for n, row, (m, problem) in conv_test if not problem]
            test = A.items(ok, brief.get("entity_key"), False, "t")
            train = [(r["row"], r["messages"]) for r in map(json.loads, (ws / "05L-sft-data" / "messages" / "train.jsonl")
                                                             .read_text(encoding="utf-8").splitlines())]
            hits, unchecked = contamination(train, [(it["id"], m) for it, (_, _, m) in zip(test, ok)])
            out["test"] = {"rows": len(rows), "scored": len(test), "unchecked": unchecked, "overlap": len(hits)}
            gates.append(R.gate("no_train_test_overlap", not hits,
                                f"{len(hits)} train row(s) share a 13-word run with a test item; first: train row "
                                f"{hits[0][0]} and test item {hits[0][1]} ({hits[0][2]!r}). The test score would "
                                "reward memorising: remove those rows upstream (scrub, split), and expect this "
                                "verdict to count as a second open" if hits else
                                f"no 13-word run of {len(test) - unchecked} test items in train ({unchecked} too "
                                "short or only shared wording, not checked)"))
            if not hits and test:
                out["test"].update(compare(metric, test, gen(test, "--base"), gen(test)))
                g = out["test"]["gain"]
                gates.append(R.gate("beats_base_on_test", g[1] > 0, f"test: {said(out['test'])}"
                                    + ("" if g[1] > 0 else ": the interval reaches 0")))
            elif not test:
                gates.append(R.gate("beats_base_on_test", False, "no test row converts to a conversation"))
        (ws / STAGE).mkdir(parents=True, exist_ok=True)
        if args.apply:
            (ws / STAGE / "valid_answers.jsonl").write_text("".join(
                json.dumps({"id": it["id"], "base": base_v[it["id"]]["text"], "tuned": tuned_v[it["id"]]["text"]},
                           ensure_ascii=False) + "\n" for it in valid), encoding="utf-8")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    out["gates"], out["opened"] = gates, before + (out["test"] is not None)
    out["waivers"] = VD.upstream_waivers(ws, brief) + [f"{STAGE} {g['id']}: {g['waived']}" for g in gates if g.get("waived")]
    print(f"Reviewer 2 on the fine-tune ({metric}, {gen.calls} answer runs)")
    for g in gates:
        print(f"  {'ok  ' if g['pass'] else 'FAIL'} {g['id']}: {g['detail']}")
    for n in notes:
        print(f"  note: {n}")
    if not args.apply:
        ok = all(g["pass"] for g in gates)
        print("test set: still sealed\nnext: " + ("run llm.py --apply with the same options; it opens the test set once"
                                                 if ok else "fix the problem above and rerun the dry run"))
        return R.OK if ok else R.GATE_FAILED
    out["ruling"] = ruling(gates, out["test"])
    card = card_text(out)
    outputs = [R.write_json(ws / STAGE / "verdict.json", out), ws / STAGE / "VERDICT.md", ws / STAGE / "valid_answers.jsonl"]
    outputs[1].write_text(card, encoding="utf-8")
    outputs += svg.write(ws, out)
    rec = R.write_receipt(ws, STAGE, gates, upstream=[UPSTREAM], outputs=outputs,
                          inputs=[trainer, ws / "04-split" / "vault.json", valid_file,
                                  ws / "05L-sft-data" / "messages" / "train.jsonl"],
                          metrics={"ruling": out["ruling"], "metric": metric, "opened": out["opened"],
                                   **({"test": out["test"]["tuned"][0], "test_base": out["test"]["base"][0]}
                                      if out["test"] and "tuned" in out["test"] else {}),
                                   "waived": [g["id"] for g in gates if g.get("waived")]})
    print(f"\n{card}\nreceipt: {(ws / STAGE / 'RECEIPT.json').as_posix()} (status: {rec['status']})")
    if out["ruling"] == "SHIP":
        print(f"next: {R.skill('10-ship')}. Report numbers only as VERDICT.md gives them; check a report with "
              "scripts/claims.py.")
        return R.OK
    return R.GATE_FAILED


def ruling(gates: list, test: dict | None) -> str:
    """SHIP: every gate passed. DON'T SHIP: an attack broke it, or on the test set it is no better than its base.
    INCONCLUSIVE: anything else (the test opened more than once, or a gain whose interval reaches 0)."""
    failed = {g["id"] for g in gates if not g["pass"]}
    if not failed:
        return "SHIP"
    if failed & set(ATTACKS) or (test and "gain" in test and test["gain"][0] <= 0):
        return "DON'T SHIP"
    return "INCONCLUSIVE"


def card_text(out: dict) -> str:
    r, m, t, v, claimed = out["ruling"], out["metric"], out["test"], out["valid"], out["claimed"]
    says = f"Reviewer 2 is not impressed by your {claimed}." if claimed and r == "DON'T SHIP" else VD.SAYS[r]
    rows = []
    if claimed:
        honest = [x for x in ((t or {}).get("tuned", [None])[0], v["tuned"][0]) if x is not None]
        rows.append(("Claimed", claimed if C.matches(*C.claim(claimed), honest) else f"~~{claimed}~~ (no receipt)", ""))
    if t and "tuned" in t:
        rows += [(f"Tuned on test (opened {out['opened']}x)", t["tuned"][0], t["tuned"][1:]),
                 ("Base model on test", t["base"][0], t["base"][1:]), ("Gain on test", f"{t['gain'][0]:+}", t["gain"][1:])]
    else:
        rows.append(("Test score", "not opened: an attack failed, so the sealed test set waits" if t is None else
                     "not scored: train overlaps the test set" if t.get("overlap") else "not scored", ""))
    rows += [("Tuned on valid", v["tuned"][0], v["tuned"][1:]), ("Base model on valid", v["base"][0], v["base"][1:]),
             ("Gain on valid", f"{v['gain'][0]:+}", v["gain"][1:])]
    lines = [f"# Reviewer 2: {r}", "", f"> {says}", "", f"| {m} | score | 95% CI |", "|---|---|---|",
             *[f"| {a} | {b} | {list(c) if c != '' else ''} |" for a, b, c in rows], "", "## Gates", ""]
    lines += [f"- {'ok' if g['pass'] else '**FAIL**'} `{g['id']}`: {g['detail']}" for g in out["gates"]]
    if out["opened"] > 1:
        lines += ["", f"**The test set was opened {out['opened']} times since the split.** Choices made after an "
                      "earlier look may fit it, so this score is optimistic."]
    lines += ["", "## Waivers", "", *([f"- {w}" for w in out["waivers"]] or ["none"]), "",
              f"Every number comes from {R.NAME}/{STAGE}/verdict.json, recomputed here from the models' answers. "
              "Check a report or README against the receipts with scripts/claims.py.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
