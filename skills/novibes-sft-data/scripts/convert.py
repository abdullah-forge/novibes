"""convert: turns the 04-split train and valid files into chat messages and checks them against your benchmarks.

Usage: python convert.py                    dry run: schema and overlap gates; writes nothing
       python convert.py --apply            also write novibes/05L-sft-data/messages/{train,valid}.jsonl
Options: --ws DIR              workspace folder (default: novibes)
         --prompt FIELD        the target is plain text: build the user message from these fields (repeat; joined
                               by a blank line), e.g. --prompt instruction --prompt input for Alpaca-style data
         --merge-system        put the system message in front of the first user message (for chat templates
                               that drop or refuse a system role)
         --eval FILE           a benchmark you will report scores on (.jsonl, .csv or .tsv); repeat for more
         --drop-invalid        drop rows that do not fit the chat schema (listed in removed.jsonl)
         --drop-contaminated   drop rows that share a 13-word run with a benchmark item (listed in removed.jsonl)
The target column (role target in 01-audit) holds messages ([{role, content}]), ShareGPT turns ([{from, value}])
or, with --prompt, the ideal answer as text. Reads only the train and valid files the split receipt lists.
Then render with templates/render.py and check with preflight.py, which writes the receipt.
Exit: 0 ok | 1 a gate failed | 2 usage | 3 split receipt missing or stale
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chat as CH  # noqa: E402
import receipt as R  # noqa: E402
import table as T  # noqa: E402
import twins as TW  # noqa: E402

STAGE = "05L-sft-data"


def eval_index(paths) -> tuple[dict, list[dict]]:
    """({hash of a 13-word run: (file, line)}, one summary per file). See chat.index for what is left out."""
    # shortcut: every run of every item in memory (tens of MB for a 10k-item benchmark); hash to disk past that.
    items, stats = [], []
    for p in map(Path, paths):
        try:
            _, records, bad = T.read(p)
        except (OSError, ValueError, UnicodeDecodeError) as e:
            R.die(f"--eval {p.as_posix()}: {e}", R.USAGE)
        if bad:
            R.die(f"--eval {p.as_posix()}: line {bad[0][0]} {bad[0][1]}", R.USAGE)
        items += [((p.as_posix(), n), " ".join(s for v in row.values() for s in TW.strings(v))) for n, row in records]
        stats.append({"path": p.as_posix(), "sha256": R.sha256_file(p), "items": len(records)})
    index, unchecked = CH.index(items)
    lost = Counter(path for path, _ in unchecked)
    for s in stats:
        s["unchecked"] = lost[s["path"]]
    return index, stats


def split_files(ws: Path, stage: str = STAGE) -> tuple[dict, str]:
    """({train, valid: path} from the split receipt, the target column). Exits like every stage when blocked."""
    split_rec = R.require(ws, "04-split")[0]
    brief = json.loads((ws / "00-start" / "brief.json").read_text(encoding="utf-8"))
    if brief.get("track") != "llm":
        R.die(f"{R.skill(stage)} is for the llm track; this brief's track is {brief.get('track')!r}", R.USAGE)
    target = next((c for c, r in R.roles(ws).items() if r == "target"), None)
    if target is None:
        R.die("no column has role target in 01-audit/decisions.json", R.USAGE)
    return {Path(o["path"]).stem: ws.resolve().parent / o["path"] for o in split_rec["outputs"]
            if Path(o["path"]).stem in ("train", "valid")}, target


def convert(files: dict, target: str, prompts=(), merge_system: bool = False, index=None):
    """(kept {split: [(line, messages)]}, invalid [(split, line, reason)], hits [(split, line, words, (file, line))])."""
    kept, invalid, hits = {}, [], []
    for s, p in sorted(files.items()):
        cols, records, bad = T.read(p)
        if gone := [c for c in [target, *prompts] if c not in cols]:
            R.die(f"{p.name} has no column {', '.join(gone)} (columns: {', '.join(cols)})", R.USAGE)
        invalid += [(s, n, why) for n, why, _ in bad]
        kept[s] = []
        for n, row in records:
            msgs, problem = CH.to_messages(row, target, prompts, merge_system)
            if problem:
                invalid.append((s, n, problem))
            elif index and (hit := CH.overlap(msgs, index)):
                hits.append((s, n, *hit))
            else:
                kept[s].append((n, msgs))
    return kept, invalid, hits


def gates(kept, invalid, hits, evals, drop_invalid: bool, drop_contaminated: bool) -> list[dict]:
    rows = sum(len(m) for m in kept.values())
    return [
        R.gate("schema_valid", bool(kept.get("train")) and (not invalid or drop_invalid),
               "no training rows left" if not kept.get("train") else
               f"{len(invalid)} row(s) dropped with --drop-invalid (see removed.jsonl)" if invalid and drop_invalid
               else f"{len(invalid)} row(s) do not fit the chat schema; first: {invalid[0][0]} line {invalid[0][1]}: "
                    f"{invalid[0][2]}. Fix them upstream (novibes-clean) or rerun with --drop-invalid" if invalid
               else f"{rows} rows: one optional system message, then user and assistant take turns"),
        R.gate("no_eval_overlap", not hits or drop_contaminated,
               "no --eval file given: name the benchmarks you will report scores on (the test split is checked "
               "by the verdict)" if not evals else
               f"{len(hits)} row(s) dropped with --drop-contaminated (see removed.jsonl)" if hits and drop_contaminated
               else f"{len(hits)} row(s) share a 13-word run with a benchmark item; first: {hits[0][0]} line "
                    f"{hits[0][1]} = {hits[0][3][0]} line {hits[0][3][1]} ({hits[0][2]!r}). Remove them or rerun "
                    "with --drop-contaminated" if hits
               else f"no 13-word run shared with {sum(e['items'] - e['unchecked'] for e in evals)} of "
                    f"{sum(e['items'] for e in evals)} benchmark item(s) ({sum(e['unchecked'] for e in evals)} too "
                    "short or only shared wording, not checked)"),
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ws", default=R.NAME, help="workspace folder (default: %(default)s)")
    ap.add_argument("--prompt", action="append", default=[], metavar="FIELD", help="prompt field(s) for a text target")
    ap.add_argument("--merge-system", action="store_true", help="fold the system message into the first user turn")
    ap.add_argument("--eval", action="append", default=[], metavar="FILE", help="benchmark file to decontaminate against")
    ap.add_argument("--drop-invalid", action="store_true", help="drop rows that do not fit the chat schema")
    ap.add_argument("--drop-contaminated", action="store_true", help="drop rows that overlap a benchmark item")
    ap.add_argument("--apply", action="store_true", help="write the messages files")
    args = ap.parse_args()

    ws = Path(args.ws)
    files, target = split_files(ws)
    if missing := [e for e in args.eval if not Path(e).is_file()]:
        R.die(f"--eval: no such file: {', '.join(missing)}", R.USAGE)
    index, evals = eval_index(args.eval)
    kept, invalid, hits = convert(files, target, args.prompt, args.merge_system, index)
    gs = gates(kept, invalid, hits, evals, args.drop_invalid, args.drop_contaminated)
    passed = all(g["pass"] for g in gs)
    rows = {s: len(m) for s, m in kept.items()}
    print(f"{R.skill(STAGE)} convert: {'apply' if args.apply else 'dry run (nothing written)'}  (target: {target}"
          f"{', prompt: ' + ' + '.join(args.prompt) if args.prompt else ''}{', system merged' if args.merge_system else ''})")
    print("  rows kept: " + ", ".join(f"{s} {n}" for s, n in rows.items())
          + f"; schema problems {len(invalid)}; benchmark overlaps {len(hits)}")
    for e in evals:
        print(f"  benchmark {e['path']}: {e['items']} item(s), {e['unchecked']} too short or only shared wording "
              "to check")
    for why, count in Counter(w for _, _, w in invalid).most_common(5):
        print(f"  schema: {count} x {why}")
    for g in gs:
        print(f"  {'ok  ' if g['pass'] else 'FAIL'} {g['id']:<16} {g['detail']}")
    if not args.apply or not passed:
        print(f"next: {'run convert.py --apply with the same options' if passed else 'fix the problem above and rerun the dry run'}"
              if not args.apply else "nothing written: fix the problem above first")
        return R.OK if passed else R.GATE_FAILED
    out = ws / STAGE
    for s, msgs in kept.items():
        path = out / "messages" / f"{s}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes("".join(json.dumps({"row": n, "messages": m}, ensure_ascii=False) + "\n" for n, m in msgs).encode("utf-8"))
    removed = [{"split": s, "line": n, "reason": why} for s, n, why in invalid] + \
              [{"split": s, "line": n, "reason": "benchmark overlap", "words": w, "eval": e[0], "eval_line": e[1]}
               for s, n, w, e in hits]
    (out / "removed.jsonl").write_bytes("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in removed).encode("utf-8"))
    R.write_json(out / "convert.json", {"target": target, "prompt": args.prompt, "merge_system": args.merge_system,
                                        "drop_invalid": args.drop_invalid, "drop_contaminated": args.drop_contaminated,
                                        "evals": evals, "rows": rows,
                                        "removed": {"invalid": len(invalid), "contaminated": len(hits)}})
    print(f"wrote {(out / 'messages').as_posix()}/{{{','.join(kept)}}}.jsonl and convert.json (no receipt yet)")
    print("next: python templates/render.py --model MODEL --max-length N (in the training environment), then "
          "preflight.py")
    return R.OK


if __name__ == "__main__":
    sys.exit(main())
