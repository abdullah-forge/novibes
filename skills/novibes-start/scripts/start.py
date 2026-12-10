"""Start stage: brief check + live hardware probe + raw-data hashes -> novibes/00-start/RECEIPT.json.

Usage: python start.py --init   write a brief.json template to fill in (never overwrites)
       python start.py          probe, check the brief, hash the raw data, write the receipt
Options: --ws DIR  workspace folder (default: novibes)
Exit: 0 ok | 1 the brief has problems (reasons printed) | 2 no brief.json yet
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe  # noqa: E402
import receipt as R  # noqa: E402
import referee  # noqa: E402

STAGE = "00-start"
TEMPLATE = {
    "goal": "the decision this model supports, in one sentence",
    "track": "tabular or llm",
    "task": "binary, multiclass or regression (tabular); sft (llm)",
    "data": ["path/to/raw_file.csv"],
    "target": "label column (tabular) or the field holding the ideal response (llm)",
    "unit": "what one row or example is, e.g. one customer-month",
    "prediction_moment": "when the prediction is made, e.g. at signup; or static",
    "time_column": "timestamp column, or none",
    "entity_key": "column that repeats for the same person or thing, or none",
    "metric": "e.g. pr_auc, roc_auc, f1_macro, mae, rmse, exact_match",
    "metric_reason": "why this metric matches the cost of mistakes",
    "baseline": "the dumb baseline to beat, e.g. always predict the majority class",
    "why_ml": "why not a rule, a prompt or retrieval",
}
TASKS = {"tabular": {"binary", "multiclass", "regression"}, "llm": {"sft"}}


def columns(path: Path) -> list[str] | None:
    """Column names of a .csv/.tsv/.jsonl file; None for formats the stdlib can't read (e.g. Parquet)."""
    kind = path.suffix.lower()
    if kind not in (".csv", ".tsv", ".jsonl"):
        return None
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
        if kind == ".jsonl":
            try:
                first = json.loads(f.readline() or "null")
            except ValueError:
                return None
            return list(first) if isinstance(first, dict) else None
        return next(csv.reader(f, delimiter="\t" if kind == ".tsv" else ","), [])


def check_brief(brief: dict, root: Path) -> tuple[list[dict], list[Path]]:
    """Gates for the brief, plus the raw data files that exist (they become receipt inputs)."""
    missing = [k for k in TEMPLATE if not brief.get(k) or brief.get(k) == TEMPLATE[k]]
    gates = [R.gate("brief_complete", not missing,
                    f"missing, empty or still template text: {', '.join(missing)}" if missing
                    else f"all {len(TEMPLATE)} fields filled")]

    track, task = brief.get("track"), brief.get("task")
    tt_ok = isinstance(track, str) and isinstance(task, str) and track in TASKS and task in TASKS[track]
    gates.append(R.gate("track_and_task", tt_ok, f"{track}/{task}" if tt_ok else
                        "track tabular needs task binary|multiclass|regression; track llm needs task sft"))

    data = brief.get("data")
    data = [data] if isinstance(data, str) else data
    given = data if isinstance(data, list) and all(isinstance(d, str) for d in data) else []
    present = [root / d for d in given if (root / d).is_file()]
    absent = [d for d in given if not (root / d).is_file()]
    gates.append(R.gate("data_files_exist", bool(present) and not absent,
                        f"not found: {', '.join(absent)}" if absent else
                        f"{len(present)} file(s) hashed" if present else "data must list the raw file path(s)"))

    # Every column the brief names must exist, or later stages split and leak-check the wrong thing.
    wanted = [brief[k] for k in ("target", "time_column", "entity_key")
              if isinstance(brief.get(k), str) and brief[k].strip().lower() != "none"]
    seen = {c for p in present for c in (columns(p) or [])}
    if track != "tabular" or not seen:
        why = ("llm track" if track == "llm" else "track is not valid yet" if track != "tabular"
               else "no csv/tsv/jsonl file to read a header from")
        gates.append(R.gate("columns_exist", True, f"skipped: {why}"))
    else:
        unknown = [c for c in wanted if c not in seen]
        gates.append(R.gate("columns_exist", not unknown,
                            f"not in the data header: {', '.join(unknown)}" if unknown
                            else f"found: {', '.join(wanted)}"))
    return gates, present


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ws", default=R.NAME, help="workspace folder (default: %(default)s)")
    ap.add_argument("--init", action="store_true", help="write a brief.json template and stop")
    args = ap.parse_args()
    ws = Path(args.ws)
    brief_path = ws / STAGE / "brief.json"

    if args.init:
        if brief_path.exists():
            R.die(f"{brief_path.as_posix()} already exists; edit it instead", R.USAGE)
        R.write_json(brief_path, TEMPLATE)
        print(f"wrote {brief_path.as_posix()}: replace every value, then run start.py without --init")
        return R.OK

    hw = probe.probe()  # live, on every run: hardware is never taken from memory
    hw_path = R.write_json(ws / STAGE / "hardware.json", hw)
    if not brief_path.exists():
        R.die(f"no {brief_path.as_posix()} yet: run start.py --init, then fill it in", R.USAGE)
    try:
        brief = json.loads(brief_path.read_text(encoding="utf-8"))
    except ValueError as e:
        R.die(f"{brief_path.as_posix()} is not valid JSON: {e}", R.GATE_FAILED)
    if not isinstance(brief, dict):
        R.die(f"{brief_path.as_posix()} must be one JSON object", R.GATE_FAILED)

    gates, present = check_brief(brief, ws.resolve().parent)
    gates.append(R.gate("hardware_probed", True, probe.summary(hw)))
    rec = R.write_receipt(ws, STAGE, gates, inputs=present, outputs=[brief_path, hw_path])

    print(f"{R.skill(STAGE)}: brief + hardware")
    for g in gates:
        print(f"  {'ok  ' if g['pass'] else 'FAIL'} {g['id']:<17} {g['detail']}")
    for note in hw["notes"]:
        print("note:", note)
    if not referee.state(ws)[0]:  # the first run locks tests and graders; later changes need a logged unlock
        print("referee:", referee.lock(ws)[1])
    print(f"receipt: {(ws / STAGE / 'RECEIPT.json').as_posix()} (status: {rec['status']})")
    if rec["status"] != "pass":
        print(f"next: fix {brief_path.as_posix()} and rerun")
        return R.GATE_FAILED
    nxt = R.skill("01-audit") + ("" if brief["track"] == "tabular" else f", then {R.skill('05L-sft-data')}")
    print(f"next: {nxt}")
    return R.OK


if __name__ == "__main__":
    sys.exit(main())
