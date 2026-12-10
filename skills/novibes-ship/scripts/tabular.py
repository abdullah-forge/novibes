"""ship (tabular): checks an exported model against what Reviewer 2 approved, and writes its card from receipts.

Usage: python tabular.py                dry run: the checks
       python tabular.py --apply        also write 10-ship/ship.json, MODEL_CARD.md and the receipt
Make the export first, with the training code the verdict attacked (the ladder template has this mode):
  python ladder.py --export novibes/10-ship        model.skops and model.json (needs skops)
Options: --ws DIR       workspace folder (default: novibes)
         --model DIR    the export folder (default: novibes/10-ship)
         --python EXE   the Python that has the training code's libraries (default: this one)
         --name NAME    the model's name on the card (default: the project folder's name)
The training code must also have --predict DIR SCORE OUT (load the export, write row,pred and, for a binary task,
calibrated and act). The check refits the approved model on train through --fit-predict and compares, on the
valid rows: the export's predictions, its valid score against the verdict card, and its calibrated probabilities
and decisions against the frozen calibrator and threshold. Nothing is uploaded.
Exit: 0 ok | 1 a gate failed | 2 usage | 3 an upstream receipt is missing or failed (any verdict but SHIP)
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adapter as AD  # noqa: E402
import metrics as M  # noqa: E402
import receipt as R  # noqa: E402
import referee as RF  # noqa: E402
import table as T  # noqa: E402

STAGE, UPSTREAM = "10-ship", "09-verdict"
SAME = 1e-6  # the most an export's prediction may differ from the refit's: a saved model predicts as it did
SAFE = ("sklearn.", "numpy.", "scipy.")  # types a loader may trust; --predict also refuses functions among them
TRUSTED = {"functools.partial", "sklearn.utils.validation.check_array"}  # a gbdt export needs these (skops 0.16)
KEYS = ("format", "file", "task", "target", "rung", "positive", "numeric", "categorical", "seeds", "calibration",
        "threshold", "untrusted_types")  # what model.json must hold: --export writes them


def exported(python, code, model_dir: Path, cwd: Path, tmp: Path, cols, kind, target, rows, task) -> list:
    """The export's rows as --predict writes them: [{"pred", "calibrated", "act"}], raw values as floats."""
    score, out = tmp / f"export_score{kind}", tmp / "export_out.csv"
    score.write_text(T.dumps([c for c in cols if c != target], rows, kind), encoding="utf-8")
    res = subprocess.run([python, str(Path(code).resolve()), "--predict", str(model_dir.resolve()), str(score), str(out)],
                         cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode:
        R.die(f"--predict failed (exit {res.returncode}): {(res.stderr or res.stdout).strip()[-800:]}", R.USAGE)
    try:
        with open(out, newline="", encoding="utf-8") as f:
            got = {int(r["row"]): r for r in csv.DictReader(f)}
        return [{"pred": got[i]["pred"] if task == "multiclass" else float(got[i]["pred"]),
                 **({"calibrated": float(got[i]["calibrated"]), "act": got[i]["act"].strip().lower() == "true"}
                    if task == "binary" else {})} for i in range(len(rows))]
    except (OSError, KeyError, ValueError) as e:
        R.die(f"--predict did not write row,pred{',calibrated,act' if task == 'binary' else ''} for every row ({e})",
              R.USAGE)


def card(ws: Path, name: str, meta: dict, ship: dict) -> str:
    """MODEL_CARD.md: every number is read from a receipt-checked file of this workspace."""
    brief = json.loads((ws / "00-start" / "brief.json").read_text(encoding="utf-8"))
    v = json.loads((ws / UPSTREAM / "verdict.json").read_text(encoding="utf-8"))
    split = R.check(ws, "04-split")[0]["metrics"]
    t, m = v["test"], v["metric"]
    ci = lambda s: f"{s['score']} [{s['ci'][0]}, {s['ci'][1]}]"  # noqa: E731
    events = R.ledger_read(ws)[0]
    receipts = {e["stage"]: e["sha256"] for e in events if e.get("event") == "receipt"}
    lines = [f"# {name}", "", f"A `{meta['rung']}` model ({meta['task']}) predicting `{meta['target']}`. "
             f"Goal: {brief.get('goal')}", "",
             f"Reviewer 2 ruled **{v['ruling']}** (test set opened {v['opened']}x).", "",
             "## Results", "", f"| {m} | score [95% CI] |", "|---|---|",
             f"| Model, test ({t['rows']} rows) | {ci(t['model'])} |", f"| Dummy, test | {ci(t['dummy'])} |",
             f"| Model, valid (refit on train) | {ci(v['valid']['model'])} |",
             f"| CV over {len(v['cv']['seeds'])} seeds | {v['cv']['mean']} +/- {v['cv']['std']} |",
             f"| Export, valid | {ship['valid_score']} |", ""]
    if "threshold" in t:
        th = t["threshold"]
        method = (meta.get("calibration") or {}).get("method") or "none"
        lines += [f"Decisions: act when the {'calibrated ' if method != 'none' else ''}probability is at least "
                  f"{th['threshold']} ({'no' if method == 'none' else method} calibration, frozen "
                  f"before the test opened). On test: precision {th['precision']}, recall {th['recall']}, cost per "
                  f"row {th['cost_per_row']} (never acting: {th['cost_never_act']}).", ""]
    lines += ["## Data", "", f"- rows: {', '.join(f'{k} {split[k]}' for k in ('train', 'valid', 'test') if k in split)}",
              f"- features: {', '.join(meta['numeric'] + meta['categorical'])}",
              f"- split: {split.get('mode', 'see 04-split')}", "", "## Files", "",
              f"- `{meta['file']}`: {ship['mib']} MiB, sha256 `{ship['sha256'][:16]}...`, "
              f"{'the most common class' if meta['task'] == 'multiclass' else 'the mean'} of {len(meta['seeds'])} seeds; it loads trusting only {', '.join(meta['untrusted_types']) or 'default types'}",
              f"- `model.json`: columns, classes, the calibrator and threshold",
              f"- Predict: `python {ship['code']} --predict {Path(ship['model_dir']).as_posix()} rows.csv out.csv`", "",
              "## Waivers", "", *([f"- {w}" for w in v.get("waivers", [])] or ["none"]), "", "## Receipts", "",
              *[f"- {s}: `{h[:16]}...`" for s, h in receipts.items()], "",
              f"Made with {R.NAME}: every number above comes from the receipts in `{R.NAME}/`. Check a report against "
              "them with novibes-verdict's scripts/claims.py.", ""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ws", default=R.NAME, help="workspace folder (default: %(default)s)")
    ap.add_argument("--model", help="the export folder (default: <ws>/10-ship)")
    ap.add_argument("--python", default=sys.executable, help="interpreter for the training code (default: this one)")
    ap.add_argument("--name", help="the model's name (default: the project folder's name)")
    ap.add_argument("--apply", action="store_true", help="write ship.json, MODEL_CARD.md and the receipt")
    args = ap.parse_args()
    ws = Path(args.ws)
    verdict_rec = R.require(ws, UPSTREAM)[0]  # a verdict other than SHIP is a failed receipt: this exits 3
    brief = json.loads((ws / "00-start" / "brief.json").read_text(encoding="utf-8"))
    if brief.get("track") != "tabular":
        R.die("tabular.py ships tabular models; for a fine-tune run ship.py", R.USAGE)
    root, model_dir = ws.resolve().parent, Path(args.model or ws / STAGE)
    name = args.name or re.sub(r"[^a-z0-9-]+", "-", root.name.lower()).strip("-") or "model"
    try:
        meta = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
        if [k for k in KEYS if k not in meta]:
            raise ValueError(f"model.json has no {', '.join(k for k in KEYS if k not in meta)}")
        model_file = model_dir / meta["file"]
        if not model_file.is_file():
            raise OSError(f"{model_file.as_posix()} is missing")
    except (OSError, ValueError, KeyError) as e:
        R.die(f"cannot read the export in {model_dir.as_posix()} ({e}): make it with `python <your training code> "
              f"--export {model_dir.as_posix()}`", R.USAGE)
    v = json.loads((ws / UPSTREAM / "verdict.json").read_text(encoding="utf-8"))
    cv = json.loads((ws / "05T-tabular" / "cv_report.json").read_text(encoding="utf-8"))
    cal = json.loads((ws / "06T-calibrate" / "calibration.json").read_text(encoding="utf-8"))
    code = root / verdict_rec["inputs"][0]["path"]  # the training code the verdict attacked
    task, metric, positive, rung = cv["task"], v["metric"], cv.get("positive"), v["rung"]
    files = {Path(o["path"]).stem: root / o["path"] for o in R.check(ws, "04-split")[0]["outputs"]
             if Path(o["path"]).stem in ("train", "valid")}
    cols, train = T.read(files["train"])[0], [r for _, r in T.read(files["train"])[1]]
    valid = [r for _, r in T.read(files["valid"])[1]]
    target = next(c for c in cols if R.roles(ws).get(c) == "target")
    vals = [T.text(r[target]) for r in valid]
    yv = ([int(x == positive) for x in vals] if task == "binary" else vals if task == "multiclass"
          else [T.to_number(x) for x in vals])

    tmp = Path(tempfile.mkdtemp(prefix=f"{R.NAME}-ship-"))  # outside the project; removed below
    try:
        approved = AD.Adapter(args.python, code, root, tmp, cols, files["train"].suffix, target, rung, positive,
                              task)(train, valid)
        got = exported(args.python, code, model_dir, root, tmp, cols, files["train"].suffix, target, valid, task)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    raw = [g["pred"] for g in got]
    if task == "multiclass":
        off = sum(a != b for a, b in zip(raw, approved))
        diff = f"{off} of {len(raw)} valid labels differ"
    else:
        off = max(abs(a - b) for a, b in zip(raw, approved))
        diff = f"largest difference on {len(raw)} valid rows: {off:.2g}"
    try:
        s = round(M.score(metric, yv, raw), 4)
    except ValueError as e:
        R.die(f"valid cannot be scored with {metric} ({e})", R.USAGE)
    trust = [t for t in meta["untrusted_types"] if not (str(t).startswith(SAFE) or str(t) in TRUSTED)]
    gates = [
        R.gate("export_matches_approved", off <= (0 if task == "multiclass" else SAME) and meta.get("rung") == rung,
               f"{diff} against the {rung} rung refit on train as the verdict did"
               + ("" if meta.get("rung") == rung else f"; the export is the {meta.get('rung')} rung")),
        R.gate("export_keeps_valid_score", s == v["valid"]["model"]["score"],
               f"the export scores {metric} {s} on valid; the verdict card says {v['valid']['model']['score']}"),
        R.gate("export_loads_safely", meta.get("format") == "skops" and not trust,
               f"loading trusts {', '.join(map(str, trust))}: only classes from scikit-learn, numpy and scipy are safe"
               if trust else f"{meta.get('format')}: loads trusting only library types"
               if meta.get("format") == "skops" else f"format {meta.get('format')!r}: only skops is checked"),
    ]
    if task == "binary":
        want = M.calibrated(cal["calibration"], raw)
        t = cal["threshold"]["threshold"]
        bad_p = max(abs(g["calibrated"] - w) for g, w in zip(got, want))
        bad_act = sum(g["act"] != (w >= t) for g, w in zip(got, want))
        same = bad_p <= SAME and not bad_act and meta.get("threshold") == t
        gates.append(R.gate("calibration_matches", same,
                            f"{cal['calibration']['method'].replace('none', 'no')} calibrator and threshold {t} as "
                            "frozen" if same else
                            f"the export's calibrated probabilities differ by up to {bad_p:.2g} and {bad_act} decision(s) "
                            f"differ from the frozen calibrator and threshold {t} (model.json says "
                            f"{meta.get('threshold')})"))
    gates.append(RF.gate(ws))

    print(f"{R.skill(STAGE)} (tabular): {'apply' if args.apply else 'dry run (nothing written)'}  "
          f"({name}, {model_file.as_posix()})")
    for g in gates:
        print(f"  {'ok  ' if g['pass'] else 'FAIL'} {g['id']:<25} {g['detail']}")
    ok = all(g["pass"] for g in gates)
    if not args.apply or not ok:
        print("next: " + ("run tabular.py --apply with the same options" if ok else
                          "fix the problem above: export again from the code the verdict attacked"
                          + (": nothing written" if args.apply else "")))
        return R.OK if ok else R.GATE_FAILED

    ship = {"name": name, "format": meta["format"], "file": model_file.as_posix(), "model_dir": model_dir.as_posix(),
            "code": R._rel(code, root), "sha256": R.sha256_file(model_file),
            "mib": round(model_file.stat().st_size / 2**20, 2), "valid_score": s, "metric": metric, "max_diff": off}
    out = ws / STAGE
    outputs = [R.write_json(out / "ship.json", ship), out / "MODEL_CARD.md"]
    outputs[1].write_text(card(ws, name, meta, ship), encoding="utf-8")
    rec = R.write_receipt(ws, STAGE, gates, inputs=[code, model_file, model_dir / "model.json"], outputs=outputs,
                          upstream=[UPSTREAM], metrics={"format": meta["format"], "mib": ship["mib"], "valid": s})
    print(f"wrote {out.as_posix()}/MODEL_CARD.md; receipt status: {rec['status']}")
    print("next: show the user the card. Publishing the model is their own step.")
    return R.OK


if __name__ == "__main__":
    sys.exit(main())
