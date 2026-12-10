"""cv_report: scores the ladder's out-of-fold predictions with the brief's metric and writes the tabular receipt.

Usage: python cv_report.py --code ladder.py            dry run: the report and its gates; writes nothing
       python cv_report.py --code ladder.py --apply    also write cv_report.json and the receipt
Options: --ws DIR                workspace folder (default: novibes)
         --code FILE             the training code (.py or .ipynb) that wrote the predictions; repeat for more
         --waive GATE=REASON     accept a failing gate on purpose (leaklint_clean, not_too_good,
                                 cv_agrees_with_valid); the reason is recorded in the receipt
Reads novibes/05T-tabular/oof.csv, valid_pred.csv and ladder.json (from templates/ladder.py or your own code
in the same format). Labels come from the 04-split files themselves, never from the predictions.
Exit: 0 ok | 1 a gate failed | 2 usage (no predictions, unsupported metric) | 3 split receipt missing or stale
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import leaklint as L  # noqa: E402
import metrics as M  # noqa: E402
import receipt as R  # noqa: E402
import table as T  # noqa: E402

STAGE = "05T-tabular"
WAIVABLE = ("leaklint_clean", "not_too_good", "cv_agrees_with_valid")
MIN_SEEDS, MAJORITY = 5, 0.6


def check_preds(oof, valid, n_train, n_valid, ladder, task) -> list[str]:
    """Problems with the prediction files: missing rungs or seeds, rows out of range or not shared."""
    problems = []
    rungs = {k[0] for k in oof}
    if "dummy" not in rungs or len(rungs) < 2:
        problems.append(f"rungs {sorted(rungs)}: need dummy and at least one model")
    for rung in sorted(rungs):
        seeds = sorted(s for r, s in oof if r == rung)
        if len(seeds) < MIN_SEEDS:
            problems.append(f"{rung}: {len(seeds)} seeds, the minimum is {MIN_SEEDS}")
    sets = {frozenset(rows) for rows in oof.values()}
    if len(sets) > 1:
        problems.append("rungs or seeds predict different train rows")
    rows = next(iter(sets), frozenset())
    if rows and not (0 <= min(rows) and max(rows) < n_train):
        problems.append(f"train rows must be 0..{n_train - 1}")
    need = 0.5 if ladder.get("cv") == "time" else 1.0  # forward time CV never predicts the earliest step
    if len(rows) < need * n_train:
        problems.append(f"{len(rows)} of {n_train} train rows have an out-of-fold prediction")
    if task == "binary" and any(not 0 <= p <= 1 for run in oof.values() for _, p in run.values()):
        problems.append("binary predictions must be probabilities in [0, 1]")
    for (rung, seed), run in oof.items():  # calibrate cross-fits on these folds
        folds = [f for f, _ in run.values()]
        if None in folds or "" in folds or len(set(folds)) < 2:
            problems.append(f"oof.csv: {rung} seed {seed} needs a fold on every row, 2 or more folds")
            break
    if n_valid:
        for key in oof:
            if set(valid.get(key, {})) != set(range(n_valid)):
                problems.append(f"valid_pred.csv: {key[0]} seed {key[1]} must predict each of the {n_valid} valid rows once")
                break
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ws", default=R.NAME, help="workspace folder (default: %(default)s)")
    ap.add_argument("--code", action="append", default=[], required=True, help="training code, .py or .ipynb")
    ap.add_argument("--apply", action="store_true", help="write cv_report.json and the receipt")
    ap.add_argument("--waive", action="append", default=[], metavar="GATE=REASON")
    args = ap.parse_args()
    waivers = R.waivers(args.waive, WAIVABLE)
    code = [Path(c) for c in args.code]
    if bad := [c.as_posix() for c in code if not c.is_file() or c.suffix.lower() not in (".py", ".ipynb")]:
        R.die(f"--code must name .py or .ipynb files that exist: {', '.join(bad)}", R.USAGE)

    ws = Path(args.ws)
    split_rec = R.require(ws, "04-split")[0]
    brief = json.loads((ws / "00-start" / "brief.json").read_text(encoding="utf-8"))
    split = json.loads((ws / "04-split" / "split.json").read_text(encoding="utf-8"))
    files = {Path(o["path"]).stem: ws.resolve().parent / o["path"] for o in split_rec["outputs"]
             if Path(o["path"]).stem in ("train", "valid")}
    roles = R.roles(ws)
    data = {s: T.read(p)[:2] for s, p in files.items()}
    cols = data["train"][0]
    target = next((c for c in cols if roles.get(c) == "target"), None)
    task = brief.get("task")
    out = ws / STAGE
    try:
        ladder = json.loads((out / "ladder.json").read_text(encoding="utf-8"))
        oof = M.read_preds(out / "oof.csv", task)
        held = M.read_preds(out / "valid_pred.csv", task) if (out / "valid_pred.csv").exists() else {}
    except (OSError, ValueError) as e:
        R.die(f"no usable predictions ({e}); run the ladder (templates/ladder.py) first", R.USAGE)
    metric = M.resolve(brief.get("metric", ""))
    if metric is None or M.METRICS[metric][2] not in M.KINDS.get(task, ()):
        R.die(f"the brief's metric {brief.get('metric')!r} does not fit a {task} task here; supported: "
              f"{', '.join(m for m, v in M.METRICS.items() if v[2] in M.KINDS.get(task, ()))}", R.USAGE)
    higher = M.METRICS[metric][1]

    labels = {s: [T.text(r[target]) for _, r in recs] for s, (_, recs) in data.items()}
    positive = ladder.get("positive")
    if task == "binary" and positive not in set(labels["train"]):
        R.die(f"ladder.json positive {positive!r} is not a {target} value in train", R.USAGE)
    y = {s: ([int(v == positive) for v in vals] if task == "binary" else vals if task == "multiclass"
             else [T.to_number(v) for v in vals]) for s, vals in labels.items()}
    group = split.get("group") or []
    unit_col = group[0] if group else None  # rows of one entity rise and fall together: resample entities
    units = {s: [T.text(r[unit_col]) if unit_col and r[unit_col] is not None else f"row{i}"
                 for i, (_, r) in enumerate(recs)] for s, (_, recs) in data.items()}

    n_valid = len(y.get("valid", []))
    problems = check_preds(oof, held, len(y["train"]), n_valid, ladder, task)
    try:
        findings = L.lint(code, target, split["mode"] == "group", split["mode"] == "time",
                          [Path(d).name for d in brief.get("data", [])])
    except (OSError, ValueError, SyntaxError) as e:
        R.die(f"leaklint cannot read the training code: {e}", R.USAGE)
    blocks = [f for f in findings if f["severity"] == "BLOCK"]
    gates = [R.gate("leaklint_clean", not blocks, "; ".join(f"{f['code']} {f['where']}" for f in blocks)
                    if blocks else f"no BLOCK finding in {len(code)} file(s), {len(findings)} WARN"),
             R.gate("oof_rows_valid", not problems, "; ".join(problems) if problems else
                    f"{len(oof)} rung-seed runs over the same {len(next(iter(oof.values())))} train rows")]
    major = Counter(labels["train"]).most_common(1)[0][1] / len(labels["train"])
    bad_metric = metric == "accuracy" and major > MAJORITY
    gates.append(R.gate("metric_fits", not bad_metric, f"accuracy with one class at {major:.0%} of rows rewards "
                        "always guessing it; set metric to pr_auc, roc_auc, f1 or balanced_accuracy in the brief"
                        if bad_metric else f"{metric} fits a {task} task"))
    if problems:
        return finish(args, ws, gates, waivers, {}, metric, None, findings, code, files, out)

    rows = sorted(next(iter(oof.values())))
    table = {}
    for rung in sorted({k[0] for k in oof}, key=lambda r: (r != "dummy", ladder.get("rungs", []).index(r)
                                                            if r in ladder.get("rungs", []) else 99, r)):
        runs = [oof[k] for k in sorted(oof) if k[0] == rung]
        yt = [y["train"][r] for r in rows]
        per_seed = [M.score(metric, yt, [run[r][1] for r in rows]) for run in runs]
        mean_pred = M.seed_mean(runs, rows, task)
        lo, hi = M.ci(metric, yt, mean_pred, [units["train"][r] for r in rows])
        entry = {"seeds": [round(s, 4) for s in per_seed], "mean": round(statistics.fmean(per_seed), 4),
                 "std": round(statistics.pstdev(per_seed), 4), "ci": [round(lo, 4), round(hi, 4)]}
        if n_valid:
            vruns = [held[k] for k in sorted(held) if k[0] == rung]
            vpred = M.seed_mean(vruns, list(range(n_valid)), task)
            try:
                entry["valid"] = round(M.score(metric, y["valid"], vpred), 4)
                entry["valid_ci"] = [round(v, 4) for v in M.ci(metric, y["valid"], vpred, units["valid"])]
            except (ValueError, ZeroDivisionError) as e:  # e.g. a later month with no positive at all
                entry.pop("valid", None)
                entry["valid_error"] = str(e)
        table[rung] = entry
    dummy = table["dummy"]
    for rung, e in table.items():
        e["beats_dummy"] = rung != "dummy" and (e["ci"][0] > dummy["ci"][1] if higher else e["ci"][1] < dummy["ci"][0])
    climbing = [r for r, e in table.items() if e["beats_dummy"]]
    chosen = max(climbing, key=lambda r: table[r]["mean"] if higher else -table[r]["mean"]) if climbing else None
    gates.append(R.gate("beats_dummy", bool(chosen), f"{', '.join(climbing)} beat the dummy (95% intervals do not "
                        f"overlap); chosen: {chosen}" if chosen else "no model's 95% interval clears the dummy's: "
                        "there is no signal to ship yet (better features or more data, not more tuning)"))
    if chosen:
        best = table[chosen]
        too_good = metric in M.BOUNDED and best["mean"] >= M.TOO_GOOD
        gates.append(R.gate("not_too_good", not too_good, f"{chosen} scores {best['mean']} {metric}: real data "
                            "rarely allows this; look for a leak (a column recorded after the outcome, duplicates, "
                            "an ID in label order) before believing it" if too_good else
                            f"{chosen} {best['mean']} is below {M.TOO_GOOD}"))
        if "valid_error" in best:
            gates.append(R.gate("cv_agrees_with_valid", False, f"valid cannot be scored with {metric} "
                                f"({best['valid_error']}): nothing confirms the CV score"))
        elif n_valid:
            vlo, vhi = best["valid_ci"]
            rosy = best["mean"] > vhi if higher else best["mean"] < vlo
            gates.append(R.gate("cv_agrees_with_valid", not rosy, f"CV says {best['mean']}, valid says "
                                f"{best['valid']} [{vlo}, {vhi}]: the CV folds share something the valid split "
                                "does not (entities, time, duplicates)" if rosy else
                                f"CV {best['mean']} sits within valid's interval [{vlo}, {vhi}]"))
        else:
            gates.append(R.gate("cv_agrees_with_valid", True, "skipped: the split has no valid rows"))
    return finish(args, ws, gates, waivers, table, metric, chosen, findings, code, files, out,
                  extra={"task": task, "positive": positive, "cv": ladder.get("cv"), "higher_is_better": higher,
                         "skipped_features": ladder.get("skipped", []), "versions": ladder.get("versions", {})})


def finish(args, ws, gates, waivers, table, metric, chosen, findings, code, files, out, extra=None) -> int:
    notes = R.waive(gates, waivers)
    passed = all(g["pass"] for g in gates)
    report(table, metric, chosen, findings, gates, notes, args.apply)
    if not args.apply:
        print(f"next: {'run cv_report.py --apply with the same options' if passed else 'fix the problem above and rerun the dry run'}")
        return R.OK if passed else R.GATE_FAILED
    outputs = []
    if passed:
        outputs.append(R.write_json(out / "cv_report.json", {
            "metric": metric, "chosen": chosen, "rungs": table, "leaklint": findings, **(extra or {}),
            "waivers": {g["id"]: g["waived"] for g in gates if g.get("waived")}}))
    inputs = [*files.values(), *code, *(p for p in (out / "oof.csv", out / "valid_pred.csv", out / "ladder.json")
                                        if p.exists())]
    rec = R.write_receipt(ws, STAGE, gates, inputs=inputs, outputs=outputs, upstream=["04-split"],
                          metrics={"metric": metric, "chosen": chosen,
                                   **({"cv": table[chosen]["mean"], "ci": table[chosen]["ci"]} if chosen else {}),
                                   "waived": [g["id"] for g in gates if g.get("waived")]})
    print(f"receipt: {(ws / STAGE / 'RECEIPT.json').as_posix()} (status: {rec['status']})")
    if rec["status"] != "pass":
        return R.GATE_FAILED
    print(f"next: {R.skill('06T-calibrate')}. Training code and predictions are now part of the receipt: edit "
          "either and this stage goes stale.")
    return R.OK


def report(table, metric, chosen, findings, gates, notes, apply) -> None:
    print(f"{R.skill(STAGE)}: {'apply' if apply else 'dry run (nothing written)'}")
    for f in findings:
        print(f"  {f['severity']:<5} {f['code']} {f['rule']} {f['where']}: {f['message']}\n        fix: {f['fix']}")
    if table:
        print(f"  {metric} on out-of-fold predictions (mean of seeds +- std, 95% interval of the seed average"
              f"{', valid' if any('valid' in e for e in table.values()) else ''}):")
    for rung, e in table.items():
        mark = " <- chosen" if rung == chosen else "" if rung == "dummy" else "" if e["beats_dummy"] \
            else "  (does not beat dummy)"
        valid = f"  valid {e['valid']} [{e['valid_ci'][0]}, {e['valid_ci'][1]}]" if "valid" in e else ""
        print(f"    {rung:<8} {e['mean']:.4f} +- {e['std']:.4f}  [{e['ci'][0]:.4f}, {e['ci'][1]:.4f}]{valid}{mark}")
    for g in gates:
        print(f"  {'ok  ' if g['pass'] else 'FAIL'} {g['id']:<21} {g['detail']}")
    for note in notes:
        print(f"  note: {note}")


if __name__ == "__main__":
    sys.exit(main())
