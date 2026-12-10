"""calibrate: honest probabilities, a threshold from the cost of mistakes, and per-slice numbers for the chosen
model, all from out-of-fold predictions, frozen into calibration.json before the test set opens.

Usage: python calibrate.py --cost-fp 1 --cost-fn 5            dry run (binary): the report; writes nothing
       python calibrate.py --cost-fp 1 --cost-fn 5 --apply    also write calibration.json and the receipt
Options: --ws DIR                 workspace folder (default: novibes)
         --method auto|none|platt|isotonic   auto picks the lowest cross-fitted Brier score
         --slice COL              the metric for each value of COL (repeat for more columns)
         --waive GATE=REASON      accept a failing gate on purpose (test_still_sealed, valid_confirms)
Costs: what one false alarm (fp) and one missed positive (fn) cost, in any one unit; ask the user.
Regression and multiclass get slices only: calibration and thresholds are for binary probabilities.
Exit: 0 ok | 1 a gate failed | 2 usage | 3 tabular receipt missing or stale
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics as M  # noqa: E402
import receipt as R  # noqa: E402
import table as T  # noqa: E402

STAGE = "06T-calibrate"
WAIVABLE = ("test_still_sealed", "valid_confirms")
MIN_SLICE, MAX_LEVELS = 30, 20


def platt(p, y) -> dict:
    """Logistic regression of the label on the score's logit (Newton's method, a tiny ridge for stability)."""
    x, a, b = [M.logit(q) for q in p], 1.0, 0.0
    for _ in range(100):
        ga = gb = haa = hab = hbb = 0.0
        for xi, yi in zip(x, y):
            s = M.sigmoid(a * xi + b)
            r, w = s - yi, s * (1 - s)
            ga, gb, haa, hab, hbb = ga + r * xi, gb + r, haa + w * xi * xi, hab + w * xi, hbb + w
        haa, hbb = haa + 1e-6, hbb + 1e-6
        det = haa * hbb - hab * hab
        da, db = (hbb * ga - hab * gb) / det, (haa * gb - hab * ga) / det
        a, b = a - da, b - db
        if abs(da) + abs(db) < 1e-10:
            break
    return {"a": a, "b": b}


def isotonic(p, y) -> dict:
    """Pool adjacent violators: the best non-decreasing step function of the score."""
    blocks = []  # [sum of labels, count, highest score in the block]
    for q, t in sorted(zip(p, y)):
        if blocks and blocks[-1][2] == q:  # tied scores get one value
            blocks[-1][0], blocks[-1][1] = blocks[-1][0] + t, blocks[-1][1] + 1
        else:
            blocks.append([t, 1, q])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] >= blocks[-1][0] / blocks[-1][1]:
            s, n, hi = blocks.pop()
            blocks[-1] = [blocks[-1][0] + s, blocks[-1][1] + n, hi]
    return {"upper": [b[2] for b in blocks], "value": [b[0] / b[1] for b in blocks]}


def fit(method: str, p, y) -> dict:
    return {"method": method, **(platt(p, y) if method == "platt" else isotonic(p, y) if method == "isotonic" else {})}


def cross_fit(method: str, p, y, folds) -> list:
    """Each row calibrated by a calibrator that never saw it: an honest after-number on train."""
    out = [0.0] * len(p)
    for f in sorted(set(folds)):
        rest = [i for i, g in enumerate(folds) if g != f]
        cal = fit(method, [p[i] for i in rest], [y[i] for i in rest])
        for i, q in zip([i for i, g in enumerate(folds) if g == f],
                        M.calibrated(cal, [p[i] for i, g in enumerate(folds) if g == f])):
            out[i] = q
    return out


def threshold(p, y, cost_fp: float, cost_fn: float) -> dict:
    """The cut that costs least on these rows: act (predict positive) when the probability is at least t."""
    pos, ideal = sum(y), cost_fp / (cost_fp + cost_fn)
    best = {"t": 1.01, "cost": pos * cost_fn, "tp": 0, "fp": 0}  # never act
    tp = fp = 0
    order = sorted(range(len(p)), key=lambda i: -p[i])
    for k, i in enumerate(order):
        tp, fp = tp + y[i], fp + (1 - y[i])
        if k + 1 < len(order) and p[order[k + 1]] == p[i]:
            continue  # one threshold per distinct score
        cost = fp * cost_fp + (pos - tp) * cost_fn
        if cost < best["cost"] or (cost == best["cost"] and abs(p[i] - ideal) < abs(best["t"] - ideal)):
            best = {"t": p[i], "cost": cost, "tp": tp, "fp": fp}
    return {"threshold": round(best["t"], 6), "cost_per_row": round(best["cost"] / len(y), 6),
            "precision": round(best["tp"] / (best["tp"] + best["fp"]), 4) if best["tp"] + best["fp"] else None,
            "recall": round(best["tp"] / pos, 4) if pos else None}


def slices(cols, rows, y, pred, metric, task) -> dict:
    out = {}
    for col in cols:
        groups = {}
        for i, r in enumerate(rows):
            groups.setdefault(T.text(r[col]) if r[col] is not None else "(empty)", []).append(i)
        out[col] = {}
        for value, idx in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            ys, ps = [y[i] for i in idx], [pred[i] for i in idx]
            size = sum(ys) if task == "binary" else len(idx)
            try:
                val = round(M.score(metric, ys, ps), 4)
            except (ValueError, ZeroDivisionError):
                val = None
            out[col][value] = {"rows": len(idx), **({"positives": size} if task == "binary" else {}),
                               metric: val, "too_small_to_claim": size < MIN_SLICE}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ws", default=R.NAME, help="workspace folder (default: %(default)s)")
    ap.add_argument("--apply", action="store_true", help="write calibration.json and the receipt")
    ap.add_argument("--cost-fp", type=float, help="cost of one false alarm")
    ap.add_argument("--cost-fn", type=float, help="cost of one missed positive")
    ap.add_argument("--method", choices=("auto", "none", "platt", "isotonic"), default="auto")
    ap.add_argument("--slice", action="append", default=[], metavar="COL")
    ap.add_argument("--waive", action="append", default=[], metavar="GATE=REASON")
    args = ap.parse_args()
    waivers = R.waivers(args.waive, WAIVABLE)

    ws = Path(args.ws)
    R.require(ws, "05T-tabular")
    split_rec = R.check(ws, "04-split")[0]
    report_path = ws / "05T-tabular" / "cv_report.json"
    cv = json.loads(report_path.read_text(encoding="utf-8"))
    task, metric, rung = cv["task"], cv["metric"], cv["chosen"]
    binary = task == "binary"
    if binary and not (args.cost_fp and args.cost_fn and args.cost_fp > 0 and args.cost_fn > 0):
        R.die("binary models need --cost-fp and --cost-fn above 0. Ask the user what one false alarm and one "
              "missed positive cost, in the same unit (money, minutes, harm)", R.USAGE)
    files = {Path(o["path"]).stem: ws.resolve().parent / o["path"] for o in split_rec["outputs"]
             if Path(o["path"]).stem in ("train", "valid")}
    data = {s: T.read(p)[:2] for s, p in files.items()}
    cols = data["train"][0]
    bad = [c for c in args.slice if c not in cols]
    if bad:
        R.die(f"--slice {', '.join(bad)}: not a column of the train file", R.USAGE)
    target = next(c for c, e in R.roles(ws).items() if e == "target" and c in cols)
    rows = {s: [r for _, r in recs] for s, (_, recs) in data.items()}
    for c in args.slice:
        if len({T.text(r[c]) for r in rows["train"]}) > MAX_LEVELS:
            R.die(f"--slice {c}: more than {MAX_LEVELS} values; bin it into a few groups in novibes-clean first", R.USAGE)
    y = {s: ([int(T.text(r[target]) == cv["positive"]) for r in rs] if binary else
             [T.text(r[target]) for r in rs] if task == "multiclass" else [T.to_number(r[target]) for r in rs])
         for s, rs in rows.items()}
    oof = M.read_preds(ws / "05T-tabular" / "oof.csv", task)
    runs = [oof[k] for k in sorted(oof) if k[0] == rung]
    covered = sorted(runs[0])
    raw = M.seed_mean(runs, covered, task)
    ys = [y["train"][r] for r in covered]
    held = M.read_preds(ws / "05T-tabular" / "valid_pred.csv", task) if y.get("valid") else {}
    vruns = [held[k] for k in sorted(held) if k[0] == rung]
    vraw = M.seed_mean(vruns, list(range(len(y["valid"]))), task) if vruns else []

    events = R.ledger_read(ws)[0]
    since = max((i for i, e in enumerate(events) if e.get("event") == "receipt" and e.get("stage") == "04-split"),
                default=-1)
    opened = sum(1 for e in events[since + 1:] if e.get("event") == "unseal")
    gates = [R.gate("test_still_sealed", not opened, f"the test set was opened {opened}x since the split: a "
                    "threshold or calibrator chosen now may be fitted to it" if opened else
                    "the test set has not been opened since the split")]
    out = {"task": task, "rung": rung, "metric": metric, "positive": cv.get("positive")}
    pred = raw
    if binary:
        folds = [runs[0][r][0] for r in covered]
        scores = {m: M.brier(ys, cross_fit(m, raw, ys, folds)) for m in ("none", "platt", "isotonic")}
        method = min(scores, key=scores.get) if args.method == "auto" else args.method
        cal = fit(method, raw, ys)
        pred = cross_fit(method, raw, ys, folds)
        out["calibration"] = {**cal, "cross_fit_brier": {m: round(v, 5) for m, v in scores.items()},
                              "train": {"brier": [round(M.brier(ys, raw), 5), round(M.brier(ys, pred), 5)],
                                        "ece": [round(M.ece(ys, raw)[0], 5), round(M.ece(ys, pred)[0], 5)]}}
        out["threshold"] = {**threshold(pred, ys, args.cost_fp, args.cost_fn),
                            "cost_fp": args.cost_fp, "cost_fn": args.cost_fn,
                            "train_cost_at_0.5": round(M.cost_at(pred, ys, 0.5, args.cost_fp, args.cost_fn), 6),
                            "train_cost_never_act": round(sum(ys) * args.cost_fn / len(ys), 6)}
        if vraw:
            vcal = M.calibrated(cal, vraw)
            vb = [M.brier(y["valid"], vraw), M.brier(y["valid"], vcal)]
            out["calibration"]["valid"] = {"brier": [round(v, 5) for v in vb],
                                           "ece": [round(M.ece(y["valid"], vraw)[0], 5),
                                                   round(M.ece(y["valid"], vcal)[0], 5)],
                                           "reliability": M.ece(y["valid"], vcal)[1]}
            out["threshold"]["valid_cost"] = round(M.cost_at(vcal, y["valid"], out["threshold"]["threshold"],
                                                      args.cost_fp, args.cost_fn), 6)
            worse = vb[1] > vb[0] + 0.002
            gates.append(R.gate("valid_confirms", not worse, f"{method} calibration raised valid's Brier score "
                                f"{vb[0]:.4f} -> {vb[1]:.4f}: it fits train's quirks; rerun with --method none"
                                if worse else f"valid Brier {vb[0]:.4f} -> {vb[1]:.4f} with {method}"))
    out["slices"] = slices(args.slice, [rows["train"][r] for r in covered], ys, pred, metric, task)

    notes = R.waive(gates, waivers)
    passed = all(g["pass"] for g in gates)
    report(out, gates, notes, args.apply)
    if not args.apply:
        print(f"next: {'run calibrate.py --apply with the same options' if passed else 'fix the problem above and rerun the dry run'}")
        return R.OK if passed else R.GATE_FAILED
    outputs = []
    if passed:
        out["waivers"] = {g["id"]: g["waived"] for g in gates if g.get("waived")}
        outputs.append(R.write_json(ws / STAGE / "calibration.json", out))
    rec = R.write_receipt(ws, STAGE, gates, inputs=[report_path, ws / "05T-tabular" / "oof.csv"],
                          outputs=outputs, upstream=["05T-tabular"],
                          metrics={"rung": rung, **({"method": out["calibration"]["method"],
                                                     "threshold": out["threshold"]["threshold"]} if binary else {}),
                                   "waived": [g["id"] for g in gates if g.get("waived")]})
    print(f"receipt: {(ws / STAGE / 'RECEIPT.json').as_posix()} (status: {rec['status']})")
    if rec["status"] != "pass":
        return R.GATE_FAILED
    print(f"next: {R.skill('09-verdict')} (or {R.skill('08-iterate')} first). calibration.json is frozen: the "
          "verdict applies it to the test set unchanged.")
    return R.OK


def report(out, gates, notes, apply) -> None:
    print(f"{R.skill(STAGE)}: {'apply' if apply else 'dry run (nothing written)'}  (rung: {out['rung']})")
    cal = out.get("calibration")
    if cal:
        print("  cross-fitted Brier score by method: " + ", ".join(f"{m} {v}" for m, v in cal["cross_fit_brier"].items())
              + f" -> {cal['method']}")
        print(f"  train (out-of-fold): Brier {cal['train']['brier'][0]} -> {cal['train']['brier'][1]}, "
              f"ECE {cal['train']['ece'][0]} -> {cal['train']['ece'][1]}")
        if "valid" in cal:
            print(f"  valid: Brier {cal['valid']['brier'][0]} -> {cal['valid']['brier'][1]}, "
                  f"ECE {cal['valid']['ece'][0]} -> {cal['valid']['ece'][1]}")
        t = out["threshold"]
        print(f"  threshold {t['threshold']} (fp costs {t['cost_fp']}, fn costs {t['cost_fn']}): precision "
              f"{t['precision']}, recall {t['recall']}, cost per row {t['cost_per_row']} vs {t['train_cost_at_0.5']} "
              f"at 0.5 and {t['train_cost_never_act']} acting never"
              + (f"; valid {t['valid_cost']}" if "valid_cost" in t else ""))
    for col, values in out["slices"].items():
        print(f"  slices by {col}:")
        for value, s in values.items():
            print(f"    {value:<16} rows {s['rows']:<6}" + (f" positives {s['positives']:<5}" if "positives" in s else "")
                  + f" {out['metric']} {s[out['metric']]}" + ("  (too small to claim)" if s["too_small_to_claim"] else ""))
    for g in gates:
        print(f"  {'ok  ' if g['pass'] else 'FAIL'} {g['id']:<18} {g['detail']}")
    for note in notes:
        print(f"  note: {note}")


if __name__ == "__main__":
    sys.exit(main())
