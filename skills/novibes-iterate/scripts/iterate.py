"""iterate: one change per try, judged on the valid split against the current best, paired row by row.

Usage: python iterate.py --candidate FILE --change "what this try changes, in one sentence"
Options: --ws DIR       workspace folder (default: novibes)
         --best FILE    the code cv_report checked, when it checked more than one file
         --seeds N      runs per model, one seed each (default 3, at least 2)
         --python EXE   the Python that has the code's libraries (default: this one)
Both models fit the rung cv_report chose. The gain is candidate minus best, seed s against seed s, averaged over the
seeds. A try is kept only when the paired 95% interval of that gain (whole entities resampled) is above 0, the gain
is larger than the noise floor (twice the error seed noise alone gives it, from the noisier model), and the
candidate trained on shuffled labels falls to chance (else it reads labels from somewhere else, such as the valid
file). Every try is logged; there is no dry run, so the valid split is never mined in private. The test set stays
sealed: that is novibes-verdict's. Before every try the split files, the receipt chain and the referee (tests,
graders) are checked again.
Code contract: the fit-predict mode novibes-verdict uses, plus --seed N (see adapter.py).
Exit: 0 kept | 1 not kept, or refused | 2 usage | 3 an upstream receipt is missing, failed or stale
"""
from __future__ import annotations

import argparse
import difflib
import json
import math
import shutil
import statistics
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adapter as AD  # noqa: E402
import leaklint as L  # noqa: E402
import metrics as M  # noqa: E402
import receipt as R  # noqa: E402
import referee as RF  # noqa: E402
import table as T  # noqa: E402

STAGE, UPSTREAM = "08-iterate", "05T-tabular"
MANY = 10  # after this many tries the best's valid score is optimistic: say so
LEAK = 0.5  # trained on shuffled labels, a candidate keeping half its lift over chance gets labels from elsewhere


def decide(gain: float, low: float, noise: float) -> tuple[bool, str]:
    """Kept only if the paired interval is above 0 and the gain beats the seed-to-seed noise."""
    if low <= 0:
        return False, f"the paired interval reaches {low:+.4f}: the gain may be luck of the rows"
    if gain <= noise:
        return False, f"the gain {gain:+.4f} is within the noise floor {noise:.4f}: reseeding moves it as much"
    return True, "the paired interval is above 0 and the gain is above the noise floor"


def noise_floor(by_seed: dict) -> float:
    """Twice the standard error that seed noise alone gives the seed-averaged gain, from the noisier model."""
    n = min(len(v) for v in by_seed.values())
    return 2 * max(statistics.stdev(v) for v in by_seed.values()) * math.sqrt(2 / n)


def tries_so_far(ws) -> int:
    """Tries since the split was last written. The ledger keeps them when tries.json is moved aside."""
    events = R.ledger_read(ws)[0]
    split = max((i for i, e in enumerate(events) if e.get("event") == "receipt" and e.get("stage") == "04-split"),
                default=-1)
    return sum(e.get("event") == "receipt" and e.get("stage") == STAGE for e in events[split + 1:])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ws", default=R.NAME, help="workspace folder (default: %(default)s)")
    ap.add_argument("--candidate", required=True, help="training code with the change, with a fit-predict mode")
    ap.add_argument("--change", required=True, help="what this try changes, in one sentence")
    ap.add_argument("--best", help="the code cv_report checked, when it checked more than one file")
    ap.add_argument("--seeds", type=int, default=3, help="runs per model (default: %(default)s)")
    ap.add_argument("--python", default=sys.executable, help="interpreter for the code (default: this one)")
    args = ap.parse_args()
    if args.seeds < 2:
        R.die("--seeds must be at least 2: one run cannot show how much the score moves", R.USAGE)
    if not args.change.strip():
        R.die("--change: say what this try changes; the ledger keeps it", R.USAGE)

    ws = Path(args.ws)
    brief = json.loads((ws / "00-start" / "brief.json").read_text(encoding="utf-8")) \
        if (ws / "00-start" / "brief.json").exists() else {}
    if brief.get("track") == "llm":
        R.die("iterate compares tabular models; for a fine-tune, rerun novibes-ft-run with the one change and let "
              "novibes-verdict's llm.py compare it with the base", R.USAGE)
    tab = R.require(ws, UPSTREAM)[0]  # re-hashes the split files and every receipt before it: frozen
    root, cand = ws.resolve().parent, Path(args.candidate)
    if not cand.is_file():
        R.die(f"--candidate {args.candidate}: no such file", R.USAGE)
    tries_path = ws / STAGE / "tries.json"
    if (ws / STAGE / "RECEIPT.json").exists():
        _, problem = R.check(ws, STAGE, need_pass=False)
        if problem:
            R.die(f"{problem}. Only iterate.py writes tries.json. If the split was redone, earlier tries no longer "
                  f"count: move {ws.as_posix()}/{STAGE}/ aside and start the tries again", R.NO_UPSTREAM)
    tries = json.loads(tries_path.read_text(encoding="utf-8")) if tries_path.exists() else []

    cv = json.loads((ws / UPSTREAM / "cv_report.json").read_text(encoding="utf-8"))
    task, metric, positive = cv["task"], cv["metric"], cv.get("positive")
    kept = [t for t in tries if t["kept"]]
    if kept:
        best = kept[-1]["candidate"]
        if args.best:
            R.die(f"--best: try {kept[-1]['n']} was kept, so {best['code']} is the best now", R.USAGE)
    else:
        checked = [f for f in tab["inputs"] if f["path"].endswith(".py")]
        pick = [f for f in checked if args.best and (root / f["path"]).resolve() == Path(args.best).resolve()] \
            if args.best else checked
        if len(pick) != 1:
            R.die(f"cv_report checked {len(checked)} code file(s) ({', '.join(f['path'] for f in checked)}); "
                  "pass --best with the one that has the fit-predict mode", R.USAGE)
        best = {"code": pick[0]["path"], "sha256": pick[0]["sha256"], "rung": cv["chosen"]}
    best_path, rung = root / best["code"], best["rung"]

    split = json.loads((ws / "04-split" / "split.json").read_text(encoding="utf-8"))
    files = {Path(o["path"]).stem: root / o["path"] for o in R.check(ws, "04-split")[0]["outputs"]
             if Path(o["path"]).stem in ("train", "valid")}
    if "valid" not in files:
        R.die("iterate judges on the valid split; rerun novibes-split with --valid above 0", R.USAGE)
    cols, train = T.read(files["train"])[0], [r for _, r in T.read(files["train"])[1]]
    valid = [r for _, r in T.read(files["valid"])[1]]
    target = next(c for c in cols if R.roles(ws).get(c) == "target")
    group = split.get("group") or []
    vals = [T.text(r[target]) for r in valid]
    yv = ([int(v == positive) for v in vals] if task == "binary" else vals if task == "multiclass"
          else [T.to_number(v) for v in vals])
    uv = [T.text(r[group[0]]) if group and r[group[0]] is not None else f"row{i}" for i, r in enumerate(valid)]

    # Refused before any model sees valid: these tries are not logged, since nothing was looked at.
    try:
        findings = L.lint([cand], target, split["mode"] == "group", split["mode"] == "time",
                          [Path(d).name for d in brief.get("data", [])])
    except (OSError, ValueError, SyntaxError) as e:
        R.die(f"leaklint cannot read {args.candidate}: {e}", R.USAGE)
    blocks = [f for f in findings if f["severity"] == "BLOCK"]
    cand_sha = R.sha256_file(cand)
    gates = [RF.gate(ws),
             R.gate("candidate_leaklint_clean", not blocks, "; ".join(f"{f['code']} {f['where']}" for f in blocks)
                    if blocks else f"no BLOCK finding, {len(findings)} WARN"),
             R.gate("best_code_unchanged", best_path.is_file() and R.sha256_file(best_path) == best["sha256"],
                    f"{best['code']} as recorded" if best_path.is_file() and R.sha256_file(best_path) == best["sha256"]
                    else f"{best['code']} changed or is gone since it became the best; put it back (git) so the "
                         "candidate is compared with what was measured"),
             R.gate("candidate_differs", cand_sha != best["sha256"],
                    "the candidate is the best itself: there is no change to judge"
                    if cand_sha == best["sha256"] else "one change to judge")]
    failed = [g for g in gates if not g["pass"]]
    if failed:
        R.die("try refused, nothing run: " + "; ".join(f"{g['id']}: {g['detail']}" for g in failed), R.GATE_FAILED)

    tmp = Path(tempfile.mkdtemp(prefix=f"{R.NAME}-iterate-"))  # outside the project; removed below
    try:
        run = {name: AD.Adapter(args.python, path, root, tmp, cols, files["train"].suffix, target, rung, positive, task)
               for name, path in (("best", best_path), ("candidate", cand))}
        preds = {name: [fp(train, valid, seed=s) for s in range(args.seeds)] for name, fp in run.items()}
        shuffled = run["candidate"](train, valid, shuffle=0, seed=0)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    up = lambda a, b: (a - b) * (1 if M.METRICS[metric][1] else -1)  # noqa: E731
    try:
        by_seed = {k: [M.score(metric, yv, p) for p in v] for k, v in preds.items()}
        sa, sb = statistics.fmean(by_seed["best"]), statistics.fmean(by_seed["candidate"])
        gain = M.mean_gain(metric, yv, preds["best"], preds["candidate"])
        low, high = M.gain_ci(metric, yv, preds["best"], preds["candidate"], uv)
        s_sh, c_sh = M.score(metric, yv, shuffled), M.chance(metric, yv, shuffled)
        lift = up(sb, M.chance(metric, yv, preds["candidate"][0]))
    except ValueError as e:
        R.die(f"valid cannot be scored with {metric} ({e})", R.USAGE)
    noise = noise_floor(by_seed)
    carried = up(s_sh, c_sh) / lift if lift > 0 else 0.0
    ok, why = decide(gain, low, noise)
    if carried >= LEAK:
        ok, why = False, (f"trained on shuffled labels the candidate still scores {s_sh:.4f} (chance {c_sh:.4f}), "
                          f"keeping {carried:.0%} of its lift: it gets labels from somewhere else (the valid or test "
                          "file, a column built from the target)")

    old = best_path.read_text(encoding="utf-8", errors="replace").splitlines()
    new = cand.read_text(encoding="utf-8", errors="replace").splitlines()
    diff = list(difflib.unified_diff(old, new, best["code"], R._rel(cand, root), lineterm="", n=1))
    shown = {k: [round(s, 4) for s in v] for k, v in by_seed.items()}
    gates += [R.gate("noise_floor_measured", True, f"valid {metric} over {args.seeds} seeds: best "
                     f"{' '.join(map(str, shown['best']))}, candidate {' '.join(map(str, shown['candidate']))} "
                     f"(floor {noise:.4f})"),
              R.gate("shuffled_labels_fall_to_chance", carried < LEAK,
                     f"trained on shuffled labels: {s_sh:.4f} (chance {c_sh:.4f}), {max(carried, 0):.0%} of the lift")]
    n = tries_so_far(ws) + 1
    entry = {"n": n, "utc": R.now(), "change": args.change.strip(),
             "candidate": {"code": R._rel(cand, root), "sha256": cand_sha, "rung": rung},
             "best": best, "metric": metric, "seeds": args.seeds,
             "valid": {"best": round(sa, 4), "candidate": round(sb, 4), "by_seed": shown,
                       "shuffled": {"score": round(s_sh, 4), "chance": round(c_sh, 4), "kept": round(carried, 3)}},
             "gain": round(gain, 4), "ci": [round(low, 4), round(high, 4)], "noise_floor": round(noise, 4),
             "kept": ok, "why": why, "diff_lines": sum(s[:1] in "+-" for s in diff[2:]), "diff": diff[:200]}
    tries.append(entry)
    R.write_json(tries_path, tries)
    # code files are not receipt inputs: a candidate that was not kept may change; best_code_unchanged guards the best
    rec = R.write_receipt(ws, STAGE, gates, upstream=["04-split"], inputs=[files["train"], files["valid"]],
                          outputs=[tries_path],
                          metrics={"tries": n, "kept": sum(t["kept"] for t in tries),
                                   "best": entry["candidate"] if ok else best, "last": {"kept": ok, "gain": entry["gain"],
                                                                                        "ci": entry["ci"]}})

    print(f"{R.skill(STAGE)}: try {n}: {entry['change']}")
    print(f"  diff: {entry['diff_lines']} changed line(s) against {best['code']}, rung {rung}")
    for name, code, s in (("best", best["code"], sa), ("candidate", entry["candidate"]["code"], sb)):
        print(f"  {name:<9} {code}: valid {metric} {s:.4f} (mean); by seed {' '.join(map(str, shown[name]))}")
    print(f"  gain {gain:+.4f} (seed by seed, averaged), paired 95% interval [{low:+.4f}, {high:+.4f}], "
          f"noise floor {noise:.4f}")
    print(f"  shuffled labels: the candidate scores {s_sh:.4f} (chance {c_sh:.4f})")
    print(f"  {'KEPT' if ok else 'NOT KEPT'}: {why}")
    if n >= MANY:
        print(f"  note: {n} tries on valid so far. The best's valid score is now optimistic; only the test "
              "set, opened once by novibes-verdict, can say how good it is")
    print(f"receipt: {(ws / STAGE / 'RECEIPT.json').as_posix()} (status: {rec['status']})")
    code = entry["candidate"]["code"] if ok else best["code"]
    finish = (f"python {code} (its full run rewrites the predictions cv_report reads), then cv_report.py --code "
              f"{code} --apply and calibrate.py, then {R.skill('09-verdict')}") if ok or kept else R.skill('09-verdict')
    if ok:
        print(f"next: {code} is the best now. Keep it unchanged. For the next idea, copy it and change one thing. "
              f"When done: {finish}")
        return R.OK
    print(f"next: {code} stays the best. Try another single change, or stop: {finish}")
    return R.GATE_FAILED


if __name__ == "__main__":
    sys.exit(main())
