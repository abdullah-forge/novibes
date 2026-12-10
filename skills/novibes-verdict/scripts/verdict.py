"""verdict ("Reviewer 2"): attacks the chosen model's score on train and valid, then opens the sealed test set
once and rules SHIP, DON'T SHIP or INCONCLUSIVE. The ruling is computed here, from numbers, never by the agent.

Usage: python verdict.py --adapter train.py           dry run: the attacks only; the test set stays sealed
       python verdict.py --adapter train.py --apply   the attacks, then the test set (opened once, logged)
Options: --ws DIR              workspace folder (default: novibes)
         --adapter FILE        the training code cv_report checked, with a fit-predict mode (below)
         --python EXE          the Python that has the adapter's libraries (default: the one running this)
         --claimed NUMBER      the score that was reported, shown next to the honest one on the card
         --waive GATE=REASON   accept a failing gate on purpose (no_single_column_carries_it,
                               holds_when_resplit, test_opened_once); the reason goes on the card
Adapter: EXE FILE --fit-predict TRAIN SCORE OUT --rung RUNG [--positive CLASS]
  fits RUNG on TRAIN (with the target), predicts SCORE (target removed), writes OUT as row,pred. The ladder
  template in novibes-tabular has this mode. It runs in the project folder, as an argument list.
Exit: 0 SHIP | 1 DON'T SHIP or INCONCLUSIVE | 2 usage | 3 an upstream receipt is missing or stale
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import claims as C  # noqa: E402
import metrics as M  # noqa: E402
import receipt as R  # noqa: E402
import table as T  # noqa: E402
import vault as V  # noqa: E402

STAGE = "09-verdict"
WAIVABLE = ("no_single_column_carries_it", "holds_when_resplit", "test_opened_once")
ATTACKS = ("shuffled_labels_fall_to_chance", "no_single_column_carries_it", "holds_when_resplit")
CARRY, HOLDOUT = 0.5, 0.2  # one column (or shuffled labels) keeping half the lift is a question; hold out 20%
SHUFFLES = 3
SAYS = {"SHIP": "Reviewer 2 found nothing to object to. This time.",
        "DON'T SHIP": "Reviewer 2 is not impressed.", "INCONCLUSIVE": "Reviewer 2 wants more evidence."}


class Adapter:
    """Runs the user's training code on files prepared here. Train files keep the target; score files lose it."""

    def __init__(self, args, cwd: Path, tmp: Path, cols, kind, target, rung, positive, task):
        self.cmd = [args.python, str(Path(args.adapter).resolve())]
        self.cwd, self.tmp, self.cols, self.kind, self.target = cwd, tmp, cols, kind, target
        self.rung, self.positive, self.task, self.calls = rung, positive, task, 0

    def __call__(self, train, rows, drop=(), shuffle: int | None = None) -> list:
        """Predictions for rows, trained on train without the drop columns, its labels shuffled by seed shuffle."""
        keep = [c for c in self.cols if c not in drop]
        if shuffle is not None:
            ys = [r[self.target] for r in train]
            random.Random(shuffle).shuffle(ys)
            train = [{**r, self.target: v} for r, v in zip(train, ys)]
        tr, sc, out = (self.tmp / f"train{self.kind}", self.tmp / f"score{self.kind}", self.tmp / "out.csv")
        tr.write_text(T.dumps(keep, train, self.kind), encoding="utf-8")
        sc.write_text(T.dumps([c for c in keep if c != self.target], rows, self.kind), encoding="utf-8")
        out.unlink(missing_ok=True)
        cmd = [*self.cmd, "--fit-predict", str(tr), str(sc), str(out), "--rung", self.rung]
        cmd += ["--positive", self.positive] if self.positive is not None else []
        res = subprocess.run(cmd, cwd=self.cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        self.calls += 1
        if res.returncode:
            R.die(f"the adapter failed (exit {res.returncode}): {(res.stderr or res.stdout).strip()[-800:]}", R.USAGE)
        preds = {}
        try:
            with open(out, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    i = int(r["row"])
                    if i in preds:
                        raise ValueError(f"row {i} twice")
                    preds[i] = r["pred"] if self.task == "multiclass" else float(r["pred"])
        except (OSError, KeyError, TypeError, ValueError) as e:
            R.die(f"the adapter's output is not row,pred ({e})", R.USAGE)
        if set(preds) != set(range(len(rows))):
            R.die(f"the adapter predicted {len(preds)} rows, not each of the {len(rows)} it was given once", R.USAGE)
        if self.task == "binary" and not all(0 <= p <= 1 for p in preds.values()):
            R.die("the adapter's binary predictions must be probabilities in [0, 1]", R.USAGE)
        return [preds[i] for i in range(len(rows))]


def held_out(how: str, rows, group, tcol) -> set[int] | None:
    """Rows a re-split holds out: whole entities in hash order, or the latest time steps. None: cannot cut."""
    n, out = len(rows), set()
    if how == "entity":
        units = {}
        for i, r in enumerate(rows):  # shortcut: the first entity column only, as cv_report resamples
            units.setdefault(T.text(r[group[0]]) if r[group[0]] is not None else f"row{i}", []).append(i)
        for u in sorted(units, key=lambda u: hashlib.sha256(f"verdict:{u}".encode("utf-8")).hexdigest()):
            if len(out) + len(units[u]) > HOLDOUT * n and out:
                break
            out.update(units[u])
        return out
    vals = T.time_values([r[tcol] for r in rows])
    if vals is None:
        return None
    steps = {}
    for i, v in enumerate(vals):
        if v is not None:
            steps.setdefault(v, []).append(i)
    for t in sorted(steps, reverse=True):
        if len(out) + len(steps[t]) > HOLDOUT * n and out:
            break
        out.update(steps[t])
    return out if len(out) < n else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ws", default=R.NAME, help="workspace folder (default: %(default)s)")
    ap.add_argument("--adapter", required=True, help="the training code, with a --fit-predict mode")
    ap.add_argument("--python", default=sys.executable, help="interpreter for the adapter (default: this one)")
    ap.add_argument("--claimed", help="the reported score, e.g. 0.97")
    ap.add_argument("--apply", action="store_true", help="open the test set (once, logged) and write the verdict")
    ap.add_argument("--waive", action="append", default=[], metavar="GATE=REASON")
    args = ap.parse_args()
    waivers = R.waivers(args.waive, WAIVABLE)
    if args.claimed is not None and not C.NUMBER.fullmatch(args.claimed):
        R.die(f"--claimed {args.claimed!r}: give the number as it was reported, e.g. 0.97 or 97%", R.USAGE)

    ws = Path(args.ws)
    R.require(ws, "06T-calibrate")  # and through it every stage before
    brief = json.loads((ws / "00-start" / "brief.json").read_text(encoding="utf-8"))
    if brief.get("track") != "tabular":
        R.die("verdict.py attacks tabular models; for a fine-tune run llm.py", R.USAGE)
    tab = R.check(ws, "05T-tabular")[0]
    adapter = Path(args.adapter)
    if not adapter.is_file() or R.sha256_file(adapter) not in {f["sha256"] for f in tab["inputs"]}:
        R.die(f"--adapter {args.adapter}: must be the training code cv_report checked (a --code file, unchanged)",
              R.USAGE)
    cv = json.loads((ws / "05T-tabular" / "cv_report.json").read_text(encoding="utf-8"))
    cal = json.loads((ws / "06T-calibrate" / "calibration.json").read_text(encoding="utf-8"))
    split = json.loads((ws / "04-split" / "split.json").read_text(encoding="utf-8"))
    split_rec = R.check(ws, "04-split")[0]
    task, metric, rung, positive = cv["task"], cv["metric"], cv["chosen"], cv.get("positive")
    higher = M.METRICS[metric][1]
    files = {Path(o["path"]).stem: ws.resolve().parent / o["path"] for o in split_rec["outputs"]
             if Path(o["path"]).stem in ("train", "valid")}
    cols, train = T.read(files["train"])[0], [r for _, r in T.read(files["train"])[1]]
    valid = [r for _, r in T.read(files["valid"])[1]] if "valid" in files else []
    if not valid:
        R.die("verdict attacks the model on the valid split; rerun novibes-split with --valid above 0", R.USAGE)
    roles = R.roles(ws)
    target = next(c for c in cols if roles.get(c) == "target")
    features = [c for c in cols if roles.get(c) == "feature"]
    group, tcol, mode = split.get("group") or [], split.get("time_column"), split["mode"]

    def labels(rows):
        vals = [T.text(r[target]) for r in rows]
        return ([int(v == positive) for v in vals] if task == "binary" else vals if task == "multiclass"
                else [T.to_number(v) for v in vals])

    def units(rows):
        return [T.text(r[group[0]]) if group and r[group[0]] is not None else f"row{i}" for i, r in enumerate(rows)]

    ytrain = labels(train)
    if task == "multiclass":
        const = max(set(ytrain), key=ytrain.count)
    else:
        const = sum(ytrain) / len(ytrain)

    def scored(y, pred, u) -> dict:
        lo, hi = M.ci(metric, y, pred, u)
        return {"score": round(M.score(metric, y, pred), 4), "ci": [round(lo, 4), round(hi, 4)]}

    def gain(s, base):  # how much better s is than base, in the metric's direction
        return s - base if higher else base - s

    def worst(s):  # the pessimistic end of a score's interval
        return s["ci"][0] if higher else s["ci"][1]

    def best(s):
        return s["ci"][1] if higher else s["ci"][0]

    yv, uv = labels(valid), units(valid)
    gates, out = [], {"ruling": None, "metric": metric, "rung": rung, "claimed": args.claimed,
                      "cv": cv["rungs"][rung], "valid": {}, "test": None}
    tmp = Path(tempfile.mkdtemp(prefix=f"{R.NAME}-verdict-"))  # outside the project; removed below
    try:
        fp = Adapter(args, ws.resolve().parent, tmp, cols, files["train"].suffix, target, rung, positive, task)
        try:
            base, dummy = scored(yv, fp(train, valid), uv), scored(yv, [const] * len(valid), uv)
        except ValueError as e:
            R.die(f"valid cannot be scored with {metric} ({e})", R.USAGE)
        floor = dummy["score"]
        lifted = gain(worst(base), floor) > 0  # beats the dummy beyond its own interval
        out["valid"].update(model=base, dummy=dummy)

        # 1. Labels shuffled in train: whatever the model still finds did not come from the labels it was given.
        # One shuffle can line up with the truth by luck (a few coarse bins); a leak survives every shuffle, so the
        # least lucky one decides. Chance is each one's predictions shuffled against valid: a dummy is no chance
        # level for f1 or accuracy.
        lift, sh = gain(base["score"], floor), []
        for s in range(SHUFFLES):
            p = fp(train, valid, shuffle=s)
            sh.append({"score": round(M.score(metric, yv, p), 4), "chance": chance(metric, yv, p)})
            sh[-1]["kept"] = round(gain(sh[-1]["score"], sh[-1]["chance"]) / lift, 3) if lifted else 0.0
        out["valid"]["shuffled"] = sh
        kept = min(s["kept"] for s in sh)
        said = ", ".join(f"{s['score']} (chance {s['chance']})" for s in sh)
        gates.append(R.gate("shuffled_labels_fall_to_chance", kept < CARRY,
                            f"trained on shuffled labels it still scores {said}, keeping at least {kept:.0%} of the "
                            "lift every time: it gets the labels from somewhere else (a file outside the split, the "
                            "valid labels, a column built from the target)" if kept >= CARRY else
                            f"trained on {SHUFFLES} shufflings of the labels: {said}"
                            + ("" if lifted else "; no lift over the dummy to keep")))

        # 2. Drop one feature at a time: a single column carrying the score is a post-outcome or ID leak suspect.
        if lifted:
            carried = {}
            for c in features:
                carried[c] = round(1 - gain(M.score(metric, yv, fp(train, valid, drop=[c])), floor) / lift, 3)
            out["valid"]["carried"] = carried
            top = max(carried, key=carried.get) if carried else None
            heavy = top is not None and carried[top] >= CARRY
            gates.append(R.gate("no_single_column_carries_it", not heavy,
                                f"{top} carries {carried[top]:.0%} of the lift over the dummy: is it known at the "
                                f"prediction moment ({brief.get('prediction_moment', 'see the brief')})? Ask the "
                                "user; waive with their answer only if it is" if heavy else
                                f"no column carries {CARRY:.0%} of the lift (most: {top} {carried.get(top, 0):.0%})"))
        else:
            gates.append(R.gate("no_single_column_carries_it", True, "skipped: no lift over the dummy on valid"))

        # 3. Re-split the pooled rows the way the split did not cut: the score must not fall below valid's.
        cuts = [h for h, ok in (("entity", group and mode != "group"), ("time", tcol and mode != "time")) if ok]
        fell, resplit, pool = [], {}, train + valid
        for how in cuts if lifted else []:
            held = held_out(how, pool, group, tcol)
            if held is None:
                resplit[how] = "cannot cut"
                continue
            rest, ho = [r for i, r in enumerate(pool) if i not in held], [pool[i] for i in sorted(held)]
            try:
                s = scored(labels(ho), fp(rest, ho), units(ho))
            except ValueError as e:
                resplit[how] = f"cannot score ({e})"
                continue
            resplit[how] = s
            if gain(base["score"], best(s)) > 0:
                fell.append(f"{'new entities' if how == 'entity' else 'the latest period'} score {s['score']} {s['ci']}")
        out["valid"]["resplit"] = resplit
        cut = "; ".join(f"{h} {s['score']} {s['ci']}" if isinstance(s, dict) else f"{h}: {s}" for h, s in resplit.items())
        gates.append(R.gate("holds_when_resplit", not fell,
                            f"valid scores {base['score']}, but {'; '.join(fell)}: the model leans on what the split "
                            "kept together" if fell else
                            f"re-split by {cut} vs valid {base['score']}" if resplit else
                            f"skipped: {'no lift over the dummy on valid' if not lifted else 'the split already cut by entity and time, or there are none'}"))

        events = R.ledger_read(ws)[0]
        since = max((i for i, e in enumerate(events) if e.get("event") == "receipt" and e.get("stage") == "04-split"),
                    default=-1)
        before = sum(1 for e in events[since + 1:] if e.get("event") == "unseal")
        gates.append(R.gate("test_opened_once", not before, f"the test set was opened {before}x before this verdict: "
                            "choices made after a look may fit it" if before else "no open before this verdict"))
        notes = R.waive(gates, waivers)
        attacked = all(g["pass"] for g in gates if g["id"] in ATTACKS)

        if args.apply and attacked:  # beats_dummy_on_test, added there, cannot be waived
            out["test"] = open_test(ws, fp, train, labels, units, scored, lambda m, d: gain(worst(m), best(d)) > 0,
                                    const, cal, task, gates)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    out["gates"], out["opened"] = gates, before + (out["test"] is not None)
    out["waivers"] = upstream_waivers(ws, brief) + [f"{STAGE} {g['id']}: {g['waived']}" for g in gates if g.get("waived")]
    report(out, notes, fp.calls)
    if not args.apply:
        ok = all(g["pass"] for g in gates)
        print("next: " + ("run verdict.py --apply with the same options; it opens the test set once" if ok else
                          "fix the problem above (or waive it with the user's reason) and rerun the dry run"))
        return R.OK if ok else R.GATE_FAILED
    out["ruling"] = ruling(gates, out["test"], higher)
    card = card_text(out)
    outputs = [R.write_json(ws / STAGE / "verdict.json", out), ws / STAGE / "VERDICT.md"]
    outputs[1].write_text(card, encoding="utf-8")
    rec = R.write_receipt(ws, STAGE, gates, upstream=["06T-calibrate"], outputs=outputs,
                          inputs=[adapter, ws / "05T-tabular" / "cv_report.json", ws / "06T-calibrate" / "calibration.json",
                                  ws / "04-split" / "vault.json", *files.values()],
                          metrics={"ruling": out["ruling"], "metric": metric,
                                   **({"test": out["test"]["model"]["score"]} if out["test"] and "model" in out["test"] else {}),
                                   "opened": out["opened"], "waived": [g["id"] for g in gates if g.get("waived")]})
    print(f"\n{card}\nreceipt: {(ws / STAGE / 'RECEIPT.json').as_posix()} (status: {rec['status']})")
    if out["ruling"] == "SHIP":
        print(f"next: {R.skill('10-ship')}. Report numbers only as VERDICT.md gives them; check a report with "
              "scripts/claims.py.")
        return R.OK
    return R.GATE_FAILED


def open_test(ws, fp, train, labels, units, scored, beats, const, cal, task, gates) -> dict:
    """Decrypts the test set in memory, logs the open as unseal.py does before a single row is read, and scores
    the frozen model."""
    vault = json.loads((ws / "04-split" / "vault.json").read_text(encoding="utf-8"))
    try:
        plain = V.unseal(vault, V.workspace_key(ws))
    except (LookupError, ValueError) as e:
        R.die(f"cannot open the test set: {e}", R.GATE_FAILED)
    R.ledger_append(ws, {"event": "unseal", "reason": R.skill(STAGE), "out": "memory",
                         "sha256": hashlib.sha256(plain).hexdigest()})
    rows = [r for _, r in T.parse(io.StringIO(plain.decode("utf-8-sig"), newline=""), vault["format"], "test")[1]]
    y, u = labels(rows), units(rows)
    raw = fp(train, rows)
    pred = M.calibrated(cal["calibration"], raw) if task == "binary" else raw
    test = {"rows": len(rows)}
    try:
        test.update(model=scored(y, pred, u), dummy=scored(y, [const] * len(rows), u))
    except ValueError as e:
        gates.append(R.gate("beats_dummy_on_test", False, f"the test set cannot be scored ({e})"))
        return test
    m, d = test["model"], test["dummy"]
    clear = beats(m, d)
    gates.append(R.gate("beats_dummy_on_test", clear, f"test {m['score']} {m['ci']} vs dummy {d['score']} {d['ci']}"
                        + ("" if clear else ": the intervals overlap, or the dummy is as good")))
    if task == "binary":
        t, th = cal["threshold"]["threshold"], cal["threshold"]
        acted = [q >= t for q in pred]
        tp = sum(1 for a, v in zip(acted, y) if a and v)
        test["threshold"] = {"threshold": t, "precision": round(tp / sum(acted), 4) if any(acted) else None,
                             "recall": round(tp / sum(y), 4) if sum(y) else None,
                             "cost_per_row": round(M.cost_at(pred, y, t, th["cost_fp"], th["cost_fn"]), 6),
                             "cost_never_act": round(sum(y) * th["cost_fn"] / len(y), 6)}
    return test


def chance(metric, y, pred, rounds: int = 50) -> float:
    """The score of these predictions once their link to the labels is broken: what learning nothing earns."""
    rng, p, total = random.Random(0), list(pred), 0.0
    for _ in range(rounds):
        rng.shuffle(p)
        total += M.score(metric, y, p)
    return round(total / rounds, 4)


def ruling(gates, test, higher) -> str:
    """SHIP: every gate passed. DON'T SHIP: an attack broke it, or on the test set it is no better than a constant.
    INCONCLUSIVE: anything else (the test opened more than once, or the model and dummy intervals overlap)."""
    failed = {g["id"] for g in gates if not g["pass"]}
    if not failed:
        return "SHIP"
    if failed & set(ATTACKS):
        return "DON'T SHIP"
    if "beats_dummy_on_test" in failed and test and "model" in test:
        m, d = test["model"]["score"], test["dummy"]["score"]
        if not (m > d if higher else m < d):
            return "DON'T SHIP"
    return "INCONCLUSIVE"


def upstream_waivers(ws, brief) -> list[str]:
    """Every waiver before this stage. require() already checked the chain, so the receipts are read as they are."""
    out = []
    for stage in R.TRACKS[brief["track"]][:R.TRACKS[brief["track"]].index(STAGE)]:
        path = ws / stage / "RECEIPT.json"
        rec = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}  # 08-iterate is optional
        out += [f"{stage} {g['id']}: {g['waived']}" for g in rec.get("gates", []) if g.get("waived")]
    return out


def card_text(out) -> str:
    """VERDICT.md: the ruling, the honest numbers next to the claimed one, and every gate."""
    r, metric, t, v, cv, claimed = out["ruling"], out["metric"], out["test"], out["valid"], out["cv"], out["claimed"]
    says = f"Reviewer 2 is not impressed by your {claimed}." if claimed and r == "DON'T SHIP" else SAYS[r]
    rows = []
    if claimed:
        honest = [x for x in ((t or {}).get("model", {}).get("score"), v["model"]["score"], cv["mean"])
                  if x is not None]
        rows.append(("Claimed", claimed if C.matches(*C.claim(claimed), honest) else f"~~{claimed}~~ (no receipt)",
                     ""))
    if t and "model" in t:
        rows += [(f"Honest test score (test opened {out['opened']}x)", t["model"]["score"], t["model"]["ci"]),
                 ("Dummy on test", t["dummy"]["score"], t["dummy"]["ci"])]
    else:
        rows.append(("Test score", "not opened: an attack failed, so the sealed test set waits for a fixed model"
                     if t is None else "the test set cannot be scored", ""))
    rows += [(f"CV over {len(cv['seeds'])} seeds", f"{cv['mean']} +/- {cv['std']}", cv["ci"]),
             ("Valid (refit on train)", v["model"]["score"], v["model"]["ci"])]
    lines = [f"# Reviewer 2: {r}", "", f"> {says}", "", f"| {metric} | score | 95% CI |", "|---|---|---|",
             *[f"| {a} | {b} | {c} |" for a, b, c in rows], "", "## Gates", ""]
    lines += [f"- {'ok' if g['pass'] else '**FAIL**'} `{g['id']}`: {g['detail']}" for g in out["gates"]]
    if out["opened"] > 1:
        lines += ["", f"**The test set was opened {out['opened']} times since the split.** Choices made after an "
                      "earlier look may fit it, so this score is optimistic."]
    lines += ["", "## Waivers", "", *([f"- {w}" for w in out["waivers"]] or ["none"])]
    if t and "threshold" in t:
        th = t["threshold"]
        lines += ["", "## Frozen threshold on test", "",
                  f"Acting at {th['threshold']}: precision {th['precision']}, recall {th['recall']}, cost per row "
                  f"{th['cost_per_row']} (never acting: {th['cost_never_act']})."]
    lines += ["", f"Every number comes from {R.NAME}/{STAGE}/verdict.json, recomputed here from the model's "
                  "predictions. Check a report or README against the receipts with scripts/claims.py.", ""]
    return "\n".join(lines)


def report(out, notes, calls) -> None:
    v = out["valid"]
    print(f"Reviewer 2 on valid ({out['metric']}, rung {out['rung']}, {calls} adapter runs): model "
          f"{v['model']['score']} {v['model']['ci']}, dummy {v['dummy']['score']} {v['dummy']['ci']}")
    for g in out["gates"]:
        print(f"  {'ok  ' if g['pass'] else 'FAIL'} {g['id']}: {g['detail']}")
    for n in notes:
        print(f"  note: {n}")
    print(f"test set: {'opened in memory and scored' if out['test'] is not None else 'still sealed'} "
          f"(opened {out['opened']}x since the split)")


if __name__ == "__main__":
    sys.exit(main())
