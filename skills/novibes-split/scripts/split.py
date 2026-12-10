"""Split stage: train, valid and a sealed test set, cut so the test set measures what deployment will see.

Usage: python split.py               dry run: report the split and its gates; writes nothing
       python split.py --apply       write train, valid, the sealed test vault, split.json and the receipt
Options: --ws DIR                workspace folder (default: novibes)
         --by auto|group|time|random   how to cut (default auto: group when the data has an entity column,
                                 time when it has a time column, random when neither; both: you must choose)
         --test 0.15 --valid 0.15   share of rows for each (whole entities or time steps, so roughly)
         --seed 0                which entities or rows land in test (group and random modes)
         --waive GATE=REASON     accept a failing gate on purpose; the reason is recorded in the receipt
Exit: 0 ok | 1 a gate failed | 2 usage (bad option, or auto cannot choose) | 3 scrub receipt missing or stale
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import receipt as R  # noqa: E402
import table as T  # noqa: E402
import twins as W  # noqa: E402
import vault as V  # noqa: E402

STAGE = "04-split"
NEAR, NEAR_MAX = 0.9, 0.005
SPLITS = ("train", "valid", "test")
WAIVABLE = ("no_shared_entities", "time_order", "no_exact_twins", "few_near_twins")


def order(seed: int, x: str) -> str:
    return hashlib.sha256(f"{seed}:{x}".encode("utf-8")).hexdigest()


def fill(units: list[list[int]], test: float, valid: float, contiguous: bool = False) -> dict[int, str]:
    """Place whole units in order: a unit joins test, else valid, while that keeps the split closest to
    its share; else train. contiguous (time): a split passed over stays closed, so test is the latest
    period. Otherwise a unit too big for test goes on, and smaller units after it still fill test."""
    n = sum(len(u) for u in units)
    room, open_, out = {"test": test * n, "valid": valid * n}, ["test", "valid"], {}
    for u in units:
        fits = [s for s in open_ if len(u) / 2 < room[s]]
        if contiguous:
            open_ = open_[open_.index(fits[0]):] if fits else []
        side = fits[0] if fits else "train"
        if side != "train":
            room[side] -= len(u)
        out.update(dict.fromkeys(u, side))
    return out


def entities(rows: list[dict], group: list[str]) -> list[list[int]]:
    """Rows that share a value in any group column are one unit (a person in two stores joins both).
    A row with no group value is a unit of its own."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = x = parent[parent[x]]
        return x

    keys = [[(c, T.text(r[c])) for c in group if r[c] is not None] for r in rows]
    for k in keys:
        for x in k[1:]:
            parent[find(x)] = find(k[0])
    units = defaultdict(list)
    for i, k in enumerate(keys):
        units[find(k[0]) if k else ("row", i)].append(i)
    return list(units.values())


def times(rows: list[dict], col: str) -> list:
    """The time column as comparable values (None where empty). Exits when it is not dates or numbers."""
    vals = T.time_values([r[col] for r in rows])
    if vals is None:
        p = T.column_profile([r[col] for r in rows])
        R.die(f"the time column {col} is {p['type']} {p['date_formats'] or ''}: cast it to one date format or a "
              f"number in {R.skill('02-clean')} first", R.USAGE)
    return vals


def assign(mode, rows, group, tvals, strata, seed, test, valid) -> dict[int, str]:
    if mode == "group":
        def key(u):  # the unit's group values, or the row itself when it has none: never the row's position
            r = rows[u[0]]
            vals = [f"{c}={T.text(r[c])}" for c in group if r[c] is not None]
            return json.dumps(vals or [T.text(v) for v in r.values()], ensure_ascii=False)
        return fill(sorted(entities(rows, group), key=lambda u: order(seed, key(u))), test, valid)
    if mode == "time":  # latest time steps first: test is the most recent period, then valid, then train
        steps = defaultdict(list)
        for i, t in enumerate(tvals):
            steps[t].append(i)
        dated = sorted((t for t in steps if t is not None), reverse=True)
        out = fill([steps[t] for t in dated], test, valid, contiguous=True)
        out.update(dict.fromkeys(steps.get(None, []), "train"))  # time_complete fails on these anyway
        return out
    out, by_class = {}, defaultdict(list)  # random, stratified by class so every split keeps the balance
    for i, r in enumerate(rows):
        by_class[strata[i]].append(i)
    for idx in by_class.values():
        idx.sort(key=lambda i: order(seed, json.dumps([T.text(v) for v in rows[i].values()], ensure_ascii=False)))
        out.update(fill([[i] for i in idx], test, valid))
    return out


def gates_for(mode, rows, nums, side, group, tcol, tvals, content, valid) -> tuple[list[dict], dict]:
    """The gates, plus numbers for split.json. side[i] is train, valid or test."""
    idx = {s: [i for i in range(len(rows)) if side[i] == s] for s in SPLITS}
    sizes = {s: len(idx[s]) for s in SPLITS}
    want = {"train": True, "valid": valid > 0, "test": True}
    empty = [s for s in SPLITS if want[s] and not sizes[s]]
    gates = [R.gate("splits_not_empty", not empty, f"train {sizes['train']}, valid {sizes['valid']}, "
                                                   f"test {sizes['test']} rows" + (f"; empty: {empty}" if empty else ""))]
    if mode == "time":
        missing = sum(1 for t in tvals if t is None)
        gates.append(R.gate("time_complete", not missing, f"{missing} rows have no {tcol}: a time split cannot "
                            "place them; fill or drop them in clean" if missing else f"every row has a {tcol}"))
    if group:
        shared = {c: n for c in group if (n := sum(1 for sides in _sides(rows, side, c).values() if len(sides) > 1))}
        gates.append(R.gate("no_shared_entities", not shared, f"values in more than one split: {shared}" if shared
                            else f"every {', '.join(group)} value sits in one split"))
    if tcol:
        spans = [(s, min(ts), max(ts)) for s in SPLITS if (ts := [tvals[i] for i in idx[s] if tvals[i] is not None])]
        late = [f"{a} ends {_t(hi)}, after {b} starts {_t(lo)}" for (a, _, hi), (b, lo, _) in zip(spans, spans[1:])
                if hi >= lo]
        gates.append(R.gate("time_order", not late, "; ".join(late) if late else
                            " < ".join(f"{s} {_t(lo)}..{_t(hi)}" for s, lo, hi in spans)))
    held = idx["valid"] + idx["test"]
    key = lambda i: json.dumps([T.text(rows[i][c]) for c in content], ensure_ascii=False)  # noqa: E731
    train_keys = {key(i) for i in idx["train"]}
    exact = sum(1 for i in held if key(i) in train_keys) if content else 0
    gates.append(R.gate("no_exact_twins", not exact, f"{exact} valid/test rows equal a train row in every "
                        f"compared column ({', '.join(content)})" if exact else
                        f"no valid/test row equals a train row ({len(content)} compared columns)"))
    near = W.twins([W.shingles(rows[i], content) for i in idx["train"]], NEAR,
                   probes=[W.shingles(rows[i], content) for i in held])
    share = len(near) / len(held) if held else 0
    gates.append(R.gate("few_near_twins", share < NEAR_MAX,
                        f"{len(near)} of {len(held)} valid/test rows ({share:.1%}) have text 90%+ the same as a "
                        f"train row; the limit is {NEAR_MAX:.1%}"))
    pairs = [(nums[held[j]], nums[idx["train"][i]], round(jac, 2))
             for j, (i, jac) in sorted(near.items())[:5]]
    return gates, {"sizes": sizes, "exact_twins": exact, "near_twins": len(near), "near_examples": pairs}


def _sides(rows, side, col) -> dict:
    seen = defaultdict(set)
    for i, r in enumerate(rows):
        if r[col] is not None:
            seen[T.text(r[col])].add(side[i])
    return seen


def _t(v) -> str:
    return v.isoformat().removesuffix("T00:00:00") if hasattr(v, "isoformat") else str(v)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ws", default=R.NAME, help="workspace folder (default: %(default)s)")
    ap.add_argument("--apply", action="store_true", help="write outputs and the receipt")
    ap.add_argument("--by", choices=("auto", "group", "time", "random"), default="auto")
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--valid", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--waive", action="append", default=[], metavar="GATE=REASON")
    args = ap.parse_args()
    if not (0 < args.test < 1 and 0 <= args.valid < 1 and args.test + args.valid < 1):
        R.die("--test must be above 0, --valid 0 or more, and together below 1", R.USAGE)
    waivers = R.waivers(args.waive, WAIVABLE)

    ws = Path(args.ws)
    scrub = R.require(ws, "03-scrub")[0]
    brief = json.loads((ws / "00-start" / "brief.json").read_text(encoding="utf-8"))
    src = next(ws.resolve().parent / o["path"] for o in scrub["outputs"]
               if Path(o["path"]).name.startswith("scrubbed."))
    kind = src.suffix.lower()
    cols, records, _ = T.read(src)
    nums, rows = [n for n, _ in records], [r for _, r in records]
    roles = R.roles(ws)
    group = [c for c in cols if roles.get(c) == "group"]
    tcols = [c for c in cols if roles.get(c) == "time"]
    if len(tcols) > 1:
        R.die(f"more than one column has role time ({', '.join(tcols)}): keep one in 01-audit/decisions.json",
              R.USAGE)
    tcol = tcols[0] if tcols else None
    target = next((c for c in cols if roles.get(c) == "target"), None)

    mode = args.by
    if mode == "auto":
        if group and tcol:
            R.die(f"the data has entities ({', '.join(group)}) and a time column ({tcol}); ask the user how the "
                  f"model will be used, then rerun with one of:\n"
                  f"  --by time   new periods for customers seen before; also --waive no_shared_entities=REASON\n"
                  f"  --by group  customers never seen before; also --waive time_order=REASON if it fails", R.USAGE)
        mode = "group" if group else "time" if tcol else "random"
    if mode == "group" and not group:
        R.die("--by group needs a column with role group (the brief's entity_key)", R.USAGE)
    if mode == "time" and not tcol:
        R.die("--by time needs a column with role time (the brief's time_column)", R.USAGE)

    tvals = times(rows, tcol) if tcol else []
    classed = brief.get("task") in ("binary", "multiclass") and target
    strata = [T.text(r[target]) if classed else "" for r in rows]
    side = assign(mode, rows, group, tvals, strata, args.seed, args.test, args.valid)
    content = [c for c in cols if roles.get(c) not in ("id", "group", "time", "drop")
               and not (brief.get("track") == "tabular" and roles.get(c) == "target")]
    gates, numbers = gates_for(mode, rows, nums, side, group, tcol, tvals, content, args.valid)
    notes = R.waive(gates, waivers)
    passed = all(g["pass"] for g in gates)
    balance = {s: dict(Counter(strata[i] for i in range(len(rows)) if side[i] == s)) for s in SPLITS} if classed \
        else {}
    opened = sum(1 for e in R.ledger_read(ws)[0] if e.get("event") == "unseal")
    report(mode, tcol, group, numbers, balance, gates, notes, opened, args.apply)
    if not args.apply:
        print(f"next: {'run split.py --apply' if passed else 'fix the problem above (or waive it with a reason the user gives) and rerun the dry run'}")
        return R.OK if passed else R.GATE_FAILED

    outputs = []
    if passed:
        part = {s: [r for i, r in enumerate(rows) if side[i] == s] for s in SPLITS}
        for s in ("train", "valid"):
            path = ws / STAGE / f"{s}{kind}"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(T.dumps(cols, part[s], kind).encode("utf-8"))
            outputs.append(path)
        try:
            key = V.workspace_key(ws, create=True)
        except LookupError as e:
            R.die(f"{e} Delete {(ws / 'key_id').as_posix()} to make a new key, then rerun every stage from "
                  f"{R.skill('03-scrub')} on.", R.GATE_FAILED)
        sealed = V.seal(T.dumps(cols, part["test"], kind).encode("utf-8"), key)
        outputs.append(R.write_json(ws / STAGE / "vault.json",
                                    {"rows": len(part["test"]), "format": kind, "columns": cols, **sealed}))
        outputs.append(R.write_json(ws / STAGE / "split.json", {
            "mode": mode, "seed": args.seed, "test": args.test, "valid": args.valid, "group": group,
            "time_column": tcol, "compared_columns": content, "class_balance": balance, **numbers,
            "waivers": {g["id"]: g["waived"] for g in gates if g.get("waived")}}))
    rec = R.write_receipt(ws, STAGE, gates, inputs=[src], outputs=outputs, upstream=["03-scrub"],
                          metrics={"mode": mode, **numbers["sizes"], "waived": [g["id"] for g in gates
                                                                                if g.get("waived")]})
    print(f"receipt: {(ws / STAGE / 'RECEIPT.json').as_posix()} (status: {rec['status']})")
    if rec["status"] != "pass":
        return R.GATE_FAILED
    track = R.TRACKS.get(brief.get("track"), R.TRACKS["tabular"])
    print(f"next: {R.skill(track[track.index(STAGE) + 1])}. The test set stays sealed until "
          f"{R.skill('09-verdict')}; open it only with unseal.py, which logs every open.")
    return R.OK


def report(mode, tcol, group, numbers, balance, gates, notes, opened, apply) -> None:
    print(f"{R.skill(STAGE)}: {'apply' if apply else 'dry run (nothing written)'}")
    how = {"group": f"by entity ({', '.join(group)}): an entity's rows all land in one split",
           "time": f"by time ({tcol}): test is the latest period, valid the one before",
           "random": "random rows, stratified by class when there is one"}[mode]
    print(f"  mode: {how}")
    n = sum(numbers["sizes"].values()) or 1
    print("  " + ", ".join(f"{s} {k} ({k / n:.0%})" for s, k in numbers["sizes"].items()))
    for s, counts in balance.items():
        total = sum(counts.values()) or 1
        print(f"    {s:<5} classes: " + ", ".join(f"{c}: {k / total:.0%}" for c, k in sorted(counts.items())))
    for a, b, jac in numbers["near_examples"]:
        print(f"    near twin: held-out row {a} ~ train row {b} (Jaccard {jac})")
    for g in gates:
        print(f"  {'ok  ' if g['pass'] else 'FAIL'} {g['id']:<18} {g['detail']}")
    for note in notes:
        print(f"  note: {note}")
    if opened:
        print(f"  note: the test set was opened {opened}x before; a new split does not reset that count")


if __name__ == "__main__":
    sys.exit(main())
