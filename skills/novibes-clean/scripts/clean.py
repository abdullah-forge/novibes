"""Clean stage: apply 02-clean/rules.json to the raw data as a replayable program, every row accounted for.

Usage: python clean.py --init    write rules.json suggested from the audit (never overwrites)
       python clean.py           dry run: show what each step would do; writes nothing
       python clean.py --apply   write the cleaned copy, change log, quarantine, profile and the receipt
Options: --ws DIR  workspace folder (default: novibes)
Exit: 0 ok | 1 a gate failed | 2 usage error | 3 start or audit receipt missing, failed or stale
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import receipt as R  # noqa: E402
import table as T  # noqa: E402

STAGE = "02-clean"
COMPARE = {"==": lambda a, b: a == b, "!=": lambda a, b: a != b, ">": lambda a, b: a > b,
           ">=": lambda a, b: a >= b, "<": lambda a, b: a < b, "<=": lambda a, b: a <= b}


class Refused(Exception):
    """A step that must not run as written. The message says what to change."""


def _cols(step: dict, key: str, cols: list) -> list:
    names = step.get(key)
    names = [names] if isinstance(names, str) else names
    if not (isinstance(names, list) and names and all(isinstance(c, str) for c in names)):
        raise Refused(f"needs \"{key}\": a column name or a list of them")
    missing = [c for c in names if c not in cols]
    if missing:
        raise Refused(f"no such column: {', '.join(missing)}")
    return names


def _reason(step: dict) -> str:
    if not str(step.get("reason") or "").strip():
        raise Refused("needs a \"reason\"")
    return step["reason"]


def _cell_ops(fn):
    """Wrap a per-cell function into a step: (step, cols, rows, ctx) -> (cols, rows, quarantined, dropped, changes)."""
    def op(step, cols, rows, ctx):
        names = fn.columns(step, cols)
        changes = []
        for rid, r in rows:
            for c in names:
                new = fn(step, r[c])
                if ctx["encode"](new) != ctx["encode"](r[c]):
                    changes.append((rid, c, r[c], new))
                    r[c] = new
        return cols, rows, [], [], changes, f"{len(changes)} cell(s) changed"
    op.touches = fn.columns
    return op


def _trim(step, v):
    return (v.strip() or None) if isinstance(v, str) else v
_trim.columns = lambda step, cols: _cols(step, "columns", cols)


def _null_sentinels(step, v):
    values = step["values"]
    return None if v is not None and not isinstance(v, (dict, list)) and T.text(v) in values else v
def _null_cols(step, cols):
    if not (isinstance(step.get("values"), list) and step["values"] and all(isinstance(x, str) for x in step["values"])):
        raise Refused("needs \"values\": a list of texts to turn into empty cells, e.g. [\"-999\", \"N/A\"]")
    return _cols(step, "columns", cols)
_null_sentinels.columns = _null_cols


def _replace(step, v):
    return step["map"].get(T.text(v), v) if v is not None and not isinstance(v, (dict, list)) else v
def _replace_cols(step, cols):
    if not (isinstance(step.get("map"), dict) and step["map"]):
        raise Refused("needs \"map\": {\"old\": \"new\", ...}")
    return _cols(step, "column", cols)
_replace.columns = _replace_cols


def cast(step, cols, rows, ctx):
    c = _cols(step, "column", cols)[0]
    to, fmt = step.get("to"), step.get("format")
    if to not in ("int", "float", "bool", "date"):
        raise Refused("needs \"to\": int, float, bool or date")
    formats = [fmt] if isinstance(fmt, str) else fmt
    if to == "date" and not (isinstance(formats, list) and formats and all(isinstance(f, str) for f in formats)):
        raise Refused("a date cast needs an explicit \"format\" such as \"%d/%m/%Y\"; never let a parser guess")
    if to == "date" and any("CHOOSE" in f for f in formats):
        raise Refused(f"pick one date format for {c} (more than one parses every value; ask the user which is right)")
    if to in ("int", "float") and not step.get("allow_leading_zeros"):
        zeros = sorted({r[c] for _, r in rows if isinstance(r[c], str) and T.LEADING_ZERO_RE.match(r[c])})
        if zeros:
            raise Refused(f"{c} has leading zeros ({', '.join(zeros[:3])}): it is a code, and a number cast would turn "
                          f"02134 into 2134. Keep it as text, or set \"allow_leading_zeros\": true if they mean nothing")

    def parse(v):
        if to in ("int", "float"):
            x = T.to_number(v)
            if x is None or (to == "int" and isinstance(x, float)):
                return None
            return float(x) if to == "float" else x
        if to == "bool":
            return T.to_bool(v)
        for f in formats:
            d = T.to_date(v, f)
            if d:
                return d.isoformat() if any(t in f for t in T.TIME_DIRECTIVES) else d.date().isoformat()
        return None

    out, quarantined, changes, bad = [], [], [], []
    for rid, r in rows:
        v = r[c]
        new = v if v is None else parse(v)
        if v is not None and new is None:
            bad.append((rid, r, v))
            continue
        if ctx["encode"](new) != ctx["encode"](v):
            changes.append((rid, c, v, new))
            r[c] = new
        out.append((rid, r))
    if bad and step.get("on_fail") != "quarantine":
        shown = ", ".join(repr(v) for _, _, v in bad[:3])
        raise Refused(f"{len(bad)} value(s) in {c} do not parse as {to} (e.g. {shown}); casts run only when every "
                      f"value parses. Fix them first (trim, null_sentinels), or set \"on_fail\": \"quarantine\"")
    quarantined = [(rid, f"{c}={v!r} does not parse as {to}") for rid, _, v in bad]
    return cols, out, quarantined, [], changes, f"{len(rows) - len(bad)} parsed, {len(bad)} quarantined"
cast.touches = lambda step, cols: _cols(step, "column", cols)


def dedupe(step, cols, rows, ctx):
    first, out, dropped = {}, [], []
    for rid, r in rows:
        key = json.dumps([T.text(r[c]) for c in cols], ensure_ascii=False)
        if key in first:
            dropped.append((rid, f"exact duplicate of row {first[key]}"))
        else:
            first[key] = rid
            out.append((rid, r))
    return cols, out, [], dropped, [], f"{len(dropped)} duplicate row(s) dropped"


def drop_columns(step, cols, rows, ctx):
    names = _cols(step, "columns", cols)
    _reason(step)
    if ctx["target"] in names:
        raise Refused(f"never drops the target {ctx['target']}")
    for _, r in rows:
        for c in names:
            del r[c]
    return [c for c in cols if c not in names], rows, [], [], [], f"dropped {', '.join(names)}"


def drop_rows(step, cols, rows, ctx):
    where = step.get("where") if isinstance(step.get("where"), dict) else {}
    c = _cols(where, "column", cols)[0]
    how, value = where.get("op"), where.get("value")
    _reason(step)
    if how == "is_null":
        hit = lambda v: v is None  # noqa: E731
    elif how in COMPARE:
        # "5" orders as a number (as text, "10" < "5"); ISO dates do not parse, so they order as text
        numeric = (isinstance(value, (int, float)) and not isinstance(value, bool)) or (
            how not in ("==", "!=") and isinstance(value, str) and T.to_number(value) is not None)
        bound = T.to_number(T.text(value)) if numeric else T.text(value)
        def hit(v):
            if v is None:
                return False
            x = T.to_number(T.text(v)) if numeric else T.text(v)
            return x is not None and COMPARE[how](x, bound)
    else:
        raise Refused("needs \"where\": {\"column\": ..., \"op\": one of ==, !=, >, >=, <, <=, is_null, \"value\": ...}")
    out, dropped = [], []
    for rid, r in rows:
        if hit(r[c]):
            dropped.append((rid, f"{c} {how} {value!r}: {step['reason']}"))
        else:
            out.append((rid, r))
    return cols, out, [], dropped, [], f"{len(dropped)} row(s) dropped"


def scale(step, cols, rows, ctx):
    c = _cols(step, "column", cols)[0]
    factor, where = step.get("factor"), step.get("where")
    _reason(step)
    if not isinstance(factor, (int, float)) or isinstance(factor, bool):
        raise Refused("needs a numeric \"factor\"")
    if where is not None and not (isinstance(where, dict) and _cols(where, "column", cols) and "equals" in where):
        raise Refused("\"where\" needs {\"column\": ..., \"equals\": ...}")
    changes = []
    for rid, r in rows:
        if r[c] is None or (where and T.text(r[where["column"]]) != T.text(where["equals"])):
            continue
        x = T.to_number(T.text(r[c]))
        if x is None:
            raise Refused(f"row {rid}: {c}={r[c]!r} is not a number; cast or fix it first")
        changes.append((rid, c, r[c], x * factor))
        r[c] = x * factor
    return cols, rows, [], [], changes, f"{len(changes)} cell(s) scaled"
scale.touches = lambda step, cols: _cols(step, "column", cols)


def join(step, cols, rows, ctx):
    name, key, how = step.get("file"), step.get("on"), step.get("how", "left")
    if name not in ctx["files"]:
        raise Refused("\"file\" must be one of the brief's data files, so its hash is in the receipts")
    if how not in ("left", "inner"):
        raise Refused("\"how\" must be left or inner")
    rcols, records, bad = T.read(ctx["root"] / name, encoding=step.get("encoding", "utf-8-sig"))
    if bad:
        raise Refused(f"{name} has {len(bad)} malformed record(s); fix them first")
    if key not in cols or key not in rcols:
        raise Refused(f"\"on\" must be a column in both tables ({key!r})")
    bring = step.get("columns") or [c for c in rcols if c != key]
    clash = [c for c in bring if c in cols or c not in rcols]
    if clash:
        raise Refused(f"columns already present or not in {name}: {', '.join(clash)}; list \"columns\" to bring")
    lookup, dupes = {}, set()
    for _, r in records:
        k = T.text(r[key])
        if r[key] is None:
            continue
        if k in lookup:
            dupes.add(k)
        lookup[k] = r
    if dupes:
        raise Refused(f"{key} repeats in {name} (e.g. {sorted(dupes)[:3]}): the join would duplicate rows")
    out, dropped, unmatched = [], [], 0
    for rid, r in rows:
        match = lookup.get(T.text(r[key])) if r[key] is not None else None
        if match is None and how == "inner":
            dropped.append((rid, f"no {key}={r[key]!r} in {name} (inner join)"))
            continue
        unmatched += match is None
        r.update({c: (match or {}).get(c) for c in bring})
        out.append((rid, r))
    if rows and unmatched == len(rows):
        raise Refused(f"no row matched on {key}: compare its type and spelling in both files (e.g. {rows[0][1][key]!r} "
                      f"and {next(iter(lookup), None)!r})")
    for c in bring:
        ctx["origin"][c] = name
    return cols + bring, out, [], dropped, [], f"added {', '.join(bring)}; {unmatched} row(s) without a match"


OPS = {"trim": _cell_ops(_trim), "null_sentinels": _cell_ops(_null_sentinels), "replace": _cell_ops(_replace),
       "cast": cast, "dedupe": dedupe, "drop_columns": drop_columns, "drop_rows": drop_rows, "scale": scale,
       "join": join}


def needs_decision(step: dict, target: str, dropped: int) -> str | None:
    """Never-automatic actions: a person decides them, and answers.json records it."""
    op, named = step.get("op"), step.get("column", step.get("columns"))
    if op == "drop_rows":
        return "deletes rows (outliers, a class, bad records)"
    if op == "join" and dropped:
        return f"an inner join drops {dropped} row(s) without a match"
    if op in ("replace", "scale", "null_sentinels") and target in ([named] if isinstance(named, str) else named or []):
        return "changes the target's values (labels)"
    return None


# ---- the program ----

def run(rules: dict, ctx: dict) -> dict:
    """Run every step from the raw input. Pure apart from reading files."""
    cols, records, bad = T.read(ctx["root"] / ctx["input"], encoding=rules.get("encoding", "utf-8-sig"))
    rows = [(rid, dict(r)) for rid, r in records]
    raw = {rid: r for rid, r in records}
    ctx["origin"] = {c: ctx["input"] for c in cols}
    log = [{"step": 0, "op": "read", "rows_in": len(records) + len(bad), "rows_out": len(rows),
            "quarantined": len(bad), "dropped": 0, "detail": f"{len(bad)} malformed record(s) quarantined"}]
    quarantine = [{"row": n, "step": 0, "op": "read", "reason": why, "raw": cells} for n, why, cells in bad]
    changes, touched, failure = [], set(), None
    for i, step in enumerate(rules["steps"], 1):
        op = step.get("op") if isinstance(step, dict) else None
        rows_in = len(rows)
        try:
            if op not in OPS:
                raise Refused(f"unknown op {op!r}; use one of {', '.join(OPS)}")
            fn = OPS[op]
            if hasattr(fn, "touches"):
                touched.update(fn.touches(step, cols))
            cols, rows, q, d, ch, detail = fn(step, cols, rows, ctx)
            why = needs_decision(step, ctx["target"], len(d))
            if why and not str(ctx["answers"].get(step.get("decision")) or "").strip():
                raise Refused(f"{why}: a person must decide. Ask the user, record the answer in "
                              f"{STAGE}/answers.json as {{\"D1\": \"their words\"}} and add \"decision\": \"D1\" here")
        except Refused as e:
            failure = R.gate(f"step_{i}_{op}", False, str(e))
            log.append({"step": i, "op": op, "error": str(e)})
            break
        log.append({"step": i, "op": op, "rows_in": rows_in, "rows_out": len(rows), "quarantined": len(q),
                    "dropped": len(d), "detail": detail})
        quarantine += [{"row": rid, "step": i, "op": op, "reason": why, "raw": raw[rid]} for rid, why in q]
        changes += [{"step": i, "op": op, "row": rid, "action": "dropped", "reason": why} for rid, why in d]
        changes += [{"step": i, "op": op, "row": rid, "column": c, "before": b, "after": a} for rid, c, b, a in ch]
        if op == "drop_columns":
            changes.append({"step": i, "op": op, "columns": step["columns"], "reason": step["reason"]})
    return {"cols": cols, "rows": rows, "raw": raw, "log": log, "quarantine": quarantine, "changes": changes,
            "touched": touched, "failure": failure}


def render(res: dict, kind: str) -> dict:
    """The three output files as text, so two runs can be compared byte for byte."""
    lines = lambda items: "".join(json.dumps(x, ensure_ascii=False, default=str) + "\n" for x in items)  # noqa: E731
    return {f"clean{kind}": T.dumps(res["cols"], [r for _, r in res["rows"]], kind),
            "changes.jsonl": lines(res["changes"]), "quarantine.jsonl": lines(res["quarantine"])}


def gates_for(res: dict, rules: dict, ctx: dict, replay: dict) -> list[dict]:
    if res["failure"]:
        return [R.gate(f"step_{s['step']}_{s['op']}", True, s["detail"]) for s in res["log"][1:-1]] + [res["failure"]]
    gates = []
    for s in res["log"]:
        ok = s["rows_in"] == s["rows_out"] + s["quarantined"] + s["dropped"]
        gates.append(R.gate(f"step_{s['step']}_{s['op']}", ok,
                            f"{s['rows_in']} in = {s['rows_out']} out + {s['quarantined']} quarantined + "
                            f"{s['dropped']} dropped; {s['detail']}" if ok else
                            f"rows not accounted for: {s['rows_in']} in, {s['rows_out']} out, {s['quarantined']} "
                            f"quarantined, {s['dropped']} dropped"))
    cols, target = res["cols"], ctx["target"]
    gates.append(R.gate("target_kept", target in cols, f"{target} is in the output" if target in cols
                        else f"{target} is missing from the output"))
    roles = {(f, c): e.get("role") for f, d in ctx["decisions"].items() for c, e in d.get("columns", {}).items()}
    kept = [c for c in cols if roles.get((ctx["origin"].get(c), c)) == "drop"]
    gates.append(R.gate("audit_drops_applied", not kept, f"audit role drop, still in the output: {', '.join(kept)}"
                        if kept else "every column the audit marked drop is gone"))
    keep = {(k.get("column"), str(k.get("value"))) for k in rules.get("keep_values", [])
            if isinstance(k, dict) and str(k.get("reason") or "").strip()}

    def same(cell, v):  # -999 cast to float is -999.0: still the sentinel
        t = T.text(cell).strip()
        return t == v or (T.to_number(t) is not None and T.to_number(t) == T.to_number(v))
    left = []
    for c in cols:  # joined columns are checked against their own file's audit
        for d in ctx["profiles"].get(ctx["origin"].get(c), {}).get("columns", {}).get(c, {}).get("defects", []):
            if d["kind"] in ("sentinel_number", "null_word"):
                for v in d["values"]:
                    if (c, v) not in keep and any(same(r[c], v) for _, r in res["rows"]):
                        left.append(f"{c}={v}")
    gates.append(R.gate("sentinels_handled", not left,
                        f"still in the output: {', '.join(left)}. Add them to null_sentinels, or to \"keep_values\" "
                        f"with a reason if they are real values" if left else "no audit-flagged sentinel is left"))
    changed = [c for c in cols if c not in res["touched"] and ctx["origin"].get(c) == ctx["input"]
               and any(ctx["encode"](r[c]) != ctx["encode"](res["raw"][rid][c]) for rid, r in res["rows"])]
    gates.append(R.gate("untouched_columns_intact", not changed, f"changed without a step: {', '.join(changed)}"
                        if changed else "columns no step names are byte-identical to the raw file"))
    same = replay[0] == replay[1]
    gates.append(R.gate("replay_reproduces", same, "two runs from the raw file give the same SHA-256" if same
                        else "two runs gave different output: a step is not deterministic"))
    return gates


def suggest(profile: dict, decisions: dict, target: str) -> list[dict]:
    """Steps the audit points to. Suggestions only: review every one."""
    cols, roles = profile["columns"], decisions.get("columns", {})
    drop = [c for c in cols if roles.get(c, {}).get("role") == "drop"]
    steps = [{"op": "drop_columns", "columns": drop,
              "reason": "audit role drop: " + "; ".join(f"{c} ({roles[c].get('reason')})" for c in drop)}] if drop else []
    kinds = {c: {d["kind"]: d for d in p["defects"]} for c, p in cols.items() if c not in drop}
    trim = [c for c, k in kinds.items() if "whitespace" in k]
    if trim:
        steps.append({"op": "trim", "columns": trim})
    for c, k in kinds.items():
        values = sorted({v for kind in ("null_word", "sentinel_number") if kind in k for v in k[kind]["values"]})
        if values:
            steps.append({"op": "null_sentinels", "columns": [c], "values": values,
                          "reason": "audit: values that mean 'missing'; check each one"})
    for c, k in kinds.items():
        if "case_variants" in k and c != target:
            keep = {v: min(g, key=lambda s: (s != s.lower(), s)) for g in k["case_variants"]["values"] for v in g}
            steps.append({"op": "replace", "column": c, "map": {v: w for v, w in keep.items() if v != w},
                          "reason": "audit: one spelling per category; check the spelling kept"})
    for c, p in cols.items():
        if c in drop or "leading_zeros" in kinds.get(c, {}):
            continue
        if p["type"] in ("int", "float", "bool"):
            steps.append({"op": "cast", "column": c, "to": p["type"]})
        elif p["type"] == "date":
            f = p["date_formats"]
            steps.append({"op": "cast", "column": c, "to": "date",
                          "format": f[0] if len(f) == 1 else "CHOOSE ONE: " + " or ".join(f)})
    if profile.get("duplicate_rows"):
        steps.append({"op": "dedupe"})
    return steps


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ws", default=R.NAME, help="workspace folder (default: %(default)s)")
    ap.add_argument("--init", action="store_true", help="write a suggested rules.json and stop")
    ap.add_argument("--apply", action="store_true", help="write outputs and the receipt")
    args = ap.parse_args()
    ws = Path(args.ws)
    R.require(ws, "00-start", "01-audit")
    brief = json.loads((ws / "00-start" / "brief.json").read_text(encoding="utf-8"))
    audit = json.loads((ws / "01-audit" / "profile.json").read_text(encoding="utf-8"))
    decisions = json.loads((ws / "01-audit" / "decisions.json").read_text(encoding="utf-8"))
    files = [brief["data"]] if isinstance(brief["data"], str) else brief["data"]
    rules_path, answers_path = ws / STAGE / "rules.json", ws / STAGE / "answers.json"

    if args.init:
        if rules_path.exists():
            R.die(f"{rules_path.as_posix()} already exists; edit it instead", R.USAGE)
        main_file = audit["main"] or files[0]
        steps = suggest(audit["files"][main_file], decisions.get(main_file, {}), brief["target"])
        R.write_json(rules_path, {"input": main_file, "steps": steps, "keep_values": []})
        print(f"wrote {rules_path.as_posix()} with {len(steps)} suggested step(s). They are suggestions from the "
              f"audit: review each one, then run clean.py for a dry run")
        return R.OK

    if not rules_path.exists():
        R.die(f"no {rules_path.as_posix()} yet: run clean.py --init, then review it", R.USAGE)
    try:
        rules = json.loads(rules_path.read_text(encoding="utf-8"))
        answers = json.loads(answers_path.read_text(encoding="utf-8")) if answers_path.exists() else {}
    except ValueError as e:
        R.die(f"{STAGE}: rules.json or answers.json is not valid JSON: {e}", R.GATE_FAILED)
    if not (isinstance(rules, dict) and isinstance(rules.get("steps"), list) and isinstance(answers, dict)
            and rules.get("input", audit["main"]) in files and isinstance(rules.get("keep_values", []), list)):
        R.die("rules.json needs {\"input\": one of the brief's data files, \"steps\": [...], \"keep_values\": [...]} "
              "and answers.json must be one JSON object", R.GATE_FAILED)
    rules.setdefault("input", audit["main"])
    kind = Path(rules["input"]).suffix.lower()
    encode = (lambda v: json.dumps(v, ensure_ascii=False, sort_keys=True)) if kind == ".jsonl" else T.text
    ctx = {"root": ws.resolve().parent, "input": rules["input"], "files": files, "target": brief["target"],
           "answers": answers, "encode": encode, "decisions": decisions, "profiles": audit["files"],
           "profile": audit["files"][rules["input"]]}
    digest = lambda t: hashlib.sha256("".join(t.values()).encode("utf-8")).hexdigest()  # noqa: E731
    try:
        again = digest(render(run(rules, dict(ctx)), kind))  # replay first: one full run in memory at a time
        res = run(rules, ctx)
        texts = render(res, kind)
    except (UnicodeDecodeError, ValueError) as e:
        R.die(f"cannot read the input: {e}. If it is not UTF-8, set \"encoding\" in rules.json", R.GATE_FAILED)
    gates = gates_for(res, rules, ctx, (digest(texts), again))
    passed = all(g["pass"] for g in gates)

    print(f"{R.skill(STAGE)}: {'apply' if args.apply else 'dry run (nothing written)'}")
    for g in gates:
        print(f"  {'ok  ' if g['pass'] else 'FAIL'} {g['id']:<24} {g['detail']}")
    if not args.apply:
        print(f"next: {'run clean.py --apply' if passed else 'fix rules.json and rerun the dry run'}")
        return R.OK if passed else R.GATE_FAILED

    inputs = [ctx["root"] / f for f in files] + [rules_path] + ([answers_path] if answers_path.exists() else [])
    outputs = []
    if passed:
        for name, body in texts.items():
            path = ws / STAGE / name
            path.write_bytes(body.encode("utf-8"))
            outputs.append(path)
        after = T.profile(res["cols"], res["rows"])
        before = ctx["profile"]["columns"]
        diff = {c: {k: [before[c][k], p[k]] for k in ("type", "nulls", "distinct") if before[c][k] != p[k]}
                for c, p in after["columns"].items() if c in before}
        outputs.append(R.write_json(ws / STAGE / "profile_after.json", {**after, "diff": {c: d for c, d in diff.items() if d}}))
        for c, d in diff.items():
            if d:
                print(f"  changed {c:<18} " + ", ".join(f"{k} {b} -> {a}" for k, (b, a) in d.items()))
    rec = R.write_receipt(ws, STAGE, gates, inputs=inputs, outputs=outputs, upstream=["00-start", "01-audit"],
                          metrics={"rows_out": len(res["rows"]), "quarantined": len(res["quarantine"]),
                                   "dropped": sum(s.get("dropped", 0) for s in res["log"])})
    print(f"receipt: {(ws / STAGE / 'RECEIPT.json').as_posix()} (status: {rec['status']})")
    if rec["status"] != "pass":
        return R.GATE_FAILED
    print(f"next: {R.skill('03-scrub')}")
    return R.OK


if __name__ == "__main__":
    sys.exit(main())
