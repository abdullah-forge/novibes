"""novibes core: workspace, receipts and the hash-chained ledger (stdlib only).

Every skill ships a byte-identical copy in its scripts/ folder, so a skill installed
on its own still works. Source of truth: shared/receipt.py in the novibes repo;
`python tools/check.py --fix` re-syncs the copies.

Exit codes for every novibes script:
  0 ok | 1 a gate failed | 2 usage error | 3 upstream receipt missing, failed, stale or tampered
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import platform
import sys
from pathlib import Path

NAME = "novibes"
VERSION = "0.9.0"
SCHEMA = NAME + ".receipt/1"
OK, GATE_FAILED, USAGE, NO_UPSTREAM = 0, 1, 2, 3
GENESIS = "0" * 64

# Stage folder -> skill suffix, in pipeline order.
STAGES = {
    "00-start": "start", "01-audit": "audit", "02-clean": "clean", "03-scrub": "scrub",
    "04-split": "split", "05T-tabular": "tabular", "06T-calibrate": "calibrate",
    "05L-sft-data": "sft-data", "06L-ft-plan": "ft-plan", "07L-ft-run": "ft-run",
    "08-iterate": "iterate", "09-verdict": "verdict", "10-ship": "ship",
}
_COMMON = ["00-start", "01-audit", "02-clean", "03-scrub", "04-split"]
TRACKS = {
    "tabular": _COMMON + ["05T-tabular", "06T-calibrate", "08-iterate", "09-verdict", "10-ship"],
    "llm": _COMMON + ["05L-sft-data", "06L-ft-plan", "07L-ft-run", "08-iterate", "09-verdict", "10-ship"],
}
OPTIONAL = {"08-iterate"}

# Data can hold any script (Urdu, Chinese, ...): never crash a cp1252 console printing it.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except AttributeError:
        pass


def skill(stage: str) -> str:
    return f"{NAME}-{STAGES[stage]}"


def now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def die(msg: str, code: int):
    print(f"[{NAME}] {msg}", file=sys.stderr)
    sys.exit(code)


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def gate(gid: str, passed: bool, detail: str = "") -> dict:
    return {"id": gid, "pass": bool(passed), "detail": detail}


def roles(ws) -> dict:
    """Column -> role (feature, target, id, group, time, drop) from 01-audit/decisions.json."""
    out = {}
    for d in json.loads((Path(ws) / "01-audit" / "decisions.json").read_text(encoding="utf-8")).values():
        for c, e in d["columns"].items():
            out.setdefault(c, e.get("role"))
    return out


def waivers(pairs, allowed) -> dict:
    """--waive GATE=REASON options as {gate: reason}. Exits 2 on a gate that cannot be waived or an empty reason."""
    out = {}
    for w in pairs:
        gid, _, reason = w.partition("=")
        if gid not in allowed or not reason.strip():
            die(f"--waive {w!r}: use GATE=REASON with a reason, GATE one of {', '.join(allowed)}", USAGE)
        out[gid] = reason.strip()
    return out


def waive(gates: list[dict], waived: dict) -> list[str]:
    """Mark failing waived gates as passed, the reason in the detail. Returns notes on waivers nothing needed."""
    for g in gates:
        if g["id"] in waived and not g["pass"]:
            g.update({"pass": True, "waived": waived[g["id"]], "detail": f"WAIVED ({waived[g['id']]}): {g['detail']}"})
    return [f"--waive {gid} not needed: that gate passes or does not apply here" for gid in waived
            if not any(g["id"] == gid and g.get("waived") for g in gates)]


def _root(ws) -> Path:
    """Project root = the folder holding the workspace. Receipt paths are relative to it."""
    return Path(ws).resolve().parent


def _rel(path, root: Path) -> str:
    p = Path(path).resolve()
    try:
        return p.relative_to(root).as_posix()
    except ValueError:
        return p.as_posix()


# ---- ledger: append-only; every line carries the SHA-256 of the line before it ----
# shortcut: catches edited receipts and edited earlier lines, not a deliberate rewrite of the last line
# or the whole chain (no local scheme can). Reviewer 2 recomputes numbers itself; the test vault (M2)
# adds an HMAC key kept outside the workspace.

def _ledger(ws) -> Path:
    return Path(ws) / "ledger.jsonl"


def ledger_read(ws) -> tuple[list[dict], str | None]:
    """All events, plus the first integrity problem (None while the chain is intact)."""
    path, events, prev = _ledger(ws), [], GENESIS
    if not path.exists():
        return events, None
    for i, raw in enumerate(path.read_bytes().splitlines(), 1):
        try:
            ev = json.loads(raw)
        except ValueError:
            return events, f"ledger line {i} is not JSON"
        if not isinstance(ev, dict) or ev.get("prev") != prev:
            return events, f"ledger chain broken at line {i} (edited, deleted or reordered)"
        events.append(ev)
        prev = hashlib.sha256(raw).hexdigest()
    return events, None


def ledger_append(ws, event: dict) -> None:
    # shortcut: no file lock; assumes one novibes script writes at a time (true for agent runs).
    _, broken = ledger_read(ws)
    if broken:  # appending would only hide the damage; nothing in this workspace can be trusted
        die(f"{broken}. Move {Path(ws).as_posix()}/ aside and start again with {skill('00-start')}", NO_UPSTREAM)
    path = _ledger(ws)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        # git must never rewrite line endings here, or every hash breaks on a clone from another OS
        (path.parent / ".gitattributes").write_text("* -text\n", encoding="utf-8")
    lines = path.read_bytes().splitlines() if path.exists() else []
    prev = hashlib.sha256(lines[-1]).hexdigest() if lines else GENESIS
    line = json.dumps({"prev": prev, "utc": now(), **event}, sort_keys=True, ensure_ascii=False)
    with open(path, "ab") as f:
        f.write(line.encode("utf-8") + b"\n")


# ---- receipts ----

def write_receipt(ws, stage: str, gates: list[dict], inputs=(), outputs=(),
                  metrics: dict | None = None, upstream=()) -> dict:
    """Write <ws>/<stage>/RECEIPT.json and log its hash. Status is pass only if every gate passed."""
    ws, root = Path(ws), _root(ws)
    rec = {
        "schema": SCHEMA,
        "stage": stage,
        "skill": skill(stage),
        "version": VERSION,
        "utc": now(),
        "status": "pass" if gates and all(g["pass"] for g in gates) else "fail",
        "gates": gates,
        "inputs": [{"path": _rel(p, root), "sha256": sha256_file(p)} for p in inputs],
        "outputs": [{"path": _rel(p, root), "sha256": sha256_file(p)} for p in outputs],
        "upstream": [{"stage": s, "receipt_sha256": sha256_file(ws / s / "RECEIPT.json")} for s in upstream],
        "metrics": metrics or {},
        "command": [Path(sys.argv[0]).name, *sys.argv[1:]],
        "env": {"python": platform.python_version(), "os": platform.system()},
    }
    path = write_json(ws / stage / "RECEIPT.json", rec)
    ledger_append(ws, {"event": "receipt", "stage": stage, "status": rec["status"], "sha256": sha256_file(path)})
    return rec


def check(ws, stage: str, need_pass: bool = True) -> tuple[dict | None, str | None]:
    """(receipt, problem). problem is None only if the receipt exists, matches the ledger, passed
    every gate (unless need_pass is False), its upstream receipts were not rerun since, and none of its
    files changed."""
    ws, root = Path(ws), _root(ws)
    path = ws / stage / "RECEIPT.json"
    if not path.exists():
        return None, f"{stage} has no receipt yet (run {skill(stage)})"
    events, broken = ledger_read(ws)
    if broken:
        return None, broken
    logged = [e.get("sha256") for e in events if e.get("event") == "receipt" and e.get("stage") == stage]
    if not logged or logged[-1] != sha256_file(path):
        return None, f"{stage}/RECEIPT.json does not match the ledger (edited by hand?); rerun {skill(stage)}"
    rec = json.loads(path.read_text(encoding="utf-8"))
    if need_pass and rec.get("status") != "pass":
        failed = ", ".join(g["id"] for g in rec.get("gates", []) if not g.get("pass")) or "unknown"
        return rec, f"{stage} failed its gates ({failed}); fix and rerun {skill(stage)}"
    for up in rec.get("upstream", []):
        up_path = ws / up["stage"] / "RECEIPT.json"
        if not up_path.exists() or sha256_file(up_path) != up["receipt_sha256"]:
            return rec, f"{stage} is stale: {up['stage']} was rerun after it; rerun {skill(stage)}"
        _, problem = check(ws, up["stage"])  # the whole chain, so one require() covers every stage before
        if problem:
            return rec, problem
    # shortcut: re-hashes every file on every check; cache by (size, mtime) if multi-GB data gets slow.
    for f in rec.get("inputs", []) + rec.get("outputs", []):
        p = Path(f["path"]) if Path(f["path"]).is_absolute() else root / f["path"]
        if not p.exists():
            return rec, f"{f['path']} is gone since {stage} wrote its receipt; rerun {skill(stage)}"
        if sha256_file(p) != f["sha256"]:
            return rec, f"{f['path']} changed after {stage} wrote its receipt; rerun {skill(stage)}"
    return rec, None


def require(ws, *stages: str) -> list[dict]:
    """Every downstream script calls this first. Exits 3 on a missing, failed, stale or tampered receipt."""
    recs = []
    for s in stages:
        rec, problem = check(ws, s)
        if problem:
            die(f"blocked: {problem}", NO_UPSTREAM)
        recs.append(rec)
    return recs
