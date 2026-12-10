"""Where does this ML project stand? One line per stage, the ledger check, test-set opens, next step.

Usage: python status.py [--ws novibes]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import receipt as R  # noqa: E402
import referee  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ws", default=R.NAME, help="workspace folder (default: %(default)s)")
    ws = Path(ap.parse_args().ws)
    if not (ws / "ledger.jsonl").exists():
        print(f"No {R.NAME} workspace at {ws.as_posix()}/ yet. Next: {R.skill('00-start')}")
        return R.OK
    try:
        track = json.loads((ws / "00-start" / "brief.json").read_text(encoding="utf-8")).get("track")
    except (OSError, ValueError, AttributeError):
        track = None
    events, broken = R.ledger_read(ws)

    print(f"{R.NAME} status | track: {track or 'unknown'} | workspace: {ws.as_posix()}/")
    nxt = None
    for stage in R.TRACKS.get(track, list(R.STAGES)):
        _, problem = R.check(ws, stage)
        if not problem:
            state = "PASS"
        elif not (ws / stage / "RECEIPT.json").exists():
            state = "optional" if stage in R.OPTIONAL else "missing"
        else:
            state = "BLOCKED"
        print(f"  {stage:<14} {state:<8} {problem if state == 'BLOCKED' else ''}".rstrip())
        if nxt is None and state in ("missing", "BLOCKED"):
            nxt = R.skill(stage)
    if broken:  # rerunning start can't repair a broken chain
        nxt = f"move {ws.as_posix()}/ aside (its ledger is broken) and start again with {R.skill('00-start')}"
    opens = sum(1 for e in events if e.get("event") == "unseal")
    print(f"ledger: {len(events)} events, {'chain OK' if not broken else 'BROKEN: ' + broken}"
          f" | test set opened {opens}x")
    print(f"referee: {referee.said(referee.check(ws), ws.resolve().parent)}")
    print(f"next: {nxt or 'done: every stage has a passing receipt'}")
    return R.OK


if __name__ == "__main__":
    sys.exit(main())
