"""Open the sealed test set. Every open is logged in the ledger with its reason, and counted.

Usage: python unseal.py --reason "final verdict on the tuned model"
Options: --ws DIR   workspace folder (default: novibes)
Writes test.<format> to a new folder in the system temp directory, outside the project, so nothing that
reads the project finds it later; delete it when done. Each look at test results lets later choices fit
the test set, so the count is printed here, by novibes-start's status.py, and on the verdict.
Exit: 0 opened | 1 the vault does not match its seal, or the key is missing | 2 usage | 3 split receipt bad
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import receipt as R  # noqa: E402
import vault as V  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ws", default=R.NAME, help="workspace folder (default: %(default)s)")
    ap.add_argument("--reason", required=True, help="why the test set is opened; goes into the ledger")
    args = ap.parse_args()
    if not args.reason.strip():
        R.die("--reason must say why the test set is opened", R.USAGE)
    ws = Path(args.ws)
    R.require(ws, "04-split")  # also catches a vault edited after the split
    vault = json.loads((ws / "04-split" / "vault.json").read_text(encoding="utf-8"))
    try:
        plain = V.unseal(vault, V.workspace_key(ws))
    except (LookupError, ValueError) as e:
        R.die(f"cannot open the test set: {e}", R.GATE_FAILED)
    out = Path(tempfile.mkdtemp(prefix=f"{R.NAME}-test-")) / f"test{vault['format']}"
    # logged before the file exists, so no open goes uncounted
    R.ledger_append(ws, {"event": "unseal", "reason": args.reason.strip(), "out": out.as_posix(),
                         "sha256": hashlib.sha256(plain).hexdigest()})
    out.write_bytes(plain)
    opens = sum(1 for e in R.ledger_read(ws)[0] if e.get("event") == "unseal")
    print(f"opened the test set ({vault['rows']} rows) -> {out.as_posix()}  (outside the project; delete it when done)")
    print(f"test set opened {opens}x in this workspace" + (
        "; every look after the first lets choices fit the test set: report this count with the result"
        if opens > 1 else ""))
    return R.OK


if __name__ == "__main__":
    sys.exit(main())
