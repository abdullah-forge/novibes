"""novibes workspace key and sealed test vault (stdlib only).

Copied byte-identical into the scripts/ folder of every skill that imports it, like receipt.py.
Source of truth: shared/vault.py in the novibes repo; `python tools/check.py --fix` re-syncs the copies.

The key lives outside the project, in ~/.novibes/keys/<id> (or the folder in $NOVIBES_KEYS), so it is
never committed or shared with the data. The workspace keeps only the key's id, in novibes/key_id.
The vault is encrypted (SHAKE-256 key stream) and sealed (HMAC-SHA256): reading or editing the test set
takes the key, and novibes reads it only through unseal.py, which logs every open in the ledger.
shortcut: this guards the test split against accidental reads (a script globbing 04-split, an agent opening
its files) and quiet edits. Anyone who reads the key file on purpose can decrypt, and the same rows sit in
plain text in 02-clean and 03-scrub: training stages must read only 04-split's train and valid, checked
through their receipts. Reviewer 2's checks are the second line.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import os
import secrets
from pathlib import Path

import receipt as R


def key_dir() -> Path:
    return Path(os.environ.get(f"{R.NAME.upper()}_KEYS") or Path.home() / f".{R.NAME}" / "keys")


def workspace_key(ws, create: bool = False) -> bytes:
    """The workspace's secret key. LookupError when there is none (and create is False), or when the
    workspace names a key this machine does not have."""
    id_path = Path(ws) / "key_id"
    if not id_path.exists():
        if not create:
            raise LookupError(f"no key was made for {Path(ws).as_posix()}/ yet")
        kid = secrets.token_hex(16)
        path = key_dir() / kid
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(secrets.token_hex(32) + "\n", encoding="utf-8")
        os.chmod(path, 0o600)
        id_path.parent.mkdir(parents=True, exist_ok=True)
        id_path.write_text(kid + "\n", encoding="utf-8")
    kid = id_path.read_text(encoding="utf-8").strip()
    path = key_dir() / kid
    if not path.is_file():
        raise LookupError(f"the key for this workspace ({kid}) is not in {key_dir().as_posix()}: "
                          f"was the project moved to another machine, or the key deleted?")
    return bytes.fromhex(path.read_text(encoding="utf-8").strip())


def subkey(key: bytes, purpose: str) -> bytes:
    """One key per purpose (pseudonyms, encryption, the seal), all derived from the workspace key."""
    return hmac.new(key, purpose.encode("utf-8"), hashlib.sha256).digest()


def _xor(data: bytes, key: bytes, nonce: bytes) -> bytes:
    stream = hashlib.shake_256(subkey(key, "encrypt") + nonce).digest(len(data))
    return (int.from_bytes(data, "big") ^ int.from_bytes(stream, "big")).to_bytes(len(data), "big")


def _mac(key: bytes, nonce: bytes, data: bytes) -> str:
    return hmac.new(subkey(key, "seal"), nonce + data, hashlib.sha256).hexdigest()


def seal(plain: bytes, key: bytes) -> dict:
    """Encrypt and seal. Deterministic: the same data and key give the same vault, so reruns reproduce."""
    nonce = hmac.new(subkey(key, "nonce"), plain, hashlib.sha256).digest()[:16]
    data = _xor(plain, key, nonce)
    return {"nonce": nonce.hex(), "seal": _mac(key, nonce, data), "data": base64.b64encode(data).decode("ascii")}


def unseal(vault: dict, key: bytes) -> bytes:
    """The plain bytes. ValueError when the vault was edited or sealed with another key."""
    nonce, data = bytes.fromhex(vault["nonce"]), base64.b64decode(vault["data"])
    if not hmac.compare_digest(_mac(key, nonce, data), vault["seal"]):
        raise ValueError("the vault does not match its seal: it was edited, or sealed with another key")
    return _xor(data, key, nonce)
