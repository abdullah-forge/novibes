"""GGUF reader (stdlib only): the header, metadata and tensor types of a llama.cpp model file. Reads no weights.

Library: gguf.read(path) -> {"version", "tensors", "metadata": {key: value}, "tensor_types": {type id: count}}
Usage:   python gguf.py FILE     prints the metadata (long arrays, like the vocabulary, as their length)
"""
from __future__ import annotations

import json
import struct
import sys

FTYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1", 10: "Q2_K", 11: "Q3_K_S",
          12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 32: "BF16"}
SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
KEEP = 64  # arrays longer than this are kept as {"array": length}: the vocabulary has 100k+ entries
LIMIT = 1 << 26  # no header string or array is this long; a bigger count means a corrupt or hostile file


def read(path) -> dict:
    """ValueError when the file is not a GGUF file or its header is cut or corrupt."""
    with open(path, "rb") as f:
        def take(fmt: str):
            raw = f.read(struct.calcsize(fmt))
            if len(raw) != struct.calcsize(fmt):
                raise ValueError("the file ends inside its header")
            return struct.unpack(fmt, raw)[0]

        def count() -> int:
            n = take("<Q")
            if n > LIMIT:
                raise ValueError(f"a header field claims {n} entries: corrupt or not GGUF")
            return n

        def string() -> str:
            n = count()
            raw = f.read(n)
            if len(raw) != n:
                raise ValueError("the file ends inside its header")
            return raw.decode("utf-8", errors="replace")

        def value(kind: int):
            if kind == 8:
                return string()
            if kind == 9:
                sub, n = take("<I"), count()
                vals = [value(sub) for _ in range(n)]
                return vals if n <= KEEP else {"array": n}
            if kind not in SCALAR:
                raise ValueError(f"unknown metadata type {kind}")
            return take(SCALAR[kind])

        if f.read(4) != b"GGUF":
            raise ValueError("not a GGUF file (no GGUF magic)")
        version = take("<I")
        if version < 2:
            raise ValueError(f"GGUF version {version} is too old")
        tensors, keys = count(), count()
        meta = {}
        for _ in range(keys):
            key = string()
            meta[key] = value(take("<I"))
        types = {}
        for _ in range(tensors):
            string()
            dims = take("<I")
            if dims > 8:  # ggml tensors have at most 4
                raise ValueError(f"a tensor claims {dims} dimensions: corrupt or not GGUF")
            f.read(8 * dims)
            kind = take("<I")
            take("<Q")  # the offset
            types[kind] = types.get(kind, 0) + 1
    return {"version": version, "tensors": tensors, "metadata": meta, "tensor_types": types}


if __name__ == "__main__":
    try:
        print(json.dumps(read(sys.argv[1]), indent=1, ensure_ascii=False))
    except (OSError, ValueError, IndexError) as e:
        sys.exit(f"gguf: {e}")
