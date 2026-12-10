"""Scrub stage: drop duplicate rows, and replace personal data and secrets with stable pseudonyms.

Usage: python scrub.py               dry run: report what would change; writes no output (the first run makes the key)
       python scrub.py --apply       write the scrubbed copy, findings, removals, a review sample and the receipt
Options: --ws DIR       workspace folder (default: novibes)
         --drop-exact   drop rows equal to an earlier row in every column but IDs; ask the user first
         --drop-near    drop rows whose text is 90%+ the same as an earlier row's; ask the user first
Exit: 0 ok | 1 a gate failed | 3 start, audit or clean receipt missing, failed or stale
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import hmac
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import receipt as R  # noqa: E402
import table as T  # noqa: E402
import twins as W  # noqa: E402
import vault as V  # noqa: E402

STAGE = "03-scrub"
NEAR = 0.9
SAMPLE = 50


# ---- checksums: a match that fails its checksum is reported as a near miss and left alone ----

def digits(s: str) -> str:
    return "".join(str(int(c)) for c in s if c.isdecimal())  # Urdu and Arabic-Indic digits too


def luhn(d: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(d)):
        x = int(ch) * (2 if i % 2 else 1)
        total += x - 9 if x > 9 else x
    return total % 10 == 0


_VD = ((0, 1, 2, 3, 4, 5, 6, 7, 8, 9), (1, 2, 3, 4, 0, 6, 7, 8, 9, 5), (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
       (3, 4, 0, 1, 2, 8, 9, 5, 6, 7), (4, 0, 1, 2, 3, 9, 5, 6, 7, 8), (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
       (6, 5, 9, 8, 7, 1, 0, 4, 3, 2), (7, 6, 5, 9, 8, 2, 1, 0, 4, 3), (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
       (9, 8, 7, 6, 5, 4, 3, 2, 1, 0))
_VP = ((0, 1, 2, 3, 4, 5, 6, 7, 8, 9), (1, 5, 7, 6, 2, 8, 3, 0, 9, 4), (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
       (8, 9, 1, 6, 0, 4, 3, 5, 2, 7), (9, 4, 5, 3, 1, 2, 6, 8, 7, 0), (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
       (2, 7, 9, 3, 8, 0, 6, 4, 1, 5), (7, 0, 4, 6, 9, 1, 3, 2, 5, 8))


def verhoeff(d: str) -> bool:
    c = 0
    for i, ch in enumerate(reversed(d)):
        c = _VD[c][_VP[i % 8][int(ch)]]
    return c == 0


def mod97(iban: str) -> bool:
    s = iban[4:] + iban[:4]
    return 15 <= len(iban) <= 34 and int("".join(str(int(ch, 36)) for ch in s)) % 97 == 1


# not the AADHAAR in a pseudonym ([AADHAAR_...]), and uid also inside a name like user_uid
AADHAAR_WORDS = re.compile(r"(?<!\[)aadha?ar|(?<![a-z])uid", re.I)
# Every recognizer's match contains one of these. Most cells (numbers, dates, words) have none and skip the scan.
QUICK = re.compile(r"@|\+\d|(?:\d[ -]?){9}|[A-Z]{2}\d\d|-----BEGIN|AKIA|ASIA|gh[pousr]_|github_pat_|sk-|k_live_"
                   r"|xox[abprs]-|AIza|hf_|eyJ")

# (kind, pattern, check(matched text, context) -> valid). Earlier kinds claim their text first: a card
# before the Aadhaar pattern can take 12 of its digits.
RECOGNIZERS = [
    ("secret", re.compile(r"-----BEGIN[A-Z ]*PRIVATE KEY-----(?:.*?-----END[A-Z ]*PRIVATE KEY-----|.*)", re.S), None),
    ("secret", re.compile(
        r"(?<![\w-])(?:(?:AKIA|ASIA)[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{36,}|github_pat_\w{40,}"
        r"|sk-(?:ant-|proj-)?[\w-]{20,}|[sr]k_live_[0-9A-Za-z]{20,}|xox[abprs]-[\w-]{10,}|AIza[\w-]{35}"
        r"|hf_[A-Za-z]{30,}|eyJ[\w-]{8,}\.eyJ[\w-]{8,}\.[\w-]{8,})"), None),
    ("email", re.compile(r"[\w.%+-]+@[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}"), None),
    ("iban", re.compile(r"(?<![A-Z0-9])[A-Z]{2}\d{2}(?:[A-Z0-9]{11,30}|(?: [A-Z0-9]{4}){2,7}(?: [A-Z0-9]{1,3})?)"
                        r"(?![A-Z0-9])"), lambda m, ctx: mod97(m.replace(" ", ""))),
    ("cnic", re.compile(r"(?<!\d)[1-7]\d{4}-\d{7}-\d(?!\d)"), None),
    # grouped 4-4-4-4 or Amex 4-6-5 with one separator style, or 13 to 19 bare digits
    ("card", re.compile(r"(?<!\d)(?:[2-6]\d{3}([ -]?)\d{4}\1\d{4}\1\d{4}|3[47]\d{2}([ -]?)\d{6}\2\d{5}"
                        r"|[2-6]\d{12,18})(?!\d)"), lambda m, ctx: luhn(digits(m))),
    # 12 bare digits pass Verhoeff by chance 1 time in 10, so they also need the word Aadhaar or UID nearby.
    # (?![ -]?\d): never the first 12 digits of a longer grouped number
    ("aadhaar", re.compile(r"(?<!\d)[2-9]\d{3}([ -]?)\d{4}\1\d{4}(?![ -]?\d)"),
     lambda m, ctx: verhoeff(digits(m)) and (not m.isdecimal() or bool(AADHAAR_WORDS.search(ctx)))),
    ("pan", re.compile(r"(?<![A-Za-z0-9])[A-Z]{3}[ABCFGHJLPT][A-Z]\d{4}[A-Z](?![A-Za-z0-9])"), None),
    ("phone", re.compile(r"(?<![\w+])\+\d(?:[ -]?\d){7,14}(?!\d)|(?<!\d)03\d{2}[ -]?\d{7}(?!\d)"), None),
]


@functools.lru_cache(maxsize=65536)  # values repeat (plans, dates, codes), and the rescan meets every unchanged cell again
def scan(text: str, context: str) -> tuple[tuple[int, int, str, bool], ...]:
    """(start, end, kind, valid) for every match. A valid match is masked before the next search, as its
    pseudonym will be in the output, so the rescan sees what this scan saw. A failed match moves the
    search on by one character only: "2026 4111 1111 1111 1111" fails, then the card after the year passes."""
    if not text.isascii():  # Urdu and Arabic-Indic digits as ASCII; one char each, so spans still fit text
        text = "".join(str(int(c)) if c.isdecimal() else c for c in text)
    if not QUICK.search(text):
        return ()
    found = []
    for kind, rx, check in RECOGNIZERS:
        pos = 0
        while m := rx.search(text, pos):
            s, e = m.span()
            ok = check is None or check(m.group(), context)
            cut = m.group()
            while not ok and kind == "iban" and " " in cut:  # the next word read as a last group: "6702 PKR"
                cut = cut.rsplit(" ", 1)[0]
                ok, e = check(cut, context), s + len(cut)
            e = e if ok else m.end()
            found.append((s, e, kind, ok))
            if ok:
                text = text[:s] + "\0" * (e - s) + text[e:]
            pos = e if ok else s + 1
    # a failed match that a valid one covers is not a near miss (the year in front of a card)
    return tuple(f for f in found if f[3] or not any(v[3] and f[0] < v[1] and v[0] < f[1] for v in found))


def pseudonym(key: bytes, kind: str, value: str) -> str:
    """The same value always gets the same name, so an email used as entity key still groups rows."""
    canon = (value.lower() if kind == "email" else digits(value) if kind in ("phone", "cnic", "aadhaar", "card")
             else value.replace(" ", ""))
    mac = hmac.new(key, f"{kind}:{canon}".encode("utf-8"), hashlib.sha256).digest()
    # letters only: hex can be all digits, and [AADHAAR_<12 digits>] would rescan as an Aadhaar number
    return f"[{kind.upper()}_{''.join(chr(97 + b % 26) for b in mac[:12])}]"


def redact(text: str, context: str, key: bytes, log: list) -> str:
    out, pos = [], 0
    for s, e, kind, ok in sorted(scan(text, context)):
        log.append((kind, ok))
        if ok and s >= pos:
            out += [text[pos:s], pseudonym(key, kind, text[s:e])]
            pos = e
    return "".join(out) + text[pos:]


def scrub_cell(v, col: str, key: bytes, log: list):
    """The cell with every valid hit replaced. Numbers are scanned as text (a phone stored as a number)."""
    if isinstance(v, str):
        return redact(v, f"{col} {v}", key, log)
    if isinstance(v, list):
        return [scrub_cell(x, col, key, log) for x in v]
    if isinstance(v, dict):
        return {k: scrub_cell(x, col, key, log) for k, x in v.items()}
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        new = redact(str(v), f"{col} {v}", key, log)
        return v if new == str(v) else new
    return v


def residual(rows: list[dict], cols: list) -> Counter:
    """Valid hits still in the output, by kind: the gate wants none."""
    left = Counter()
    for r in rows:
        for c in cols:
            log = []
            scrub_cell(r.get(c), c, b"rescan", log)
            left.update(kind for kind, ok in log if ok)
    return left


def gates_for(n_in: int, out: list, removed: list, cols: list) -> list[dict]:
    left = residual(out, cols)
    return [
        R.gate("rows_accounted", n_in == len(out) + len(removed),
               f"{n_in} in = {len(out)} out + {len(removed)} removed as duplicates"),
        R.gate("residual_scan", not left, "a rescan of the output finds no valid hit" if not left else
               f"still in the output after scrubbing: {dict(left)}"),
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ws", default=R.NAME, help="workspace folder (default: %(default)s)")
    ap.add_argument("--apply", action="store_true", help="write outputs and the receipt")
    ap.add_argument("--drop-exact", action="store_true", help="drop exact duplicate rows (IDs ignored)")
    ap.add_argument("--drop-near", action="store_true", help="drop near-duplicate rows")
    args = ap.parse_args()
    ws = Path(args.ws)
    clean = R.require(ws, "00-start", "01-audit", "02-clean")[2]
    decisions = json.loads((ws / "01-audit" / "decisions.json").read_text(encoding="utf-8"))
    root = ws.resolve().parent
    src = next(root / o["path"] for o in clean["outputs"] if Path(o["path"]).name.startswith("clean."))
    kind = src.suffix.lower()
    cols, records, _ = T.read(src)
    roles = {}
    for d in decisions.values():
        for c, e in d["columns"].items():
            roles.setdefault(c, e.get("role"))
    try:
        key = V.subkey(V.workspace_key(ws, create=True), "pseudonym")
    except LookupError as e:
        R.die(f"{e} Delete {(ws / 'key_id').as_posix()} to make a new key, then rerun every stage from here.",
              R.GATE_FAILED)

    # 1. Duplicates. Exact: every column but IDs is the same (a re-imported row gets a new ID); near: text
    # 90%+ the same. Both are only reported unless the user agrees: in event logs, repeats are real rows.
    same = [c for c in cols if roles.get(c) != "id"]
    first, exact = {}, {}
    for n, r in records:
        k = json.dumps([T.text(r[c]) for c in same], ensure_ascii=False)
        if k in first:
            exact[n] = first[k]
        else:
            first[k] = n
    distinct = [(n, r) for n, r in records if n not in exact]
    near = W.twins([W.shingles(r, same) for _, r in distinct], NEAR)
    pairs = [(distinct[j][0], distinct[i][0], jac) for j, (i, jac) in sorted(near.items())]
    removed = [{"row": n, "reason": f"exact duplicate of row {m} (ID columns ignored)"}
               for n, m in exact.items() if args.drop_exact]
    removed += [{"row": n, "reason": f"near duplicate of row {m} (Jaccard {jac:.2f})"}
                for n, m, jac in pairs if args.drop_near]
    removed.sort(key=lambda x: x["row"])
    gone = {x["row"] for x in removed}
    kept = [(n, r) for n, r in records if n not in gone]

    # 2. Personal data and secrets: valid hits become pseudonyms; checksum failures stay and are reported.
    # The time column is copied as is: a compact timestamp can pass Luhn, and split must still read it.
    scanned = [c for c in cols if roles.get(c) != "time"]
    out, findings = [], []
    for n, r in kept:
        new = dict(r)
        for c in scanned:
            log = []
            new[c] = scrub_cell(r[c], c, key, log)
            findings += [{"row": n, "column": c, "kind": k, "action": "pseudonymized" if ok else
                          "left as is: failed its checksum or context check"} for k, ok in log]
        out.append(new)
    gates = gates_for(len(records), out, removed, scanned)
    passed = all(g["pass"] for g in gates)
    report(findings, exact, pairs, args, len(kept), gates)
    if not args.apply:
        print(f"next: {'run scrub.py --apply' if passed else 'fix the problem above and rerun the dry run'}")
        return R.OK if passed else R.GATE_FAILED

    outputs = []
    if passed:
        lines = lambda items: "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items)  # noqa: E731
        sample = sorted(random.Random(0).sample(range(len(out)), min(SAMPLE, len(out))))
        texts = {f"scrubbed{kind}": T.dumps(cols, out, kind), "findings.jsonl": lines(findings),
                 "removed.jsonl": lines(removed),
                 "sample.jsonl": lines({"row": kept[i][0], **out[i]} for i in sample)}
        for name, body in texts.items():
            path = ws / STAGE / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body.encode("utf-8"))
            outputs.append(path)
    hits = Counter(f["kind"] for f in findings if f["action"] == "pseudonymized")
    rec = R.write_receipt(ws, STAGE, gates, inputs=[src], outputs=outputs, upstream=["02-clean"],
                          metrics={"rows_in": len(records), "rows_out": len(out), "removed": len(removed),
                                   "exact_duplicates": len(exact), "exact_dropped": args.drop_exact,
                                   "near_duplicates": len(pairs), "near_dropped": args.drop_near,
                                   "pseudonymized": dict(hits)})
    print(f"receipt: {(ws / STAGE / 'RECEIPT.json').as_posix()} (status: {rec['status']})")
    if rec["status"] != "pass":
        return R.GATE_FAILED
    print(f"next: show the user {(ws / STAGE / 'sample.jsonl').as_posix()} (names and street addresses are not "
          f"detected), then {R.skill('04-split')}")
    return R.OK


def report(findings, exact, pairs, args, rows, gates) -> None:
    print(f"{R.skill(STAGE)}: {'apply' if args.apply else 'dry run (nothing written)'}")
    print(f"  duplicates: {len(exact)} exact ({'dropped' if args.drop_exact else 'kept'}), "
          f"{len(pairs)} near ({'dropped' if args.drop_near else 'kept'})")
    for n, m in list(exact.items())[:5]:
        print(f"    row {n} = row {m} (ID columns ignored)")
    for n, m, jac in pairs[:5]:
        print(f"    row {n} ~ row {m} (Jaccard {jac:.2f})")
    if (exact and not args.drop_exact) or (pairs and not args.drop_near):
        print("    duplicates stay unless the user agrees to drop them: rerun with --drop-exact or --drop-near")
    done = Counter((f["column"], f["kind"]) for f in findings if f["action"] == "pseudonymized")
    missed = Counter(f["kind"] for f in findings if f["action"] != "pseudonymized")
    for (c, k), count in sorted(done.items()):
        note = "  (most cells: an identifier column; drop it in clean unless it is the entity key)" \
            if count >= 0.5 * rows else ""
        print(f"  pseudonymized {k:<8} {count:>6} in {c}{note}")
    for k, count in sorted(missed.items()):
        print(f"  near miss     {k:<8} {count:>6} looked like one but failed its checksum or context check; left as is")
    for g in gates:
        print(f"  {'ok  ' if g['pass'] else 'FAIL'} {g['id']:<16} {g['detail']}")


if __name__ == "__main__":
    sys.exit(main())
