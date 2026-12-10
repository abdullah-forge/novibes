"""novibes near-duplicate search and text normalisation (stdlib only).

Copied byte-identical into the scripts/ folder of every skill that imports it, like receipt.py.
Source of truth: shared/twins.py in the novibes repo; `python tools/check.py --fix` re-syncs the copies.

Similarity is the exact Jaccard index of word 3-grams. Prefix filtering finds the candidates: two sets
that similar must share one of their rarest few 3-grams, so no all-pairs comparison is needed.
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict

LONG = 5  # words: a cell with fewer is a value (a code, a category), not text
WORD = re.compile(r"\w+")
# Urdu typed with Arabic letters: Yeh, Alef Maksura, Kaf and Heh to their Urdu forms; Arabic-Indic and
# Extended (Urdu) digits to ASCII; tatweel, zero-width joiners and short-vowel marks removed.
_TABLE = {0x064A: 0x06CC, 0x0649: 0x06CC, 0x0643: 0x06A9, 0x0647: 0x06C1,
          **{0x0660 + i: 0x30 + i for i in range(10)}, **{0x06F0 + i: 0x30 + i for i in range(10)},
          **dict.fromkeys([0x0640, 0x200C, 0x200D, 0x0670, *range(0x064B, 0x0660)])}


def norm(text: str) -> str:
    """Text as compared: NFKC, case-folded, Urdu/Arabic letter variants unified, spaces collapsed."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().translate(_TABLE).split())


def strings(v):
    """Every string inside a cell, including inside JSON lists and objects. Chat system messages are left
    out: one long prompt shared by every row would make all rows look 90% the same."""
    if isinstance(v, str):
        yield v
    elif isinstance(v, dict) and v.get("role") != "system":
        for x in v.values():
            yield from strings(x)
    elif isinstance(v, list):
        for x in v:
            yield from strings(x)


def shingles(row: dict, cols) -> frozenset:
    """Word 3-grams of the text in a row: cells of LONG or more space-separated words. Empty when a row has
    no text."""
    out = set()
    for c in cols:
        text = " ".join(strings(row.get(c)))
        if len(text.split()) < LONG:  # a value (a code, a date, a category): skip it before the costly part
            continue
        words = WORD.findall(norm(text))
        if len(words) >= LONG:
            out.update(hash(" ".join(words[i:i + 3])) for i in range(len(words) - 2))
    return frozenset(out)


def twins(sets: list, t: float, probes: list | None = None) -> dict:
    """{j: (i, jaccard)} with jaccard >= t.

    Without probes: j copies an earlier set i that is itself not a copy, so chains collapse onto the
    first original. With probes: probes[j] matched against sets[i]. Empty sets never match.
    """
    df = Counter(x for s in sets for x in s)

    def prefix(s):  # rarest first, so a common phrase never makes a huge candidate list
        return sorted(s, key=lambda x: (df[x], x))[:len(s) - math.ceil(t * len(s)) + 1]

    index, found = defaultdict(list), {}

    def match(s):
        seen = set()
        for x in prefix(s):
            for i in index.get(x, ()):
                if i not in seen:
                    seen.add(i)
                    jac = len(s & sets[i]) / len(s | sets[i])
                    if jac >= t:
                        return i, jac
        return None

    if probes is None:
        for j, s in enumerate(sets):
            m = match(s) if s else None
            if m:
                found[j] = m
            else:
                for x in prefix(s):
                    index[x].append(j)
        return found
    for i, s in enumerate(sets):
        for x in prefix(s):
            index[x].append(i)
    for j, s in enumerate(probes):
        m = match(s) if s else None
        if m:
            found[j] = m
    return found
