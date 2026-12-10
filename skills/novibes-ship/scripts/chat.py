"""novibes chat schema and 13-word overlap (stdlib only).

Copied byte-identical into the scripts/ folder of every skill that imports it, like receipt.py.
Source of truth: shared/chat.py in the novibes repo; `python tools/check.py --fix` re-syncs the copies.
"""
from __future__ import annotations

import json
from collections import Counter

import table as T
import twins as TW

N = 13  # words in a run: long enough that a shared run means a copied passage, not a common phrase
TEMPLATE = 3  # a run found in this many items is shared wording (an instruction), not one item
ROLE = {"system": "system", "user": "user", "human": "user", "assistant": "assistant", "gpt": "assistant",
        "model": "assistant", "bot": "assistant"}


def to_messages(row: dict, target: str, prompts=(), merge_system: bool = False) -> tuple[list | None, str | None]:
    """(messages, problem): one row as [{role, content}], or the reason it does not fit the chat schema."""
    v = row.get(target)
    if prompts:
        if not isinstance(v, str):
            return None, f"{target} is not text"
        user = "\n\n".join(T.text(row.get(f)) for f in prompts if T.text(row.get(f)).strip())
        msgs = [{"role": "user", "content": user}, {"role": "assistant", "content": v}]
    else:
        if isinstance(v, str):  # a JSON list stored as text, e.g. in a CSV cell
            try:
                v = json.loads(v)
            except ValueError:
                return None, f"{target} is plain text: name the prompt field(s) with --prompt"
        if not isinstance(v, list) or not v:
            return None, f"{target} is not a list of messages"
        msgs = []
        for m in v:
            if not isinstance(m, dict):
                return None, "a message is not an object"
            name = m.get("role", m.get("from"))
            role, content = ROLE.get(str(name).lower()), m.get("content", m.get("value"))
            if role is None:
                return None, f"role {name!r} is not system, user or assistant (tool turns are not supported yet)"
            if isinstance(content, list):
                return None, f"a {role} message holds a list of parts: join them into one text first"
            if not isinstance(content, str) or not content.strip():
                return None, f"a {role} message has no text"
            msgs.append({"role": role, "content": content})
    if merge_system and msgs[0]["role"] == "system" and len(msgs) > 1:
        system = msgs.pop(0)
        msgs[0] = {**msgs[0], "content": system["content"] + "\n\n" + msgs[0]["content"]}
    return msgs, schema_problem(msgs)


def schema_problem(msgs: list) -> str | None:
    """One optional system message, then user and assistant take turns, ending with the assistant."""
    if not msgs:
        return "no messages"
    first = 1 if msgs[0]["role"] == "system" else 0
    for i, m in enumerate(msgs[first:]):
        want = "user" if i % 2 == 0 else "assistant"
        if m["role"] != want:
            return (f"message {first + i + 1} is {m['role']}, expected {want} (one optional system message "
                    "first, then user and assistant take turns)")
    if msgs[-1]["role"] != "assistant":
        return "the last message is not from the assistant: nothing to learn from"
    for m in msgs:
        if not m["content"].strip():
            return f"a {m['role']} message has no text"
    return None


def words(text: str) -> list[str]:
    return TW.WORD.findall(TW.norm(text))


def runs(w: list[str]):
    return (hash(" ".join(w[i:i + N])) for i in range(len(w) - N + 1))


def index(items) -> tuple[dict, list]:
    """({hash of a 13-word run: key}, keys of the items that cannot be checked) for items [(key, text)]. Runs found
    in TEMPLATE or more items are shared wording and left out; an item with no run of its own (under 13 words, or
    only shared wording) cannot be checked."""
    grams, seen = [], Counter()
    for key, text in items:
        g = set(runs(words(text)))
        seen.update(g)
        grams.append((key, g))
    out, unchecked = {}, []
    for key, g in grams:
        own = [h for h in g if seen[h] < TEMPLATE]
        if not own:
            unchecked.append(key)
        for h in own:
            out.setdefault(h, key)
    return out, unchecked


def overlap(msgs: list, idx: dict) -> tuple[str, object] | None:
    """(the shared 13 words, the item's key) for the first run of a conversation found in the index."""
    w = words(" ".join(m["content"] for m in msgs))
    for i, h in enumerate(runs(w)):
        if h in idx:
            return " ".join(w[i:i + N]), idx[h]
    return None
