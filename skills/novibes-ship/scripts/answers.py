"""novibes answers: a fine-tune's answers to held-out conversations, scored (stdlib only).

Copied byte-identical into the scripts/ folder of every skill that imports it, like receipt.py.
Source of truth: shared/answers.py in the novibes repo; `python tools/check.py --fix` re-syncs the copies.
"""
from __future__ import annotations

import json
import random
import subprocess
from collections import Counter
from pathlib import Path

import chat as CH
import receipt as R
import table as T

METRICS = {"exact_match": "exact_match", "em": "exact_match", "exact": "exact_match", "token_f1": "token_f1",
           "f1": "token_f1", "token-f1": "token_f1"}
ROUNDS = 1000


def metric(brief: dict) -> str:
    m = METRICS.get(str(brief.get("metric")).lower())
    if m is None:
        R.die(f"the brief's metric {brief.get('metric')!r}: answers are scored with exact_match or token_f1 (an LLM "
              "judge comes later); fix the brief with novibes-start", R.USAGE)
    return m


def score(metric: str, answer: str, reference: str) -> float:
    """exact_match: the same words after case, width and punctuation are folded. token_f1: their word overlap."""
    a, b = CH.words(answer), CH.words(reference)
    if metric == "exact_match":
        return float(a == b)
    common = sum((Counter(a) & Counter(b)).values())
    return 0.0 if not common else 2 * common / (len(a) + len(b))


def interval(values: list, units: list, seed: int = 0) -> tuple[float, float, float]:
    """(mean, low, high): a 95% bootstrap interval of the mean, resampling whole units."""
    groups = {}
    for v, u in zip(values, units):
        groups.setdefault(u, []).append(v)
    keys, rng, means = list(groups), random.Random(seed), []
    for _ in range(ROUNDS):
        pick = [x for _ in keys for x in groups[rng.choice(keys)]]
        means.append(sum(pick) / len(pick))
    means.sort()
    return (round(sum(values) / len(values), 4), round(means[int(0.025 * ROUNDS)], 4),
            round(means[int(0.975 * ROUNDS) - 1], 4))


def items(pairs, entity, full: bool, prefix: str) -> list:
    """Prompts for (line, row, messages): the conversation up to its last answer, that answer as ref, and the
    entity as the bootstrap unit. full keeps the whole conversation, for the trainer's template check."""
    unit = lambda row, n: T.text(row[entity]) if row.get(entity) is not None else f"row{n}"  # noqa: E731
    return [{"id": f"{prefix}{n}", "messages": m[:-1], **({"full": m} if full else {}), "ref": m[-1]["content"],
             "unit": unit(row, n)} for n, row, m in pairs]


def valid_items(ws: Path, brief: dict) -> tuple[list, Path]:
    """The valid conversations of 05L-sft-data as prompts, and the split's valid file they came from."""
    root = ws.resolve().parent
    split_rec = R.check(ws, "04-split")[0]
    valid_file = next(root / o["path"] for o in split_rec["outputs"] if Path(o["path"]).stem == "valid")
    raw = dict(T.read(valid_file)[1])
    lines = (ws / "05L-sft-data" / "messages" / "valid.jsonl").read_text(encoding="utf-8").splitlines()
    out = items([(r["row"], raw[r["row"]], r["messages"]) for r in map(json.loads, lines)], brief.get("entity_key"),
                True, "v")
    if not out:
        R.die("there are no valid conversations to answer; rerun novibes-split with --valid above 0", R.USAGE)
    return out, valid_file


class Answers:
    """Runs the trainer's --generate mode on prompts written to tmp, a folder outside the project. Only id, messages
    and full go to the trainer: the reference answers stay in this process."""

    def __init__(self, python: str, trainer: Path, ws: Path, tmp: Path):
        self.cmd, self.ws, self.tmp, self.calls = [python, str(trainer)], ws, tmp, 0

    def __call__(self, its: list, *flags: str) -> dict:
        self.calls += 1
        src, dest = self.tmp / f"in{self.calls}.jsonl", self.tmp / f"out{self.calls}.jsonl"
        src.write_text("".join(json.dumps({k: v for k, v in it.items() if k in ("id", "messages", "full")},
                                          ensure_ascii=False) + "\n" for it in its), encoding="utf-8")
        res = subprocess.run(self.cmd + ["--generate", str(src), str(dest), "--ws", str(self.ws.resolve()), *flags],
                             cwd=self.ws.resolve().parent, capture_output=True, text=True, encoding="utf-8",
                             errors="replace")
        if res.returncode:
            R.die(f"the trainer's --generate failed (exit {res.returncode}): {(res.stderr or res.stdout).strip()[-800:]}",
                  R.USAGE)
        try:
            got = {r["id"]: r for r in map(json.loads, dest.read_text(encoding="utf-8").splitlines()) if r}
        except (OSError, ValueError, KeyError, TypeError) as e:
            R.die(f"the trainer's answers are not id, text lines ({e})", R.USAGE)
        if set(got) != {it["id"] for it in its} or not all(isinstance(r.get("text"), str) for r in got.values()):
            R.die(f"the trainer answered {len(got)} prompts, not each of the {len(its)} it was given once", R.USAGE)
        return got
