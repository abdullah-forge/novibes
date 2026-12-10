"""novibes training watch (stdlib only): the rules that stop a run and judge a smoke test.

The trainer (templates/train.py) applies them live; run.py applies them again to metrics.jsonl afterwards, so a
run is judged from what it logged, not from what the trainer said about itself.
"""
from __future__ import annotations

import math
from statistics import median


class Watch:
    """feed() one optimizer step's loss; it returns (kind, why) when the run must stop: nan or spike."""

    def __init__(self, spike: float, window: int, warmup: int):
        self.spike, self.window, self.warmup, self.losses = spike, window, warmup, []

    def feed(self, step: int, loss: float) -> tuple[str, str] | None:
        if not math.isfinite(loss):
            return "nan", f"the training loss is {loss} at step {step}"
        recent = self.losses[-self.window:]
        if len(self.losses) >= self.warmup and loss > self.spike * median(recent):
            return "spike", (f"the training loss jumped to {loss:.4g} at step {step}, over {self.spike:g}x the median "
                             f"{median(recent):.4g} of the {len(recent)} steps before")
        self.losses.append(loss)
        return None


def cap_minutes(caps: dict) -> float:
    """The run's wall-clock cap: max_minutes, or sooner when a paid GPU would spend max_usd first."""
    m = caps["max_minutes"]
    return min(m, caps["max_usd"] / caps["usd_per_hour"] * 60) if caps.get("usd_per_hour") else m


def learned(losses: list, share: float = 0.5) -> bool:
    """A smoke test learned when its last 3 losses average at most `share` of its first 3: one batch, seen over and
    over, must be memorised. A pipeline whose labels never reach the loss stays flat."""
    if len(losses) < 6 or not all(math.isfinite(x) for x in losses):
        return False
    return sum(losses[-3:]) / 3 <= share * sum(losses[:3]) / 3
