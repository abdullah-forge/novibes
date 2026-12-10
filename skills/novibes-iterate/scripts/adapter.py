"""novibes adapter runner (stdlib only): runs the user's training code in its fit-predict mode on files prepared here.

Contract: EXE FILE --fit-predict TRAIN SCORE OUT --rung RUNG [--positive CLASS] [--seed N]
  fits RUNG on TRAIN (with the target), predicts SCORE (target removed) and writes OUT as row,pred.
  --seed is passed only by novibes-iterate, to measure how much the score moves between seeds.
The ladder template in novibes-tabular has this mode. It runs in the project folder, as an argument list.
Copied byte-identical into the scripts/ folder of every skill that imports it; source of truth: shared/adapter.py.
"""
from __future__ import annotations

import csv
import random
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import receipt as R  # noqa: E402
import table as T  # noqa: E402


class Adapter:
    """Runs one training script. Train files keep the target; score files lose it."""

    def __init__(self, python, code, cwd: Path, tmp: Path, cols, kind, target, rung, positive, task):
        self.cmd = [python, str(Path(code).resolve())]
        self.cwd, self.tmp, self.cols, self.kind, self.target = cwd, tmp, cols, kind, target
        self.rung, self.positive, self.task, self.calls = rung, positive, task, 0

    def __call__(self, train, rows, drop=(), shuffle: int | None = None, seed: int | None = None) -> list:
        """Predictions for rows, trained on train without the drop columns, its labels shuffled by seed shuffle."""
        keep = [c for c in self.cols if c not in drop]
        if shuffle is not None:
            ys = [r[self.target] for r in train]
            random.Random(shuffle).shuffle(ys)
            train = [{**r, self.target: v} for r, v in zip(train, ys)]
        tr, sc, out = (self.tmp / f"train{self.kind}", self.tmp / f"score{self.kind}", self.tmp / "out.csv")
        tr.write_text(T.dumps(keep, train, self.kind), encoding="utf-8")
        sc.write_text(T.dumps([c for c in keep if c != self.target], rows, self.kind), encoding="utf-8")
        out.unlink(missing_ok=True)
        cmd = [*self.cmd, "--fit-predict", str(tr), str(sc), str(out), "--rung", self.rung]
        cmd += ["--positive", self.positive] if self.positive is not None else []
        cmd += ["--seed", str(seed)] if seed is not None else []
        res = subprocess.run(cmd, cwd=self.cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        self.calls += 1
        if res.returncode:
            R.die(f"the adapter failed (exit {res.returncode}): {(res.stderr or res.stdout).strip()[-800:]}", R.USAGE)
        preds = {}
        try:
            with open(out, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    i = int(r["row"])
                    if i in preds:
                        raise ValueError(f"row {i} twice")
                    preds[i] = r["pred"] if self.task == "multiclass" else float(r["pred"])
        except (OSError, KeyError, TypeError, ValueError) as e:
            R.die(f"the adapter's output is not row,pred ({e})", R.USAGE)
        if set(preds) != set(range(len(rows))):
            R.die(f"the adapter predicted {len(preds)} rows, not each of the {len(rows)} it was given once", R.USAGE)
        if self.task == "binary" and not all(0 <= p <= 1 for p in preds.values()):
            R.die("the adapter's binary predictions must be probabilities in [0, 1]", R.USAGE)
        return [preds[i] for i in range(len(rows))]
