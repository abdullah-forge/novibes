"""novibes metrics: the numbers the tabular stages report, in the standard library only.

Binary metrics take y as 0/1 and p as the probability of the positive class. Label metrics take class
labels; regression metrics take values. Every stage that reports a number imports this module, so a
number means the same thing in every receipt.
"""
from __future__ import annotations

import bisect
import csv
import math
import random
import statistics
from collections import Counter, defaultdict

ALIASES = {"auc": "roc_auc", "auroc": "roc_auc", "roc-auc": "roc_auc", "rocauc": "roc_auc",
           "average_precision": "pr_auc", "auprc": "pr_auc", "ap": "pr_auc", "pr-auc": "pr_auc",
           "logloss": "log_loss", "cross_entropy": "log_loss", "brier_score": "brier", "macro_f1": "f1_macro",
           "f1-macro": "f1_macro", "balanced_acc": "balanced_accuracy", "r^2": "r2", "r_squared": "r2"}
TOO_GOOD = 0.98  # at or above this, a score is a leak until shown otherwise
EPS = 1e-6


def auc(y, p) -> float:
    """ROC AUC as the Mann-Whitney statistic; tied scores count half."""
    order = sorted(range(len(p)), key=p.__getitem__)
    rank_sum, i = 0.0, 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and p[order[j + 1]] == p[order[i]]:
            j += 1
        mid = (i + j) / 2 + 1
        rank_sum += mid * sum(y[order[k]] for k in range(i, j + 1))
        i = j + 1
    pos = sum(y)
    neg = len(y) - pos
    if not pos or not neg:
        raise ValueError("AUC needs both classes")
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)


def average_precision(y, p) -> float:
    """PR AUC as average precision (scikit-learn's definition): precision at each threshold, weighted by the
    recall it adds. Tied scores form one threshold."""
    pos = sum(y)
    if not pos:
        raise ValueError("average precision needs a positive")
    order = sorted(range(len(p)), key=lambda k: -p[k])
    tp = fp = 0
    ap, i = 0.0, 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and p[order[j + 1]] == p[order[i]]:
            j += 1
        hit = sum(y[order[k]] for k in range(i, j + 1))
        tp, fp = tp + hit, fp + (j - i + 1 - hit)
        ap += hit / pos * tp / (tp + fp)
        i = j + 1
    return ap


def log_loss(y, p, eps: float = 1e-15) -> float:
    return -sum(math.log(min(max(q, eps), 1 - eps)) if t else math.log(min(max(1 - q, eps), 1 - eps))
                for t, q in zip(y, p)) / len(y)


def brier(y, p) -> float:
    return sum((q - t) ** 2 for t, q in zip(y, p)) / len(y)


def f1(y, p, threshold: float = 0.5) -> float:
    tp = sum(1 for t, q in zip(y, p) if t and q >= threshold)
    fp = sum(1 for t, q in zip(y, p) if not t and q >= threshold)
    fn = sum(1 for t, q in zip(y, p) if t and q < threshold)
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def accuracy(y, yhat) -> float:
    return sum(1 for a, b in zip(y, yhat) if a == b) / len(y)


def balanced_accuracy(y, yhat) -> float:
    classes = sorted(set(y), key=str)
    return sum(sum(1 for a, b in zip(y, yhat) if a == c and b == c) / sum(1 for a in y if a == c)
               for c in classes) / len(classes)


def f1_macro(y, yhat) -> float:
    scores = []
    for c in sorted(set(y), key=str):
        tp = sum(1 for a, b in zip(y, yhat) if a == c and b == c)
        wrong = sum(1 for a, b in zip(y, yhat) if (a == c) != (b == c))
        scores.append(2 * tp / (2 * tp + wrong) if tp else 0.0)
    return sum(scores) / len(scores)


def mae(y, v) -> float:
    return sum(abs(a - b) for a, b in zip(y, v)) / len(y)


def rmse(y, v) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(y, v)) / len(y))


def r2(y, v) -> float:
    mean = sum(y) / len(y)
    total = sum((a - mean) ** 2 for a in y)
    if not total:
        raise ValueError("R2 needs a target that varies")
    return 1 - sum((a - b) ** 2 for a, b in zip(y, v)) / total


# name -> (function, higher is better, input kind). "prob": binary y 0/1 and probabilities;
# "label": class labels (binary probabilities become labels at 0.5); "value": regression.
METRICS = {
    "roc_auc": (auc, True, "prob"), "pr_auc": (average_precision, True, "prob"),
    "log_loss": (log_loss, False, "prob"), "brier": (brier, False, "prob"), "f1": (f1, True, "prob"),
    "accuracy": (accuracy, True, "label"), "balanced_accuracy": (balanced_accuracy, True, "label"),
    "f1_macro": (f1_macro, True, "label"),
    "mae": (mae, False, "value"), "rmse": (rmse, False, "value"), "r2": (r2, True, "value"),
}
KINDS = {"binary": {"prob", "label"}, "multiclass": {"label"}, "regression": {"value"}}
BOUNDED = {"roc_auc", "pr_auc", "f1", "accuracy", "balanced_accuracy", "f1_macro", "r2"}  # 1.0 is perfect


def resolve(name: str) -> str | None:
    key = str(name).strip().lower().replace(" ", "_")
    key = ALIASES.get(key, key)
    return key if key in METRICS else None


def score(name: str, y, pred) -> float:
    """The metric on predictions as the ladder writes them: probabilities (binary), labels or values."""
    fn, _, kind = METRICS[name]
    if kind == "label" and pred and isinstance(pred[0], float):
        pred = [int(q >= 0.5) for q in pred]
    return fn(y, pred)


def ci(name: str, y, pred, units=None, rounds: int = 400, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap interval. units: one key per row (the entity); whole entities are resampled, because
    rows of one customer are not independent. Resamples the metric cannot use (one class only) are skipped."""
    return _boot(lambda idx: score(name, [y[i] for i in idx], [pred[i] for i in idx]), len(y), units, rounds, seed)


def gain_ci(name: str, y, bases, news, units=None, rounds: int = 400, seed: int = 0) -> tuple[float, float]:
    """95% paired bootstrap interval of mean_gain (positive = better, in the metric's direction): each resample of
    whole entities scores every run of both models, so their shared luck cancels out."""
    at = lambda v, idx: [v[i] for i in idx]  # noqa: E731
    return _boot(lambda idx: mean_gain(name, at(y, idx), [at(b, idx) for b in bases], [at(n, idx) for n in news]),
                 len(y), units, rounds, seed)


def mean_gain(name: str, y, bases, news) -> float:
    """The gain averaged over paired runs: seed s of base against seed s of new."""
    return statistics.fmean(gain(name, y, b, n) for b, n in zip(bases, news, strict=True))


def gain(name: str, y, base, new) -> float:
    """How much better new scores than base, in the metric's direction (lower MAE is a positive gain)."""
    return (score(name, y, new) - score(name, y, base)) * (1 if METRICS[name][1] else -1)


def chance(name: str, y, pred, rounds: int = 50) -> float:
    """The score of these predictions once their link to the labels is broken: what learning nothing earns."""
    rng, p, total = random.Random(0), list(pred), 0.0
    for _ in range(rounds):
        rng.shuffle(p)
        total += score(name, y, p)
    return round(total / rounds, 4)


def _boot(stat, n: int, units, rounds: int, seed: int) -> tuple[float, float]:
    # shortcut: pure-Python resampling, a few seconds per rung at 10k rows; vectorise if 100k+ rows get slow.
    groups = {}
    for i, u in enumerate(units if units is not None else range(n)):
        groups.setdefault(u, []).append(i)
    blocks, rng, out = list(groups.values()), random.Random(seed), []
    for _ in range(rounds * 2):
        idx = [i for b in rng.choices(blocks, k=len(blocks)) for i in b]
        try:
            out.append(stat(idx))
        except (ValueError, ZeroDivisionError):
            continue
        if len(out) == rounds:
            break
    if len(out) < rounds // 2:
        raise ValueError("too few usable resamples for an interval (one class almost everywhere?)")
    out.sort()
    return out[int(0.025 * len(out))], out[min(len(out) - 1, int(0.975 * len(out)))]


def ece(y, p, bins: int = 10) -> tuple[float, list[dict]]:
    """Expected calibration error over equal-width bins, and the bins (for a reliability table)."""
    table = []
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, q in enumerate(p) if lo <= q < hi or (b == bins - 1 and q == 1.0)]
        if idx:
            table.append({"lo": lo, "hi": hi, "n": len(idx), "mean_p": sum(p[i] for i in idx) / len(idx),
                          "positive_rate": sum(y[i] for i in idx) / len(idx)})
    return sum(t["n"] * abs(t["mean_p"] - t["positive_rate"]) for t in table) / len(y), table


def logit(q: float) -> float:
    q = min(max(q, EPS), 1 - EPS)
    return math.log(q / (1 - q))


def sigmoid(z: float) -> float:
    return 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))


def calibrated(cal: dict, p) -> list:
    """A frozen calibrator from calibration.json applied to scores: calibrate fits it, verdict applies it."""
    if cal["method"] == "platt":
        return [sigmoid(cal["a"] * logit(q) + cal["b"]) for q in p]
    if cal["method"] == "isotonic":
        up, val = cal["upper"], cal["value"]
        return [val[min(bisect.bisect_left(up, q), len(val) - 1)] for q in p]
    return list(p)


def cost_at(p, y, t: float, cost_fp: float, cost_fn: float) -> float:
    """Cost per row of acting (predicting positive) when the probability is at least t."""
    return sum(cost_fp if q >= t and not v else cost_fn if q < t and v else 0 for q, v in zip(p, y)) / len(y)


def read_preds(path, task: str) -> dict:
    """A prediction file (row, rung, seed, [fold,] pred) as {(rung, seed): {row: (fold, pred)}}.
    Raises ValueError on a malformed file or a row predicted twice by one run."""
    out = defaultdict(dict)
    with open(path, newline="", encoding="utf-8") as f:
        for n, r in enumerate(csv.DictReader(f), 2):
            try:
                pred = r["pred"] if task == "multiclass" else float(r["pred"])
                key, row = (r["rung"], int(r["seed"])), int(r["row"])
            except (KeyError, TypeError, ValueError):
                raise ValueError(f"line {n} of {path} needs row, rung, seed and a pred") from None
            if row in out[key]:
                raise ValueError(f"{path}: row {row} appears twice for rung {key[0]} seed {key[1]}")
            out[key][row] = (r.get("fold"), pred)
    return out


def seed_mean(runs: list, rows: list, task: str) -> list:
    """One prediction per row across seeds: the mean, or the most common class."""
    if task == "multiclass":
        return [Counter(run[r][1] for run in runs).most_common(1)[0][0] for r in rows]
    return [statistics.fmean(run[r][1] for run in runs) for r in rows]
