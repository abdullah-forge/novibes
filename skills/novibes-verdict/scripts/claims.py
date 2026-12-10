"""claims: checks every metric number in a report against the receipts; a number with no receipt is struck out.

Usage: python claims.py REPORT [--ws DIR]
On each line of REPORT (Markdown or text) that names a metric (AUC, PR-AUC, accuracy, F1, precision, recall,
Brier, ECE, log loss, RMSE, MAE, R2, score), every decimal number and percentage is a claim. A claim matches
when a number in an intact model-stage receipt's metrics or JSON outputs equals it at the precision it is written with:
0.84 matches 0.8412, 84% matches 0.8412. A number right after the word "test" ("test PR-AUC 0.81") must match
one of the verdict's test numbers.
Writes <ws>/claims/<report name> with each unmatched number struck out, and lists them.
Exit: 0 every claim has a receipt | 1 some do not | 2 usage
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import receipt as R  # noqa: E402

METRIC = re.compile(r"\b(exact[ _-]?match|token[ _-]?f1|auc|auroc|auprc|pr[- ]?auc|roc|average precision|accuracy|f1|precision|recall|brier|"
                    r"ece|calibration error|log[- ]?loss|rmse|mae|r2|r²|r\^2|score)\b", re.I)
NUMBER = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?%|\d*\.\d+)(?!\.?\d)")
TEST = re.compile(r"\btest\b", re.I)
MODEL_STAGES = ("05T-tabular", "06T-calibrate", "07L-ft-run", "08-iterate", "09-verdict")


def claim(text: str) -> tuple[float, float]:
    """A number as written -> (value, tolerance): half a unit in its last digit, percentages as fractions."""
    digits = len(text.rstrip("%").partition(".")[2])
    if text.endswith("%"):
        return float(text[:-1]) / 100, 0.5 * 10 ** -(digits + 2)
    return float(text), 0.5 * 10 ** -digits


def claims_in(line: str) -> list[tuple[re.Match, float, float, bool]]:
    """(match, value, tolerance, is_test) for each claim on a line that names a metric. A number is a test claim
    when the words since the number before it say "test"; with no words between ("0.91 [0.88, 0.95]") it stays
    what the number before it was. So "CV 0.78 (test 0.81)" is one CV claim and one test claim."""
    if not METRIC.search(line):
        return []
    out, end, is_test = [], 0, False
    for m in NUMBER.finditer(line):
        between = line[end:m.start()]
        if re.search(r"[^\W\d_]", between):
            is_test = bool(TEST.search(between))
        out.append((m, *claim(m.group(1)), is_test))
        end = m.end()
    return out


def matches(value: float, tol: float, numbers) -> bool:
    return any(abs(value - n) <= tol + 1e-12 for n in numbers)


def _numbers(obj) -> list[float]:
    if isinstance(obj, bool):
        return []
    if isinstance(obj, (int, float)):
        return [float(obj)]
    if isinstance(obj, dict):
        return [n for v in obj.values() for n in _numbers(v)]
    if isinstance(obj, list):
        return [n for v in obj for n in _numbers(v)]
    return []


def receipt_numbers(ws: Path) -> tuple[list[float], list[float]]:
    """(every number, the verdict's test numbers) from the model stages' receipts whose files are intact. Data
    stages are left out: a column's maximum is not a score. A verdict that says DON'T SHIP still counts: its
    honest numbers are the ones to report."""
    every, test = [], []
    root = ws.resolve().parent
    for stage in MODEL_STAGES:
        rec, problem = R.check(ws, stage, need_pass=False)
        if rec is None or problem:
            continue
        every += _numbers(rec.get("metrics", {}))
        for o in rec.get("outputs", []):
            if o["path"].endswith(".json"):
                data = json.loads((root / o["path"]).read_text(encoding="utf-8"))
                every += _numbers(data)
                if stage == "09-verdict":
                    test += _numbers(data.get("test") or {})
    return every, test


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("report", help="the report, README or model card to check")
    ap.add_argument("--ws", default=R.NAME, help="workspace folder (default: %(default)s)")
    args = ap.parse_args()
    report = Path(args.report)
    if not report.is_file():
        R.die(f"{args.report}: no such file", R.USAGE)
    ws = Path(args.ws)
    every, test = receipt_numbers(ws)
    lines, missing, checked = report.read_text(encoding="utf-8").splitlines(keepends=True), [], 0
    for n, line in enumerate(lines):
        for m, value, tol, is_test in reversed(claims_in(line)):  # right to left, so earlier positions stay valid
            checked += 1
            if not matches(value, tol, test if is_test else every):
                missing.append((n + 1, m.group(1), is_test))
                why = "no test receipt" if is_test else "no receipt"
                line = f"{line[:m.start()]}~~{m.group(1)}~~ ({why}){line[m.end():]}"
        lines[n] = line
    out = ws / "claims" / report.name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(lines), encoding="utf-8")
    for n, text, is_test in sorted(missing):
        print(f"  line {n}: {text} has no {'test ' if is_test else ''}receipt")
    print(f"claims: {checked} number(s) checked, {len(missing)} without a receipt -> {out.as_posix()}")
    return R.GATE_FAILED if missing else R.OK


if __name__ == "__main__":
    sys.exit(main())
