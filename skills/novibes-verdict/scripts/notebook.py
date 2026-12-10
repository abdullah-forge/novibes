"""Reviewer 2 on a notebook alone: reads an existing notebook or script, runs nothing, needs no novibes workspace.

Usage: python notebook.py FILE [--target COL] [--group] [--time] [--out REVIEW.md]
Options: --target COL   the label column, so target encoding on it is caught (LK02)
         --group        the rows share entities (customers, patients): a split must keep each one on one side
         --time         the rows have a time order: a split must train on the past and score the future
         --out FILE     also write the review as Markdown
What it reports, from the code alone:
  LK01-LK08     leaklint's findings (see leaklint.py): fit before the split, target encoding, selection or
                resampling before the split, splits that ignore entities or time
  NB01 hidden-state  code cells ran out of order, or some never ran: the outputs may not come from this code
  NB02 test-reused   test rows were scored by more than one model (or one model refitted in between), or
                     inside a loop: picking on the test rows makes the winner's score optimistic
Ruling: DON'T SHIP on a leaklint BLOCK; QUESTIONS on anything else found; NOTHING FOUND otherwise. Never SHIP:
reading code cannot test the number. For that, run the pipeline from novibes-start (Reviewer 2 then attacks the
model and opens a sealed test set once).
Exit: 0 nothing found | 1 a finding | 2 usage (missing file, not a notebook or Python, a syntax error)
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import leaklint as L  # noqa: E402

SCORERS = {"predict", "predict_proba", "predict_log_proba", "decision_function", "score", "evaluate"}
FITS = {"fit", "partial_fit", "fit_transform"}
TESTY = {"test", "xtest", "ytest", "te", "xte", "yte", "tst", "holdout"}
LOOPS = (ast.For, ast.AsyncFor, ast.While, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.Lambda)


def hidden_state(path: Path) -> str | None:
    """Why the notebook's outputs may not come from its code as written, or None: code cells must have run
    once each, top to bottom, as [1], [2], [3], ... in a fresh kernel."""
    if path.suffix.lower() != ".ipynb":
        return None
    cells = [c for c in json.loads(path.read_text(encoding="utf-8")).get("cells", [])
             if c.get("cell_type") == "code" and "".join(c.get("source", "")).strip()]
    counts = [c.get("execution_count") for c in cells]
    ran = [n for n in counts if n is not None]
    if not ran:
        return None  # never run: no outputs to doubt
    if ran != list(range(1, len(ran) + 1)):
        return (f"code cells ran as {['-' if n is None else n for n in counts][:12]}"
                + ("..." if len(counts) > 12 else "") + ", not [1], [2], [3] ... from the top: cells were rerun, "
                "deleted or run out of order")
    first = counts.index(None) if None in counts else len(counts)
    if any(n is not None for n in counts[first:]):
        return "some code cells never ran while later ones did"
    return None


def callee(call: ast.Call) -> str:
    return call.func.id if isinstance(call.func, ast.Name) else getattr(call.func, "attr", "")


def folds(tree) -> set:
    """Names that hold cross-validation folds, not the test set: targets of `for ... in <cv>.split(...)` (also
    through enumerate) and names assigned from them (X_te = X.iloc[test_index])."""
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.For, ast.comprehension)):
            it = n.iter.args[0] if isinstance(n.iter, ast.Call) and callee(n.iter) == "enumerate" and n.iter.args \
                else n.iter
            if isinstance(it, ast.Call) and isinstance(it.func, ast.Attribute) and it.func.attr == "split":
                out |= {x.id for x in ast.walk(n.target) if isinstance(x, ast.Name)}
    grew = bool(out)
    while grew:  # shortcut: a name reused for both folds and the real test set counts as folds; rare in one file
        new = {x.id for n in ast.walk(tree) if isinstance(n, ast.Assign)
               and any(isinstance(v, ast.Name) and v.id in out for v in ast.walk(n.value))
               for t in n.targets for x in ast.walk(t) if isinstance(x, ast.Name)} - out
        out |= new
        grew = bool(new)
    return out


def testy(node, skip=frozenset()) -> bool:
    """Does the expression mention a test-set variable (X_test, y_test, df_test, Xtest, holdout, ...)?"""
    for n in ast.walk(node):
        name = n.id if isinstance(n, ast.Name) else n.attr if isinstance(n, ast.Attribute) else None
        if name and name not in skip and any(t.lower() in TESTY for t in re.split(r"[_\d]+|(?<=[a-z])(?=[A-Z])", name) if t):
            return True
    return False


def varies(loop, model, changed: dict) -> bool:
    """Is the scored model a different one on each pass: named by the loop variable, or assigned or fitted
    inside the loop? (One model scored with several metrics in a loop is a single look.)"""
    if isinstance(loop, ast.Lambda):  # max(models, key=lambda m: m.score(X_test, y_test)) picks on test too
        looped = {a.arg for a in loop.args.args}
    else:
        targets = [loop.target] if isinstance(loop, (ast.For, ast.AsyncFor)) else \
            [g.target for g in getattr(loop, "generators", [])]
        looped = {x.id for t in targets for x in ast.walk(t) if isinstance(x, ast.Name)}
    names = {x.id for x in ast.walk(model) if isinstance(x, ast.Name)}
    return bool(names & looped) or any(loop.lineno <= line <= loop.end_lineno for x in names for line in changed.get(x, []))


def test_reused(text: str, where) -> list[str]:
    """Places where test rows pick between models: two or more (model, fit) pairs scored on them, or a loop."""
    tree = ast.parse(text)
    parent = {c: p for p in ast.walk(tree) for c in ast.iter_child_nodes(p)}
    changed = {}  # model name -> lines where it was assigned or fitted
    for n in ast.walk(tree):
        if isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            for t in n.targets if isinstance(n, ast.Assign) else [n.target]:
                if isinstance(t, ast.Name):
                    changed.setdefault(t.id, []).append(n.lineno)
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in FITS \
                and isinstance(n.func.value, ast.Name):
            changed.setdefault(n.func.value.id, []).append(n.lineno)
    cv = folds(tree)
    dummies = {t.id for n in ast.walk(tree) if isinstance(n, ast.Assign)  # a baseline scored next to the model
               and any(isinstance(c, ast.Call) and callee(c).startswith("Dummy") for c in ast.walk(n.value))
               for t in n.targets if isinstance(t, ast.Name)}
    sites, looped = {}, []
    for n in ast.walk(tree):
        if not (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in SCORERS
                and any(testy(a, cv) for a in [*n.args, *(k.value for k in n.keywords)])):
            continue
        who = ast.unparse(n.func.value)
        if who in dummies:
            continue
        fitted = sum(line < n.lineno for line in changed.get(who, []))
        sites.setdefault((who, fitted), n.lineno)
        loop = parent.get(n)  # the nearest enclosing loop that changes the model, past ones that only vary a metric
        while loop is not None and not (isinstance(loop, LOOPS) and varies(loop, n.func.value, changed)):
            loop = parent.get(loop)
        if loop is not None:
            looped.append(f"{who}.{n.func.attr} on test rows inside a loop or key function that changes the model "
                          f"({where(n.lineno)}): every pass is a look")
    out = looped[:3]
    if len(sites) > 1:
        models = sorted({w for w, _ in sites})
        out.append(f"test rows scored by {len(sites)} models or refits ({', '.join(models[:5])}; "
                   f"{', '.join(where(line) for line in sorted(set(sites.values()))[:5])}): choosing the best of them on "
                   "test makes its score optimistic; choose on a validation split and score test once")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("file", help="a .ipynb notebook or a .py script")
    ap.add_argument("--target", help="the label column")
    ap.add_argument("--group", action="store_true", help="the rows share entities")
    ap.add_argument("--time", action="store_true", help="the rows have a time order")
    ap.add_argument("--out", help="also write the review as Markdown")
    args = ap.parse_args()
    path = Path(args.file)
    if not path.is_file() or path.suffix.lower() not in (".ipynb", ".py"):
        print(f"{args.file}: give an existing .ipynb notebook or .py script", file=sys.stderr)
        return 2
    try:
        findings = L.lint([path], args.target, args.group, args.time)
        text, starts = L.source(path)
        lint = L.Lint()
        lint.starts = starts
        reused = test_reused(text, lint.at)
        hidden = hidden_state(path)
    except (OSError, ValueError, SyntaxError) as e:
        print(f"cannot read {args.file}: {e}", file=sys.stderr)
        return 2
    rows = [(f["severity"], f["code"], f"{f['rule']} at {f['where'].removeprefix(path.as_posix()).strip()}: {f['message']}. Fix: {f['fix']}")
            for f in findings]
    rows += [("QUESTION", "NB01", f"hidden-state: {hidden}. Restart the kernel and run all cells, then review again")
             ] if hidden else []
    rows += [("QUESTION", "NB02", f"test-reused: {r}") for r in reused]
    ruling = ("DON'T SHIP" if any(s == "BLOCK" for s, _, _ in rows) else "QUESTIONS" if rows else "NOTHING FOUND")
    opts = [o for o, on in ((f"--target {args.target}", args.target), ("--group", args.group), ("--time", args.time))
            if on]
    says = {"DON'T SHIP": "Reviewer 2 is not impressed: the code lets evaluation rows leak into training.",
            "QUESTIONS": "Reviewer 2 has questions before believing the number.",
            "NOTHING FOUND": "Reviewer 2 found nothing in the code. That is not a SHIP: the number itself is untested."}
    lines = [f"# Reviewer 2 on {path.name}: {ruling}", "", f"> {says[ruling]}", "",
             *([f"- **{s}** {c} {d}" for s, c, d in rows] or ["- no finding"]), "",
             f"Options: {', '.join(opts) or 'none'}. Without --group and --time, splits that ignore entities or time "
             "are not checked.",
             "", "This read the code only; nothing ran. To test the number (shuffled labels, one column at a time, "
             "a re-split, a sealed test set opened once), run the novibes pipeline from novibes-start.", ""]
    review = "\n".join(lines)
    print(review)
    if args.out:
        Path(args.out).write_text(review, encoding="utf-8")
        print(f"wrote {args.out}")
    return 1 if rows else 0


if __name__ == "__main__":
    sys.exit(main())
