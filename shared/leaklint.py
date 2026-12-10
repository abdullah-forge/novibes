"""leaklint: finds training code that lets evaluation rows leak into training, before any score is reported.

Reads .py files and .ipynb notebooks (code cells in order) with the standard library's ast; runs nothing.
It follows which variables hold which rows (a file, a variable read from somewhere, a split's training or
held-out part) and which were changed by something fitted before the split.

BLOCK (exit 1):
  LK01 fit-before-split     a model is scored on held-out rows it was fitted on
  LK02 target-encoding      target statistics computed on rows that later reach a split or CV
  LK03 feature-selection    supervised feature selection fitted before a split or CV
  LK04 resampling           SMOTE or other over/undersampling before a split or CV
  LK05 unsplit-data         reads raw, 02-clean, 03-scrub, the vault or an unsealed test file: test rows are there
  LK06 cv-ignores-groups    a row split or CV that is not grouped, while the data has an entity column
  LK07 cv-ignores-time      a shuffled split or CV that is not time-ordered, while the data has a time column
WARN (printed, exit 0):
  LK08 global-preprocessing a scaler, imputer or other transformer fitted before a split or CV

Usage: python leaklint.py FILE [FILE ...] [--target COL] [--group] [--time] [--raw NAME ...] [--json]
Exit: 0 no BLOCK finding | 1 BLOCK findings | 2 usage (missing file, syntax error)
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

RULES = {
    "LK01": ("BLOCK", "fit-before-split", "Split first, fit on the training part only, then score the held-out part."),
    "LK02": ("BLOCK", "target-encoding", "Put the encoder in a Pipeline, so each CV fold fits it on its own training rows."),
    "LK03": ("BLOCK", "feature-selection", "Put the selector in a Pipeline, so each CV fold selects on its own training rows."),
    "LK04": ("BLOCK", "resampling", "Resample inside the folds with an imblearn Pipeline, or use class weights."),
    "LK05": ("BLOCK", "unsplit-data", "Read only novibes/04-split train and valid; the test rows stay sealed."),
    "LK06": ("BLOCK", "cv-ignores-groups", "Use GroupKFold or StratifiedGroupKFold with groups= the entity column."),
    "LK07": ("BLOCK", "cv-ignores-time", "Use TimeSeriesSplit on rows sorted by time, or score on the later valid file."),
    "LK08": ("WARN", "global-preprocessing", "Usually small: move it into a Pipeline, so each fold fits its own."),
}
TARGET_ENC = {"TargetEncoder", "LeaveOneOutEncoder", "CatBoostEncoder", "MEstimateEncoder", "JamesSteinEncoder",
              "WOEEncoder", "GLMMEncoder", "QuantileEncoder", "SummaryEncoder"}
SELECTORS = {"SelectKBest", "SelectPercentile", "SelectFpr", "SelectFdr", "SelectFwe", "GenericUnivariateSelect",
             "RFE", "RFECV", "SelectFromModel", "SequentialFeatureSelector", "BorutaPy"}
RESAMPLERS = {"SMOTE", "SMOTENC", "SMOTEN", "ADASYN", "BorderlineSMOTE", "SVMSMOTE", "KMeansSMOTE",
              "RandomOverSampler", "RandomUnderSampler", "SMOTETomek", "SMOTEENN", "NearMiss", "TomekLinks",
              "ClusterCentroids", "EditedNearestNeighbours"}
SEARCHES = {"GridSearchCV", "RandomizedSearchCV", "HalvingGridSearchCV", "HalvingRandomSearchCV", "BayesSearchCV"}
CV_FUNCS = {"train_test_split", "cross_val_score", "cross_validate", "cross_val_predict", "learning_curve",
            "validation_curve", "permutation_test_score"}
GROUPED = {"GroupKFold", "StratifiedGroupKFold", "GroupShuffleSplit", "LeaveOneGroupOut", "LeavePGroupsOut",
           "PredefinedSplit"}
TIMED = {"TimeSeriesSplit", "PredefinedSplit"}
FITS = {"fit", "fit_transform", "fit_resample", "fit_predict"}
APPLIES = {"transform", "predict", "predict_proba", "predict_log_proba", "decision_function", "score"}
DATA_PATH = re.compile(r"\.(csv|tsv|jsonl|json|parquet|feather|xlsx?|npy|npz)$", re.I)
HELD_OUT = re.compile(r"(^|[^a-z])(valid|val|test|holdout|eval)", re.I)
UNSPLIT = re.compile(r"02-clean|03-scrub|vault\.json|novibes-test-", re.I)
PY_CELL_MAGICS = {"%%time", "%%timeit", "%%capture", "%%prun", "%%debug"}  # cell magics whose body is Python


def callee(node) -> str | None:
    f = node.func if isinstance(node, ast.Call) else None
    return f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None


def splitter(name: str | None) -> bool:
    return bool(name) and (name.endswith(("KFold", "Split", "Out")) or name in GROUPED)


def kind(ctor) -> str:
    """The rule an object built by this constructor falls under when it is fitted too early. A Pipeline
    counts as its worst step, so Pipeline([SelectKBest(), ...]).fit_transform(X, y) is feature selection."""
    names = {callee(n) for n in ast.walk(ctor) if isinstance(n, ast.Call)} if ctor is not None else set()
    return ("LK02" if names & TARGET_ENC else "LK03" if names & SELECTORS else "LK04" if names & RESAMPLERS
            else "LK08")


def source(path: Path) -> tuple[str, list[int]]:
    """Code text and, for notebooks, the first line of each code cell (to report cell numbers)."""
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() != ".ipynb":
        return text, []
    lines, starts = [], []
    for cell in json.loads(text).get("cells", []):
        if cell.get("cell_type") == "code":
            src = cell.get("source", "")
            src = "".join(src) if isinstance(src, list) else src
            magic = (src.split() or [""])[0]
            other = magic.startswith("%%") and magic not in PY_CELL_MAGICS  # %%bash, %%sql: not Python at all
            starts.append(len(lines) + 1)  # magics and shell lines are not Python
            lines += ["" if other or s.lstrip().startswith(("%", "!")) else s for s in src.splitlines()] + [""]
    return "\n".join(lines), starts


class Scope:
    """One pass, in statement order, over a module or a function body."""

    def __init__(self, lint: "Lint"):
        self.lint = lint
        self.lin, self.taint, self.ctor, self.fit = {}, {}, {}, {}

    # ---- what an expression holds ----
    def lineage(self, node) -> frozenset:
        """Source tokens of the rows an expression holds. A fitted object's own rows are not passed on:
        scaler.transform(X_te) holds X_te's rows, not the rows the scaler was fitted on."""
        if isinstance(node, ast.Name):
            return self.lin.get(node.id, frozenset())
        if isinstance(node, ast.Constant):
            if not (isinstance(node.value, str) and DATA_PATH.search(node.value)):
                return frozenset()
            path = node.value.replace("\\", "/").lower()
            if HELD_OUT.search(path.rsplit("/", 1)[-1]):
                self.lint.held.add(f"file:{path}")
            return frozenset({f"file:{path}"})
        if isinstance(node, ast.Subscript):  # X.iloc[test_idx] holds only that part of the split
            parts = {t for t in self.lineage(node.slice) if t.startswith("split@")}
            if parts:
                return frozenset(parts)
        out = set()
        for child in ast.iter_child_nodes(node):
            if not (isinstance(node, ast.Call) and child is node.func and isinstance(child, ast.Attribute)
                    and child.attr in FITS | APPLIES):
                out |= self.lineage(child)
        return frozenset(out)

    def tainted(self, node) -> frozenset:
        return frozenset(t for n in ast.walk(node) if isinstance(n, ast.Name) for t in self.taint.get(n.id, ()))

    def constructor(self, node):
        """The call that built an object: Model() itself, or the constructor a variable was bound to."""
        if isinstance(node, ast.Name):
            return self.ctor.get(node.id)
        return node if isinstance(node, ast.Call) else None

    # ---- statements ----
    def run(self, body: list) -> None:
        for stmt in body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.lint.later.append(stmt.body)
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                self.loop(stmt)
                self.run(stmt.body)
                self.run(stmt.orelse)
            elif isinstance(stmt, (ast.If, ast.While, ast.With, ast.AsyncWith, ast.Try)):
                for part in (getattr(stmt, "test", None), *(i.context_expr for i in getattr(stmt, "items", []))):
                    if part is not None:
                        self.calls(part)
                for part in ("body", "orelse", "finalbody"):
                    self.run(getattr(stmt, part, []))
                for h in getattr(stmt, "handlers", []):
                    self.run(h.body)
            elif not isinstance(stmt, ast.ClassDef):
                self.simple(stmt)

    def loop(self, stmt) -> None:
        """for tr, te in cv.split(X): tr and te index the training and held-out rows of X."""
        it, target = stmt.iter, stmt.target
        if isinstance(it, ast.Call) and callee(it) == "enumerate" and it.args:
            it = it.args[0]
            target = target.elts[-1] if isinstance(target, ast.Tuple) else target
        self.calls(stmt.iter)
        if callee(it) == "split" and it.args and isinstance(target, ast.Tuple) and len(target.elts) == 2:
            self.split_parts(target.elts, [it.args[0]] * 2, it.lineno)

    def split_parts(self, targets, arrays, line) -> None:
        for i, (t, arr) in enumerate(zip(targets, arrays)):
            tok = f"split@{line}:{i}"
            self.lint.parents[tok] = self.lineage(arr)
            if i % 2:
                self.lint.held.add(tok)
            for name in self.names(t):
                self.lin[name], self.taint[name] = frozenset({tok}), self.tainted(arr)

    @staticmethod
    def names(target) -> list[str]:
        """Variables a target writes: x, (a, b), and df for df["col"] or df.col."""
        if isinstance(target, ast.Name):
            return [target.id]
        if isinstance(target, (ast.Tuple, ast.List)):
            return [n for e in target.elts for n in Scope.names(e)]
        while isinstance(target, (ast.Subscript, ast.Attribute, ast.Starred)):
            target = target.value
        return [target.id] if isinstance(target, ast.Name) else []

    def simple(self, stmt) -> None:
        made = self.calls(stmt)
        value = getattr(stmt, "value", None)
        targets = stmt.targets if isinstance(stmt, ast.Assign) else \
            [stmt.target] if isinstance(stmt, (ast.AugAssign, ast.AnnAssign)) else []
        for name, t in made["inplace"]:
            self.taint[name] = self.taint.get(name, frozenset()) | {t}
        if value is None or not targets:
            return
        if callee(value) == "train_test_split" and isinstance(targets[0], ast.Tuple):
            arrays = [a for a in value.args if not isinstance(a, ast.Starred)]
            if arrays:
                self.split_parts(targets[0].elts, [arrays[min(i // 2, len(arrays) - 1)]
                                                   for i in range(len(targets[0].elts))], value.lineno)
            return
        lin, taint = self.lineage(value), self.tainted(value) | frozenset(made["taint"])
        for t in targets:
            whole = isinstance(t, (ast.Name, ast.Tuple, ast.List))
            for name in self.names(t):
                fresh = lin or frozenset({f"src:{name}@{stmt.lineno}"})  # a source the lint cannot see into
                if whole and not lin and HELD_OUT.search(name):
                    self.lint.held.add(f"src:{name}@{stmt.lineno}")
                self.lin[name] = fresh if whole else lin | self.lin.get(name, frozenset())
                self.taint[name] = taint if whole else taint | self.taint.get(name, frozenset())
                if isinstance(t, ast.Name) and isinstance(value, ast.Call):
                    if callee(value) == "fit" and isinstance(value.func, ast.Attribute):  # m = Model().fit(X)
                        self.ctor[name] = self.constructor(value.func.value)
                        self.fit[name] = made["fitted"]
                    else:
                        self.ctor[name] = value

    def calls(self, node) -> dict:
        """Check every call in a statement; returns the taint its result carries."""
        made = {"taint": set(), "inplace": [], "fitted": None}
        for c in ast.walk(node):
            if isinstance(c, ast.Subscript) and self.lint.target and callee(c.value) == "groupby" and any(
                    isinstance(k, ast.Constant) and k.value == self.lint.target for k in ast.walk(c.slice)):
                made["taint"].add(("LK02", c.lineno, f"groupby(...)[{self.lint.target!r}]"))
            if not isinstance(c, ast.Call):
                continue
            name, line = callee(c), c.lineno
            if name == "fillna" and any(callee(a) in ("mean", "median", "mode") for x in c.args
                                        for a in ast.walk(x)):
                t = ("LK08", line, "fillna with a statistic of the whole table")
                made["taint"].add(t)
                if any(k.arg == "inplace" for k in c.keywords) and isinstance(c.func, ast.Attribute):
                    made["inplace"] += [(n, t) for n in self.names(c.func.value)]
            if name in CV_FUNCS:
                self.split_point(c, name, self.cv_splitter(c))
            if not isinstance(c.func, ast.Attribute):
                continue
            recv = c.func.value
            key = recv.id if isinstance(recv, ast.Name) else f"<object at line {line}>"
            ctor = self.constructor(recv)
            label = callee(ctor) or key
            if name in FITS:
                if label in SEARCHES:
                    self.split_point(c, label, self.cv_splitter(ctor))
                data = c.args[0] if c.args else next((k.value for k in c.keywords if k.arg == "X"), None)
                made["fitted"] = self.fit[key] = (self.lineage(data) if data is not None else frozenset(), line,
                                                  label, kind(ctor))
                if name in ("fit_transform", "fit_resample"):
                    made["taint"].add((kind(ctor), line, f"{label}.{name}"))
            elif name in APPLIES and key in self.fit and c.args:
                fitted, fline, flabel, fkind = self.fit[key]
                rows = self.lint.closure(self.lineage(c.args[0]))
                if rows & self.lint.held and fitted & rows:
                    self.lint.add("LK01" if name != "transform" else fkind, line,
                                  f"{flabel} was fitted at {self.lint.at(fline)} on rows that include the held-out rows it "
                                  f"{'transforms' if name == 'transform' else 'scores'} here")
                elif name == "transform" and fitted & self.lineage(c.args[0]):
                    made["taint"].add((fkind, fline, f"{flabel}.fit"))
            elif name == "split" and splitter(label):
                self.split_point(c, f"{label}.split", label)
        return made

    def cv_splitter(self, call) -> str | None:
        """The splitter a CV call uses: KFold for cv=None or an int, a splitter class, else None (unknown)."""
        if call is None:
            return None
        cv = next((k.value for k in call.keywords if k.arg == "cv"), None)
        if cv is None and callee(call) in SEARCHES and len(call.args) > 2:
            cv = call.args[2]
        if cv is None or isinstance(cv, ast.Constant):
            return "KFold"  # scikit-learn's default; groups= is ignored then
        name = callee(self.constructor(cv))
        return name if splitter(name) else None

    def split_point(self, c, name, split_by) -> None:
        """Rows reaching a split or CV must carry nothing fitted on all of them, and the split must respect
        the entity and time columns."""
        for arg in [*c.args, *(k.value for k in c.keywords if k.arg != "cv")]:
            for code, fline, what in self.tainted(arg):
                self.lint.add(code, fline, f"{what} ran on rows that reach {name} at {self.lint.at(c.lineno)}")
        if name == "train_test_split":
            kw = {k.arg: k.value for k in c.keywords}
            if self.lint.group:
                self.lint.add("LK06", c.lineno, "train_test_split cuts rows, so one entity lands on both sides")
            if self.lint.time and not (isinstance(kw.get("shuffle"), ast.Constant) and kw["shuffle"].value is False):
                self.lint.add("LK07", c.lineno, "train_test_split shuffles: later rows train a model scored on "
                                                "earlier ones")
            return
        if split_by is None:
            return  # a splitter built somewhere the lint cannot follow
        if self.lint.group and split_by not in GROUPED:
            self.lint.add("LK06", c.lineno, f"{name} splits with {split_by}: one entity's rows land in training "
                                            "and validation folds")
        if self.lint.time and split_by not in TIMED:
            self.lint.add("LK07", c.lineno, f"{name} splits with {split_by}: folds mix earlier and later periods")


class Lint:
    def __init__(self, target=None, group=False, time=False, raw=()):
        self.target, self.group, self.time = target, group, time
        self.raw = {Path(r).name.lower() for r in raw}
        self.findings, self.file, self.starts = [], "", []
        self.parents, self.held, self.later = {}, set(), []

    def closure(self, tokens) -> set:
        """The tokens plus everything they were cut from: a split part belongs to its whole."""
        seen, todo = set(), list(tokens)
        while todo:
            t = todo.pop()
            if t not in seen:
                seen.add(t)
                todo += self.parents.get(t, ())
        return seen

    def at(self, line: int) -> str:
        if not self.starts:
            return f"line {line}"
        cell = max(i for i, s in enumerate(self.starts) if s <= line)
        return f"cell {cell + 1} line {line - self.starts[cell] + 1}"

    def add(self, code: str, line: int, msg: str) -> None:
        sev, rule, fix = RULES[code]
        f = {"code": code, "severity": sev, "rule": rule, "where": f"{self.file} {self.at(line)}", "message": msg, "fix": fix}
        if f not in self.findings:
            self.findings.append(f)

    def check(self, path: Path) -> None:
        self.file = path.as_posix()
        text, self.starts = source(path)
        tree = ast.parse(text, filename=self.file)
        docs = {id(s.value) for s in ast.walk(tree) if isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant)}
        for n in ast.walk(tree):
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs:
                v = n.value.replace("\\", "/")
                if UNSPLIT.search(v) or ("04-split" not in v and v.rsplit("/", 1)[-1].lower() in self.raw):
                    self.add("LK05", n.lineno, f"{n.value!r} holds rows outside the train/valid split")
        self.later = [tree.body]
        while self.later:  # the module first, then each function body as its own scope
            Scope(self).run(self.later.pop(0))


def lint(paths, target=None, group=False, time=False, raw=()) -> list[dict]:
    """Findings for these files. Raises OSError, ValueError or SyntaxError on unreadable input."""
    out = []
    for p in paths:
        one = Lint(target, group, time, raw)
        one.check(Path(p))
        out += one.findings
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+", help=".py or .ipynb files")
    ap.add_argument("--target", help="target column name, to spot hand-made target encoding")
    ap.add_argument("--group", action="store_true", help="the data has an entity column: CV must be grouped")
    ap.add_argument("--time", action="store_true", help="the data has a time column: CV must keep time order")
    ap.add_argument("--raw", nargs="*", default=[], help="raw data file names the code must not read")
    ap.add_argument("--json", action="store_true", help="print findings as JSON")
    args = ap.parse_args()
    try:
        found = lint(args.files, args.target, args.group, args.time, args.raw)
    except (OSError, ValueError, SyntaxError) as e:
        print(f"leaklint: cannot read {e}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(found, indent=1))
    else:
        for f in found:
            print(f"{f['severity']:<5} {f['code']} {f['rule']}  {f['where']}\n      {f['message']}\n      fix: {f['fix']}")
        blocks = sum(f["severity"] == "BLOCK" for f in found)
        print(f"leaklint: {blocks} BLOCK, {len(found) - blocks} WARN in {len(args.files)} file(s)")
    return 1 if any(f["severity"] == "BLOCK" for f in found) else 0


if __name__ == "__main__":
    sys.exit(main())
