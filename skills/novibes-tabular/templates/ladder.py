"""novibes ladder: dummy, then linear, then gradient boosting, each inside one leak-proof Pipeline, 5 seeds.

Run from the project root after novibes-split:  python ladder.py
It reads only novibes/04-split/train and valid, the two files the split receipt lists, and stops if
either changed since. Cross-validation on train follows the split: grouped by entity, forward in time,
or stratified at random. It writes to novibes/05T-tabular/:
  oof.csv         out-of-fold predictions on train: row, rung, seed, fold, pred
  valid_pred.csv  predictions on valid from each rung refit on all of train: row, rung, seed, pred
  ladder.json     task, positive class, CV scheme, seeds, rungs, features used and skipped
Then run cv_report.py. pred is the positive-class probability (binary), the class (multiclass) or the
value (regression); row is the 0-based data row of the train or valid file.

Adapter mode, which novibes-verdict calls to refit the chosen rung on files it prepares:
  python ladder.py --fit-predict TRAIN SCORE OUT --rung linear [--positive 1] [--seed N]
fits on TRAIN (with the target), predicts SCORE (no target column) and writes OUT as row,pred.

Edit it freely (features, models, more rungs), but keep every fitted step inside the Pipeline and keep the
output format: cv_report lints this file and recomputes every number from these outputs.
Verified on 2026-12-05: Python 3.12, scikit-learn 1.9.1, pandas 3.1.2, numpy 2.5.4.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

WS = Path("novibes")
OUT = WS / "05T-tabular"
SEEDS, FOLDS, MAX_LEVELS = [0, 1, 2, 3, 4], 5, 50


def split_files() -> dict:
    """train and valid as the split receipt lists them; stops if they changed since."""
    rec = json.loads((WS / "04-split" / "RECEIPT.json").read_text(encoding="utf-8"))
    if rec.get("status") != "pass":
        sys.exit("04-split has not passed: run novibes-split first")
    files = {}
    for out in rec["outputs"]:
        path = WS.resolve().parent / out["path"]  # receipt paths are relative to the project root
        if path.stem in ("train", "valid"):
            if hashlib.sha256(path.read_bytes()).hexdigest() != out["sha256"]:
                sys.exit(f"{path} changed after the split receipt: rerun novibes-split")
            files[path.stem] = path
    return files


def read(path: Path) -> pd.DataFrame:
    if path.suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    return pd.read_csv(path, sep="\t" if path.suffix == ".tsv" else ",", keep_default_na=False, na_values=[""])


def cutter(task: str, mode: str, seed: int, steps: int = 0):
    """The CV splitter that cuts train the way novibes-split cut the data."""
    if mode == "time":
        return TimeSeriesSplit(min(FOLDS, steps - 1))
    if mode == "group":
        return (StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed) if task != "regression"
                else GroupKFold(FOLDS, shuffle=True, random_state=seed))
    return (StratifiedKFold(FOLDS, shuffle=True, random_state=seed) if task != "regression"
            else KFold(FOLDS, shuffle=True, random_state=seed))


def folds(task: str, mode: str, y, groups, times, seed: int) -> list:
    """(train rows, held-out rows) per fold. Time: whole time steps, always training on the past."""
    rows = np.arange(len(y))
    if mode == "time":
        steps = np.sort(pd.unique(times))
        if len(steps) < 3:
            sys.exit(f"train holds {len(steps)} time steps; forward-in-time CV needs 3 or more")
        cv = cutter(task, mode, seed, len(steps))
        return [(rows[np.isin(times, steps[a])], rows[np.isin(times, steps[b])]) for a, b in cv.split(steps)]
    return list(cutter(task, mode, seed).split(rows, y, groups))


def rungs(task: str, numeric: list, categorical: list, seed: int) -> dict:
    onehot = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10)
    linear = ColumnTransformer([("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                                      StandardScaler()), numeric),
                                ("cat", onehot, categorical)])
    trees = ColumnTransformer([("num", "passthrough", numeric),
                              ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                               categorical)])
    cats = [False] * len(numeric) + [True] * len(categorical)
    if task == "regression":
        return {"dummy": DummyRegressor(),
                "linear": make_pipeline(linear, Ridge()),
                "gbdt": make_pipeline(trees, HistGradientBoostingRegressor(categorical_features=cats,
                                                                           random_state=seed))}
    return {"dummy": DummyClassifier(strategy="prior"),
            "linear": make_pipeline(linear, LogisticRegression(max_iter=2000)),
            "gbdt": make_pipeline(trees, HistGradientBoostingClassifier(categorical_features=cats,
                                                                        random_state=seed))}


def categories(df: pd.DataFrame, numeric: list, categorical: list) -> pd.DataFrame:
    """Feature columns, with categories as plain strings and missing as a category of its own: a per-row
    rewrite that learns nothing from other rows (pandas 3 string columns trip the encoders' NaN checks)."""
    out = df[numeric + categorical].copy()
    for c in categorical:
        out[c] = df[c].astype(object).where(df[c].notna(), "(missing)").map(str).astype(object)
    return out


def predict(model, X, task: str, positive):
    if task == "binary":
        return model.predict_proba(X)[:, list(model.classes_).index(positive)]
    return model.predict(X)


def label(v) -> str:
    """A class as the split file writes it: true, not pandas' True."""
    return str(v).lower() if isinstance(v, (bool, np.bool_)) else str(v)


def setup(train: pd.DataFrame):
    """The brief's task, the target, the feature columns and the positive class, for these training rows."""
    brief = json.loads((WS / "00-start" / "brief.json").read_text(encoding="utf-8"))
    roles = {}
    for d in json.loads((WS / "01-audit" / "decisions.json").read_text(encoding="utf-8")).values():
        for col, e in d["columns"].items():
            roles.setdefault(col, e.get("role"))
    task = brief["task"]
    target = next(c for c in train.columns if roles.get(c) == "target")
    if train[target].isna().any():
        sys.exit(f"{int(train[target].isna().sum())} train rows have no {target}: drop or fill them in novibes-clean")

    used = [c for c in train.columns if roles.get(c) not in ("target", "id", "group", "time", "drop")
            and train[c].notna().any()]
    numeric = [c for c in used if pd.api.types.is_numeric_dtype(train[c])]
    categorical = [c for c in used if c not in numeric and train[c].nunique() <= MAX_LEVELS]
    skipped = [c for c in train.columns if roles.get(c) not in ("target", "id", "group", "time", "drop")
               and c not in numeric + categorical]  # empty, free text or ID-like: not features here

    y = train[target]
    positive = None
    if task == "binary":
        classes = sorted(y.unique(), key=str)
        if len(classes) != 2:
            sys.exit(f"a binary task needs two {target} values, train has {len(classes)}")
        named = [c for c in classes if str(c).lower() in ("1", "1.0", "true", "yes")]
        positive = named[0] if named else y.value_counts().idxmin()
    return task, target, y, numeric, categorical, skipped, positive


def fit_predict(train_path: str, score_path: str, out_path: str, rung: str, positive=None, seeds=SEEDS) -> None:
    """The adapter novibes-verdict calls: the ladder's rung, fitted on TRAIN, predicting SCORE. The prediction
    is the mean over the seeds (the most common class, multiclass). novibes-iterate passes one seed at a time."""
    train, rows = read(Path(train_path)), read(Path(score_path))
    task, target, y, numeric, categorical, _, own = setup(train)
    own = next((c for c in y.unique() if label(c) == positive), own)  # verdict names the class cv_report used
    X, Xs = categories(train, numeric, categorical), categories(rows, numeric, categorical)
    preds = [predict(clone(rungs(task, numeric, categorical, seed)[rung]).fit(X, y), Xs, task, own) for seed in seeds]
    pred = pd.DataFrame(preds).mode().iloc[0] if task == "multiclass" else np.mean(preds, axis=0)
    pd.DataFrame({"row": range(len(Xs)), "pred": pred}).to_csv(out_path, index=False)


def main() -> None:
    files = split_files()
    split = json.loads((WS / "04-split" / "split.json").read_text(encoding="utf-8"))
    train = read(files["train"])
    valid = read(files["valid"]) if "valid" in files else train.iloc[:0]
    task, target, y, numeric, categorical, skipped, positive = setup(train)
    mode, groups, times = split["mode"], None, None
    if mode == "group":  # shortcut: the first entity column only; split joined all of them into one entity
        g = train[split["group"][0]]
        groups = g.astype(str).where(g.notna(), "row" + train.index.astype(str))
    if mode == "time":
        t = train[split["time_column"]]
        times = (t if pd.api.types.is_numeric_dtype(t) else pd.to_datetime(t)).to_numpy()
    X, Xv = categories(train, numeric, categorical), categories(valid, numeric, categorical)

    oof, held = [], []
    for seed in SEEDS:
        cuts = folds(task, mode, y, groups, times, seed)
        for name, model in rungs(task, numeric, categorical, seed).items():
            for fold, (tr, te) in enumerate(cuts):
                m = clone(model).fit(X.iloc[tr], y.iloc[tr])
                oof += [(r, name, seed, fold, p) for r, p in zip(te, predict(m, X.iloc[te], task, positive))]
            if len(Xv):
                m = clone(model).fit(X, y)
                held += [(r, name, seed, p) for r, p in enumerate(predict(m, Xv, task, positive))]
        print(f"seed {seed} done", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(oof, columns=["row", "rung", "seed", "fold", "pred"]).to_csv(OUT / "oof.csv", index=False)
    pd.DataFrame(held, columns=["row", "rung", "seed", "pred"]).to_csv(OUT / "valid_pred.csv", index=False)
    (OUT / "ladder.json").write_text(json.dumps({
        "task": task, "target": target, "cv": mode, "positive": None if positive is None else label(positive),
        "folds": FOLDS, "seeds": SEEDS, "rungs": list(rungs(task, numeric, categorical, 0)),
        "features": {"numeric": numeric, "categorical": categorical}, "skipped": skipped,
        "versions": {"python": sys.version.split()[0], "scikit-learn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__}}, indent=1), encoding="utf-8")
    print(f"wrote {OUT.as_posix()}/oof.csv, valid_pred.csv and ladder.json; next: cv_report.py")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="novibes ladder; --fit-predict is the adapter novibes-verdict calls")
    ap.add_argument("--fit-predict", nargs=3, metavar=("TRAIN", "SCORE", "OUT"))
    ap.add_argument("--rung", help="with --fit-predict: dummy, linear or gbdt")
    ap.add_argument("--positive", help="with --fit-predict: the positive class, as cv_report recorded it")
    ap.add_argument("--seed", type=int, help="with --fit-predict: this one seed instead of all (novibes-iterate)")
    args = ap.parse_args()
    if args.fit_predict and not args.rung:
        ap.error("--fit-predict needs --rung")
    if args.fit_predict:
        fit_predict(*args.fit_predict, args.rung, args.positive, SEEDS if args.seed is None else [args.seed])
    else:
        main()
