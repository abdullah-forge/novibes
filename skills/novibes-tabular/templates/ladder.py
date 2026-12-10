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

Export, for novibes-ship after a SHIP verdict (needs skops):
  python ladder.py --export novibes/10-ship
saves the rung cv_report chose, fitted on all of train with every seed as the verdict refit it, to model.skops,
and model.json next to it: columns, classes, the frozen calibrator and threshold, the types a reader must trust.
  python ladder.py --predict novibes/10-ship SCORE OUT
loads that export (trusting only classes from scikit-learn, numpy and scipy, plus functools.partial and
sklearn's check_array, which gradient boosting needs; never another function) and writes OUT as row,pred and, for a
binary task, calibrated (the frozen calibrator applied) and act (calibrated >= the frozen threshold).

Edit it freely (features, models, more rungs), but keep every fitted step inside the Pipeline and keep the
output format: cv_report lints this file and recomputes every number from these outputs.
Verified on 2026-12-05: Python 3.12, scikit-learn 1.9.1, pandas 3.1.2, numpy 2.5.4.
"""
import argparse
import hashlib
import importlib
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
EPS = 1e-6  # as novibes metrics.py clips probabilities before a logit
SAFE = ("sklearn.", "numpy.", "scipy.")  # a loader trusts only classes from these: never a function, never builtins
# ...and exactly these, which a gbdt rung's skops file names (skops 0.16, scikit-learn 1.9). A partial wraps a
# function that skops lists on its own, so partial(exec) is still refused for exec.
TRUSTED = {"functools.partial", "sklearn.utils.validation.check_array"}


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


def vote(preds, task: str):
    """One prediction per row from the seeds: the mean, or for multiclass the most common class (object dtype, so
    a tie's NaN row cannot turn labels 0, 1, 2 into 0.0, 1.0, 2.0)."""
    return pd.DataFrame(preds, dtype=object).mode().iloc[0] if task == "multiclass" else np.mean(preds, axis=0)


def safe_class(name: str) -> bool:
    """A type name a loader may trust: one of TRUSTED, or a class (not a function such as builtins.exec or
    numpy.testing.runstring) defined in scikit-learn, numpy or scipy."""
    module, _, attr = name.rpartition(".")
    if name in TRUSTED:
        return True
    if not name.startswith(SAFE):
        return False
    try:
        return isinstance(getattr(importlib.import_module(module), attr, None), type)
    except ImportError:  # shortcut: a nested class (Outer.Inner) is refused too; trust it by hand if one appears
        return False


def fit_predict(train_path: str, score_path: str, out_path: str, rung: str, positive=None, seeds=SEEDS) -> None:
    """The adapter novibes-verdict calls: the ladder's rung, fitted on TRAIN, predicting SCORE. The prediction
    is the mean over the seeds (the most common class, multiclass). novibes-iterate passes one seed at a time."""
    train, rows = read(Path(train_path)), read(Path(score_path))
    task, target, y, numeric, categorical, _, own = setup(train)
    own = next((c for c in y.unique() if label(c) == positive), own)  # verdict names the class cv_report used
    X, Xs = categories(train, numeric, categorical), categories(rows, numeric, categorical)
    preds = [predict(clone(rungs(task, numeric, categorical, seed)[rung]).fit(X, y), Xs, task, own) for seed in seeds]
    pd.DataFrame({"row": range(len(Xs)), "pred": vote(preds, task)}).to_csv(out_path, index=False)


def calibrate(cal: dict | None, p):
    """The frozen calibrator from calibration.json, as novibes metrics.calibrated applies it."""
    p = np.asarray(p, dtype=float)
    if not cal or cal.get("method") not in ("platt", "isotonic"):
        return p
    if cal["method"] == "platt":
        q = np.clip(p, EPS, 1 - EPS)
        return 1 / (1 + np.exp(-(cal["a"] * np.log(q / (1 - q)) + cal["b"])))
    up, val = np.asarray(cal["upper"]), np.asarray(cal["value"])
    return val[np.minimum(np.searchsorted(up, p, side="left"), len(val) - 1)]


def export(out_dir: str) -> None:
    """The approved model as files: the chosen rung on all of train, every seed, plus what serving needs."""
    import skops.io as sio
    files = split_files()
    train = read(files["train"])
    cv = json.loads((OUT / "cv_report.json").read_text(encoding="utf-8"))
    task, target, y, numeric, categorical, _, own = setup(train)
    own = next((c for c in y.unique() if label(c) == cv.get("positive")), own)
    X = categories(train, numeric, categorical)
    models = [clone(rungs(task, numeric, categorical, seed)[cv["chosen"]]).fit(X, y) for seed in SEEDS]
    cal = json.loads((WS / "06T-calibrate" / "calibration.json").read_text(encoding="utf-8")) \
        if task == "binary" else {}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sio.dump({"models": models}, out / "model.skops")
    trust = sio.get_untrusted_types(file=out / "model.skops")
    if any(not safe_class(t) for t in trust):
        sys.exit(f"the export asks to trust {[t for t in trust if not safe_class(t)]}: keep functions and custom "
                 "classes out of the saved model")
    meta = {"format": "skops", "file": "model.skops", "task": task, "target": target, "rung": cv["chosen"],
            "positive": None if own is None else label(own), "numeric": numeric, "categorical": categorical,
            "classes": None if task == "regression" else [label(c) for c in models[0].classes_],
            "seeds": SEEDS, "calibration": cal.get("calibration"),
            "threshold": (cal.get("threshold") or {}).get("threshold"),
            "untrusted_types": trust,
            "versions": {"python": sys.version.split()[0], "scikit-learn": sklearn.__version__,
                         "skops": __import__("skops").__version__, "numpy": np.__version__}}
    (out / "model.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"wrote {out.as_posix()}/model.skops and model.json ({cv['chosen']}, {len(SEEDS)} seeds); "
          "next: novibes-ship's tabular.py checks it")


def predict_exported(model_dir: str, score_path: str, out_path: str) -> None:
    """Serving: the export's prediction for SCORE, the mean over its seeds, then the frozen calibrator."""
    import skops.io as sio
    meta = json.loads((Path(model_dir) / "model.json").read_text(encoding="utf-8"))
    path = Path(model_dir) / meta["file"]
    trust = sio.get_untrusted_types(file=path)
    if any(not safe_class(t) for t in trust):
        sys.exit(f"{path} asks to trust {[t for t in trust if not safe_class(t)]}: only classes from scikit-learn, "
                 "numpy and scipy are trusted (a function or another module can run code); refused")
    models = sio.load(path, trusted=trust)["models"]
    X = categories(read(Path(score_path)), meta["numeric"], meta["categorical"])
    task = meta["task"]
    own = next((c for c in models[0].classes_ if label(c) == meta["positive"]), None) if task == "binary" else None
    preds = [predict(m, X, task, own) for m in models]
    out = pd.DataFrame({"row": range(len(X)), "pred": vote(preds, task)})
    if task == "binary":
        out["calibrated"] = calibrate(meta["calibration"], out["pred"])
        out["act"] = out["calibrated"] >= meta["threshold"] if meta["threshold"] is not None else False
    out.to_csv(out_path, index=False)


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
    ap.add_argument("--export", metavar="DIR", help="save the approved model for novibes-ship (needs skops)")
    ap.add_argument("--predict", nargs=3, metavar=("DIR", "SCORE", "OUT"), help="predict with an export")
    args = ap.parse_args()
    if args.fit_predict and not args.rung:
        ap.error("--fit-predict needs --rung")
    if args.export:
        export(args.export)
    elif args.predict:
        predict_exported(*args.predict)
    elif args.fit_predict:
        fit_predict(*args.fit_predict, args.rung, args.positive, SEEDS if args.seed is None else [args.seed])
    else:
        main()
