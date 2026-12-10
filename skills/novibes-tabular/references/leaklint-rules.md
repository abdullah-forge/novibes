# leaklint rules

Each rule below shows a leak and the fix. "Before the split" means before rows are divided into the parts that train and the parts that score: `train_test_split`, cross-validation (`cross_val_score`, `GridSearchCV`, a `KFold.split` loop), or scoring on the valid file.

Severity comes from measured effects. Target encoding and supervised feature selection inflate scores the most; scaling and imputation fitted on all rows barely move them, so they only warn. (Source: arXiv 2611.18598, "Not All Data Leakage Is Equal". Target encoding added 2.42 AUC points, feature selection 1.93, duplicates 1.52, scaling and imputation about 0.)

## LK01 fit-before-split (BLOCK)

A model or transformer scores held-out rows it was fitted on.

```python
model.fit(X, y)                                   # sees every row
X_tr, X_te, y_tr, y_te = train_test_split(X, y)
model.score(X_te, y_te)                           # X_te was in the fit
```

Also: fitting on `pd.concat([train, valid])` and then scoring on `valid`.

Fix: split first, fit on the training part, score the held-out part.

## LK02 target-encoding (BLOCK)

Target statistics computed on rows that later reach a split or CV.

```python
df["city_te"] = df.groupby("city")["churned"].transform("mean")
cross_val_score(model, df[features], df["churned"])    # each fold's validation rows helped compute city_te
```

Fix: `make_pipeline(TargetEncoder(), model)`. scikit-learn's `TargetEncoder` cross-fits inside `fit_transform`, and the Pipeline refits it per fold.

## LK03 feature-selection (BLOCK)

Supervised selection fitted before CV.

```python
X = SelectKBest(f_classif, k=20).fit_transform(X, y)
cross_val_score(model, X, y)
```

On pure noise this still scores well, because the selector saw the validation labels. Fix: `make_pipeline(SelectKBest(f_classif, k=20), model)`.

## LK04 resampling (BLOCK)

SMOTE, over- or undersampling before the split. Synthetic rows built from validation rows land in training, and the validation set no longer has the real class balance.

```python
X, y = SMOTE().fit_resample(X, y)
cross_val_score(model, X, y)
```

Fix: `imblearn.pipeline.make_pipeline(SMOTE(), model)`, which resamples inside each training fold only. Or use `class_weight="balanced"`, which is often as good.

## LK05 unsplit-data (BLOCK)

The code names a file that holds test rows: the raw data, `novibes/02-clean/`, `novibes/03-scrub/`, `vault.json` or an unsealed `novibes-test-*` folder.

Fix: read `novibes/04-split/train` and `valid` only. The template reads the exact files the split receipt lists.

## LK06 cv-ignores-groups (BLOCK)

The data has an entity column (a customer, a patient), and the code splits rows with `train_test_split` or CV that is not grouped. The same entity then sits on both sides, and the model is scored on people it has already memorised.

`cross_val_score(model, X, y, cv=5, groups=g)` is not grouped: with `cv=5`, scikit-learn uses `KFold` (`StratifiedKFold` for classifiers) and ignores `groups`.

Fix: `cv=GroupKFold(5)` (or `StratifiedGroupKFold`) with `groups=` the entity column.

## LK07 cv-ignores-time (BLOCK)

The split was by time, and the code shuffles rows or uses folds that mix periods. The model trains on later months and is scored on earlier ones.

Fix: `TimeSeriesSplit` over rows sorted by time (the template splits whole time steps), or score on the valid file, which is the later period.

## LK08 global-preprocessing (WARN)

A scaler, imputer or other transformer fitted on rows that reach a split or CV. Also `fillna(df.mean())` on the whole table. The effect is usually small, so it does not block, but it is free to fix: move the step into the Pipeline.

## When leaklint is wrong

leaklint reads code without running it. It can miss a leak hidden behind a function call or a path built at run time, and it can flag code that only runs in a branch that never executes. If a BLOCK finding is wrong:
1. Show the user the finding and the lines.
2. If they agree, rerun cv_report with `--waive leaklint_clean=REASON`, in their words.

Never rewrite code so that leaklint can no longer follow it.
