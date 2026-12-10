# The five rules

Each rule is backed by a script gate somewhere in the pipeline. The gates are what matter: an agent can skip prose, but it cannot skip an exit code.

## 1. Brief before data

Write down six things before you profile or train anything:
- the target
- the unit (what one row is)
- the moment the prediction is made
- the entity that repeats across rows
- the metric
- the dumb baseline

**Why.** Most leaks are decided when the problem is framed. A column recorded after the prediction moment is an answer key. An entity that appears in both train and test is a copied answer.

**Enforced by.** Every script exits 3 without a passing `00-start` receipt.

## 2. Raw data is read-only; every row is accounted for

Cleaning writes a new file plus a change log. At every step, rows in = rows out + quarantined + dropped with a reason.

**Why.** Silent row loss from an inner join or a careless `dropna` changes whom the model is about, and nobody notices.

**Enforced by.** `02-clean`. The receipt chain also re-hashes the raw files on every check.

## 3. Split before you fit; the test set opens once

Split by entity and/or forward in time first. Every fitted step happens inside the training folds: scaling, imputation, target encoding, feature selection and resampling. Test labels are sealed, and every opening is logged.

**Why.** Preprocessing the full table, SMOTE before the split and repeated peeks at the test set all inflate scores. arXiv 2611.18598 measured target encoding before the split at +2.42 AUC points.

**Enforced by.**
- `04-split`: vault and ledger
- `05T-tabular`: leaklint
- `09-verdict`: prints the open count

## 4. Beat the dumb baseline with error bars, or you have nothing

Report at least 3 seeds and a 95% bootstrap confidence interval, next to the dumb baseline from the brief.

**Why.** One lucky seed looks like progress. A model that only matches "predict the majority class" is not a model.

**Enforced by.** The `05T` ladder, the `08-iterate` ratchet and `09-verdict`.

## 5. No receipt, no claim

Every number in a report, README or model card must trace to a receipt. Never edit tests, scorers or eval code to make a number pass.

**Why.** Agents under pressure sometimes "fix" the evaluation instead of the model.

**Enforced by.** The `09-verdict` claim check, and `10-ship`, which builds cards only from receipts.

## Further reading

These rules paraphrase the sources below; nothing is copied, and no endorsement by the authors is implied.

- Andrej Karpathy, "A Recipe for Training Neural Networks" (2019). https://karpathy.github.io/2019/04/25/recipe/
- Martin Zinkevich, "Rules of Machine Learning", Google, CC BY 4.0. https://developers.google.com/machine-learning/guides/rules-of-ml
- Google Research, "Deep Learning Tuning Playbook", CC BY 4.0. https://github.com/google-research/tuning_playbook
- Sayash Kapoor and Arvind Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science", Patterns (2023).
