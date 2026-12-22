# Changelog

## 0.9.0 (unreleased)

All 13 skills are built. The release candidate for v1.0 follows once the runs under "Not run yet" have passed.

Added:
- `novibes-verdict`: `notebook.py`, Reviewer 2 on a notebook or script alone. It runs nothing and needs no workspace, and reports leaklint's findings, cells run out of order or skipped, and test rows scored by more than one model or inside a loop.
- `novibes-verdict`: `badge.svg` and `card.svg` next to VERDICT.md, hashed in the verdict receipt.
- `novibes-ship`: `tabular.py`, export checks for tabular models. The export's valid predictions, score, calibrated probabilities and decisions must match the approved model, and loading it may trust only classes from scikit-learn, numpy and scipy, plus `functools.partial` and scikit-learn's `check_array` (gradient boosting needs them), never another function. Checked with skops 0.16 on every rung. It writes a MODEL_CARD.md from the receipts. The ladder template got `--export` (skops) and `--predict`.
- `evals/`: `claude plugin eval` cases. Each skill has one trigger case, three requests outside the pack must trigger no skill, and one behavior case covers a test set used to pick a model. `tools/check.py` checks their format.
- `README.zh-CN.md`.
- CI runs `claude plugin validate --strict` (Claude Code 2.1.341); the plugin manifests name an author.
- Referee lock (`shared/referee.py`). Tests, test-runner settings and listed grader scripts are hashed into the ledger. A change needs a logged unlock and a lock. It is checked by the Stop hook, a git pre-commit hook and the GitHub Action (`action.yml`), and Reviewer 2 keeps the test set sealed while a change stands.
- `novibes-iterate`: one change per try. A change is kept only when its paired interval over seed pairs clears the noise floor and its shuffled-label run falls to chance. Every try is counted from the ledger.
- `RULES.md` (the rules without the pack) and `INSTALL.md`.

Changed:
- `README.md` and `README.zh-CN.md`: the opening is about receipts and Reviewer 2. It no longer says an agent's score is often wrong: in our first pilot, Claude Code without novibes inflated 0 of 48 runs ([issue 5](https://github.com/abdullah-forge/novibes/issues/5)).
- `novibes-start` and `RULES.md`: what to do when nobody can answer (`claude -p`, CI, a scheduled job). Answer from the task's own files and quote the line; if they are silent, take the reading that cannot flatter the estimate; never waive a gate to get past it; end with a list of the decisions. The skill has one default per stage that asks the user: start, audit, clean, scrub, split, verdict. Checked by hand on a task with copied rows (`scrub --drop-exact`, then `split` passes `no_exact_twins`); not yet run with a model.

Fixed:
- `novibes-verdict` could say SHIP to a leaked model. A column that carries the score needed one answer, "is it known at the prediction moment?", and a vendor score fitted on these same rows gets an honest yes. In a replay the sealed test said 0.88 and new rows 0.56. A new gate, `column_never_saw_outcomes`, asks whether the column was made from these rows' outcomes and needs its own waiver. `novibes-audit` asks the same about a suspect.
- `README.md`, `README.zh-CN.md` and `INSTALL.md` said that asking for a model starts novibes. It does not: with the plugin installed and a plain request, Haiku 5.5, Sonnet 5.6 and Opus 5.6 used no novibes skill in 31 of 31 runs. They now say to ask for it by name, which started `novibes-start` in 10 of 10 short runs with Sonnet and Opus.

## 0.1.0

The first 12 skills, from `novibes-start` to `novibes-ship` (fine-tunes): receipts and a chained ledger, audit, clean, scrub, a leak-free split with a sealed test set, the tabular ladder with leaklint and calibration, SFT data, the fine-tune plan and run, and Reviewer 2 for tabular models and fine-tunes. Not tagged.

## Not run yet

- One fine-tune end to end on a free Colab T4 (`train.py` has never been executed).
- `claude plugin eval .` (real model calls on the owner's account).
- Adding the marketplace from GitHub (the install is tested from a local clone).
