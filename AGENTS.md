# AGENTS.md

This repo is **novibes**, an Agent Skills pack. It takes raw data to a model you can defend: cleaning with receipts, a leak-free split with a sealed test set, tabular ML or LLM fine-tuning, an honest verdict and export. Skills live in `skills/<name>/SKILL.md` and follow the Agent Skills spec.

If a user asked you to train or fine-tune a model, read `skills/novibes-start/SKILL.md` first.

## Working on this repo

- **Language.** Everything in this repo is written in English so anyone can read it: code comments, docstrings, script output, SKILL.md files, references, evals, READMEs and docs. Translations, if ever added, go in separate files and never replace the English text.
- **Dependencies.** Gate scripts in `skills/*/scripts/` use only the Python 3.10+ standard library. Training templates may pin dependencies.
- **Shared core.** `shared/*.py` (receipt, referee, adapter, metrics, leaklint, ...) is the source of truth. Never edit the copies in `skills/*/scripts/`. After changing a shared file, run `python tools/check.py --fix`; it copies each module into every skill that imports it, directly or through another shared module.
- **Entry points.** `hooks/hooks.json` (the Claude Code Stop hook) and `action.yml` (the GitHub Action) call `skills/novibes-start/scripts/referee.py` by path; `tools/check.py` fails if that path breaks.
- **Before every commit**, both must pass:
  - `python tools/check.py` (manifests, frontmatter, size limits, shared copies)
  - `python tests/selftest.py` (every gate refuses its planted defect)
- **New gates.** Every gate needs a planted-defect test in `tests/selftest.py` proving it refuses.
- **Script hygiene.**
  - No network by default.
  - Subprocess calls as argument lists, never through a shell.
  - No pickle.
  - Never write to the user's raw data.
- **Agent-facing files.** No star, vote or follow requests in SKILL.md, references, evals or this file.
