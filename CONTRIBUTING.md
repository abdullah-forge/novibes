# Contributing

This is the working agreement for everyone who changes this repo: collaborators with write access and anyone sending a pull request. [AGENTS.md](AGENTS.md) has the rules for the code itself; they apply to people and coding agents alike.

## Setup

You need Python 3.10 or later and git. The gate scripts use only the standard library, so there is nothing to install.

```bash
git clone https://github.com/abdullah-forge/novibes.git
cd novibes
python tools/check.py
python tests/selftest.py
```

Both must pass on a fresh clone before you change anything. If they do not, open an issue with the output.

## How a change gets to main

Nobody pushes to `main`, the maintainer included. Every change goes through a pull request.

1. Start from an up-to-date main: `git switch main`, `git pull`, then `git switch -c <your-name>/<topic>`, for example `sara/split-time-gap`.
2. Make one change per pull request, small enough to review in one sitting. Two unrelated fixes are two pull requests.
3. Run both checks before every push:
   ```bash
   python tools/check.py
   python tests/selftest.py
   ```
4. Push your branch and open a pull request against `main`. Open it as a draft while it is not ready. Fill in the template.
5. CI runs on Ubuntu, Windows and macOS with Python 3.10 and 3.12. The check named `ci-ok` must be green.
6. The maintainer reviews. Answer or resolve every comment; a new push after an approval needs a new approval.
7. If GitHub says the branch is out of date, press "Update branch" (or merge `main` into it) and let CI run again.
8. Once it is approved and green, the author merges. The branch is deleted after the merge.

## What CI checks

- Every Python file parses on Python 3.10 (a 3.12-only feature in any file fails here).
- `tools/check.py`: manifests, SKILL.md frontmatter, size limits, shared-code copies, eval case format.
- `tests/selftest.py`: every gate refuses its planted defect.
- The referee GitHub Action, on this repo's own tests.

A red check blocks the merge. Fix the cause; do not weaken or skip a test to get green. If a test is wrong, fix it in its own commit and say why in the pull request.

## Rules that catch people out

- **Shared code.** Edit `shared/*.py`, then run `python tools/check.py --fix`. Never edit the copies in `skills/*/scripts/`; check.py fails if they differ.
- **New or changed gates.** Each needs a planted-defect test in `tests/selftest.py` that fails without your change.
- **Gate scripts.** Standard library only, no network, subprocess calls as argument lists, no pickle, never write to the user's raw data.
- **English.** Code, comments, output and docs are in English. A translation is a separate file.
- **Agent-facing files** (SKILL.md, references, evals, AGENTS.md): no requests for stars, votes or follows.

## Commits and pull request titles

Write the subject as `area: what changed`, as in `git log`: `split: refuse a time gap shorter than the horizon`, `docs: ...`, `ci: ...`, `selftest: ...`. Keep it under about 72 characters. The body says why. Give the pull request a title of the same form.

## Never commit

- Data you may not share, including "small samples" of real data. Use made-up rows.
- Secrets: tokens, keys, `.env` files.
- Workspaces (`novibes/` folders), model files, notebooks with outputs from real data.

## Left to the maintainer

Version numbers and releases, `plugin.json` and the marketplace files, `.github/`, `action.yml`, `hooks/`, and dependencies pinned in training templates. Propose a change to these in an issue first.

## Reporting

- A bug or a wrong ruling: an issue with the failing case (the bug template asks for what is needed).
- A security problem: privately, as [SECURITY.md](SECURITY.md) says, never in a public issue.
