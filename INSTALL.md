# Install novibes

Three ways in, from lightest to fullest. Gate scripts need Python 3.10+ and nothing else; training templates list their own pinned packages.

## 1. Rules only (no install)

Paste [`RULES.md`](RULES.md) into your project's `AGENTS.md` or `CLAUDE.md`. Your agent follows the rules; nothing checks them.

## 2. The skills

**Claude Code (plugin).** Inside Claude Code:

```
/plugin marketplace add abdullah-forge/novibes
/plugin install novibes@novibes
```

The plugin brings the 13 skills and a Stop hook (see "Referee lock" below).

**Any agent that reads Agent Skills folders.** Copy the `skills/novibes-*` folders into the folder your agent loads skills from. For Claude Code that is `~/.claude/skills/` (every project) or `.claude/skills/` (one project). Each skill folder works on its own: it carries its own copy of the shared scripts.

Then ask for novibes by name: "Use novibes to train a model on my data." Without the name, the agent will probably do the work without it.

> Tested with Claude Code 2.1.341 from a local clone (`claude plugin marketplace add <folder>`, then the install above): the 13 skills load and the Stop hook reports a silently edited test. Not tested yet: adding the marketplace from GitHub, and installs on agents other than Claude Code. If one fails, please open an issue with the error.

## 3. Referee lock outside the agent

The referee lock records your tests and graders in the project's `novibes/ledger.jsonl` and fails when one differs from the last lock. A change passes only as unlock (with the reason), edit, lock. `start.py` sets the first lock. It runs in three places:

**Claude Code Stop hook.** Comes with the plugin (`hooks/hooks.json`). When the agent finishes a turn in a project that has a novibes ledger (looked for in its working folder and the folders above it), the hook runs `referee.py check` and tells the agent once about a silent change. Projects without a ledger are left alone. The hook runs through bash (Git Bash on Windows) and uses `python3`, or `python` when `python3` is missing or the Windows Store stub.

**Git pre-commit hook.** From the project root:

```bash
python <path-to>/novibes-start/scripts/referee.py install-hook
```

It copies `referee.py` and `receipt.py` into `.git/hooks/novibes/` and writes a `pre-commit` hook that runs the check. It never overwrites a pre-commit hook it did not write; add the check line to yours instead. Rerun it after updating novibes.

**GitHub Action.** Commit the `novibes/` workspace (its ledger and receipts), then in a workflow:

```yaml
steps:
  - uses: actions/checkout@v4
  - uses: abdullah-forge/novibes@<commit-sha>   # pin a commit
    with:
      workspace: novibes                       # the default
```

The job fails while a test or grader differs from the last lock, and when the workspace has no ledger (it was not committed). Commit every referee file: one that exists only on your machine shows as deleted in CI.

**Other agents.** Codex documents a Stop hook with the same contract (exit 2 asks the agent to continue; `stop_hook_active` prevents loops). Point it at `referee.py check --hook`. Not tested here.

## Uninstall

`/plugin uninstall novibes` in Claude Code, or delete the copied skill folders. Delete `.git/hooks/pre-commit` and `.git/hooks/novibes/` to remove the git hook. The `novibes/` workspace in your project is yours: keep it as the record of what was done, or delete it.
