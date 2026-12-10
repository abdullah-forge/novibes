# novibes

**No vibes. Just receipts.** Agent skills that take raw data to a model you can defend:
- cleaning that accounts for every row
- leak-free splits with a sealed test set
- tabular ML or LLM fine-tuning on the hardware you actually have
- an honest verdict before you ship

Every stage writes a receipt. The next stage checks that receipt before it runs, so the gates hold in any coding agent, not just ones with hooks.

> **Status: under construction (v0.1, milestone M7).** v1.0 with 13 skills is planned for 2027-02-16. Numbers will appear here only after they are measured.

| Stage | Skill | State |
|---|---|---|
| 00 Brief, live hardware probe, routing, status | `novibes-start` | ready |
| 01 Audit raw data, leak suspects | `novibes-audit` | ready |
| 02 Clean with receipts | `novibes-clean` | ready |
| 03 Dedup, PII and secret scrub | `novibes-scrub` | ready |
| 04 Leak-free split, sealed test set | `novibes-split` | ready |
| 05T/06T Baseline ladder, calibration | `novibes-tabular`, `novibes-calibrate` | ready |
| 05L SFT data: chat schema, benchmark overlap, chat template, loss mask | `novibes-sft-data` | ready |
| 06L–07L Fine-tune plan, smoke test and run | `novibes-ft-plan`, `novibes-ft-run` | built, first T4 run pending |
| 08 Honest improvement loop: one change per try, paired interval, noise floor | `novibes-iterate` | ready (tabular) |
| 09 Reviewer 2: attack the number, open the test set once | `novibes-verdict` | ready (tabular); fine-tunes built, first T4 run pending |
| 10 Export, verify, cards from receipts | `novibes-ship` | fine-tunes built, first T4 run pending; tabular planned |

**Referee lock.** Test files (found by name and folder), test-runner settings and the eval or grader scripts you list are hashed into the ledger. Changing one needs a logged reason and a lock that records what the change did. A change made outside that is reported by the Claude Code Stop hook, a git pre-commit hook or the GitHub Action, wherever you set them up, and Reviewer 2 will not open the test set while it stands. Files it does not watch, it cannot report.

**Get started:** [INSTALL.md](INSTALL.md). No install at all: paste [RULES.md](RULES.md) into your `AGENTS.md` or `CLAUDE.md`.

## Development

```bash
python tools/check.py      # manifests, SKILL.md frontmatter, size limits, shared-core copies
python tests/selftest.py   # every gate must refuse its planted defect
```

Gate scripts need only Python 3.10+ (standard library). License: MIT.
