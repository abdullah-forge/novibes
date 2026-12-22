## What and why

<!-- One or two sentences. If it fixes an issue: Fixes #<number> -->

## Checks

- [ ] `python tools/check.py` passes
- [ ] `python tests/selftest.py` passes
- [ ] A new or changed gate has a planted-defect test that fails without this change
- [ ] Shared code changed only in `shared/`, then copied with `python tools/check.py --fix`
- [ ] Gate scripts still use only the standard library: no network, no pickle, no shell
- [ ] SKILL.md, README and CHANGELOG.md say what changed for users, if anything did
