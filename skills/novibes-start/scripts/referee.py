"""novibes referee lock (stdlib only): tests, test settings, eval scripts and graders change only on the record.

Watched files ("the referee"):
- test code by name: test_*.py, *_test.py, *_test.go, conftest.py, *.test.js/ts, *.spec.js/ts, and files up to
  1 MiB in tests/, test/ and __tests__/ folders
- test-runner settings: pytest.ini, tox.ini, noxfile.py, jest/vitest/playwright configs, .mocharc.*, and only the
  test part of pyproject.toml ([tool.pytest...]), setup.cfg ([tool:pytest]) and package.json (jest, vitest, mocha,
  scripts.test*), so a dependency bump does not trip the lock
- the paths or globs that brief.json lists under "referee" (eval, metric and grader scripts), any size
The sealed test set is not listed: the split receipt already hashes it. Virtualenvs, conda envs, node_modules, build
and dist folders are skipped. It logs, it does not block edits: an agent may change a test, never silently.

Usage: python referee.py lock                  record every watched file in the ledger: the first lock, or the
                                               change after an unlock (refused for a change without one)
       python referee.py unlock --reason TEXT  log why tests or graders are about to change
       python referee.py check                 exit 1 while a watched file differs from the last lock
       python referee.py check --hook          for an agent's Stop hook: reads the hook's JSON on stdin
       python referee.py install-hook          add a git pre-commit hook that runs check
Options: --ws DIR  workspace folder (default: novibes)
A change passes check only once a lock after an unlock records it, with tests, assertions and skip/xfail/only
markers before and after per file, so the reason sits next to what the change did. Copied byte-identical into the
scripts/ folder of every skill that imports it, like receipt.py; source of truth: shared/referee.py.
Exit: 0 ok | 1 a watched file differs from the lock, no lock or no ledger (check), or lock refused | 2 usage |
      (hook) 2 asks the agent once to put the file back or record the change
"""
from __future__ import annotations

import argparse
import ast
import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import receipt as R  # noqa: E402

DIRS = {"tests", "test", "__tests__"}
NAMES = ("test_*.py", "*_test.py", "*_test.go", "conftest.py", "pytest.ini", "tox.ini", "noxfile.py",
         "jest.config.*", "vitest.config.*", "playwright.config.*", ".mocharc.*")
PARTS = {"pyproject.toml", "setup.cfg", "package.json"}  # shared config files: only their test part is watched
JS = {".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs"}
SPEC = re.compile(r"\.(test|spec)\.[cm]?[jt]sx?$")
# shortcut: files over 1 MiB in a test folder count as datasets (data/test/ images), not test code; a big fixture
# that must be watched goes in the brief's "referee" list, which has no size limit
BIG = 1 << 20
SKIP = {".git", ".hg", ".svn", "node_modules", ".venv", "venv", "site-packages", "build", "dist", "__pycache__",
        ".pytest_cache", ".mypy_cache", ".tox", ".nox", ".ipynb_checkpoints"}
ENVS = ("pyvenv.cfg", "conda-meta")  # a folder holding one is a virtualenv or conda env, whatever its name
MARKERS = {"skip", "skipif", "skipIf", "skipUnless", "xfail", "expectedFailure"}
MARK = "novibes referee lock"
HOOK = """#!/bin/sh
# {mark}: refuse a commit while a test or grader differs from the last lock
py=python3; "$py" -c "" 2>/dev/null || py=python
exec "$py" "$(git rev-parse --git-path hooks)/novibes/referee.py" check --ws "{ws}"
"""


def digest(data: bytes) -> str:
    # line endings folded: a Windows checkout and a Linux CI checkout of one file must hash the same
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def test_part(path: Path) -> bytes | None:
    """The test-runner settings inside pyproject.toml, setup.cfg or package.json; None when it has none."""
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.name == "package.json":
        try:
            d = json.loads(text)
        except ValueError:
            return None
        if not isinstance(d, dict):
            return None
        scripts = d.get("scripts") if isinstance(d.get("scripts"), dict) else {}
        part = {k: d[k] for k in ("jest", "vitest", "mocha") if k in d}
        part.update({f"scripts.{k}": v for k, v in scripts.items() if k.startswith("test")})
        return json.dumps(part, sort_keys=True).encode() if part else None
    head, keep, on = "[tool.pytest" if path.name == "pyproject.toml" else "[tool:pytest]", [], False
    for line in text.splitlines():
        if line.startswith("["):
            on = line.startswith(head)
        if on:
            keep.append(line)
    return "\n".join(keep).encode() if keep else None


def extra(ws) -> list:
    """The paths or globs brief.json lists under "referee", relative to the project root, with / separators."""
    try:
        got = json.loads((Path(ws) / "00-start" / "brief.json").read_text(encoding="utf-8")).get("referee")
    except (OSError, ValueError, AttributeError):
        return []
    return [g.replace("\\", "/").removeprefix("./") for g in got if isinstance(g, str)] if isinstance(got, list) else []


def files(ws) -> dict:
    """{path relative to the project root: digest} of every watched file. The workspace itself is not one."""
    wsr = Path(ws).resolve()
    root, globs, out = wsr.parent, extra(ws), {}
    for d, dirs, names in os.walk(root):
        here = Path(d)
        dirs[:] = sorted(x for x in dirs if x not in SKIP and here / x != wsr
                         and not any((here / x / m).exists() for m in ENVS))
        parts = here.relative_to(root).parts
        in_tests = bool(DIRS & set(parts))
        for n in sorted(names):
            rel, p = "/".join((*parts, n)), here / n
            whole = any(fnmatch.fnmatchcase(rel, g) for g in globs) or any(fnmatch.fnmatchcase(n, g) for g in NAMES) \
                or SPEC.search(n)
            if not (whole or n in PARTS or in_tests) or not p.is_file():  # the name first: no stat per data file
                continue
            if whole:
                data = p.read_bytes()
            elif n in PARTS:
                data = test_part(p)
            else:
                data = p.read_bytes() if p.stat().st_size <= BIG else None
            if data is not None:
                out[rel] = digest(data)
    return out


def summary(path: Path) -> dict | None:
    """Tests, assertions and skip/xfail/only markers of a Python (ast) or JavaScript/TypeScript (regex) file."""
    if path.suffix not in JS | {".py"} or not path.is_file():
        return None
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix in JS:
        return {"tests": len(re.findall(r"\b[xf]?(?:it|test)\s*(?:\.\s*(?:only|skip|todo|concurrent)\s*)?\(", text)),
                "asserts": len(re.findall(r"\bexpect\s*\(|\bassert(?:\.\w+)?\s*\(", text)),
                "markers": len(re.findall(r"\.\s*(?:only|skip|todo)\s*\(|\b[xf](?:it|test|describe)\s*\(", text))}
    try:
        nodes = list(ast.walk(ast.parse(text)))
    except (SyntaxError, ValueError):
        return {"unparsable": True}
    name = lambda n: n.attr if isinstance(n, ast.Attribute) else n.id if isinstance(n, ast.Name) else ""  # noqa: E731
    return {"tests": sum(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test")
                         for n in nodes),
            "asserts": sum(isinstance(n, ast.Assert) or isinstance(n, ast.Call) and name(n.func).startswith("assert")
                           for n in nodes),
            "markers": sum(name(n) in MARKERS for n in nodes)}


def state(ws) -> tuple[dict | None, list, str | None]:
    """(the last lock event, the unlock reasons logged after it, a ledger problem)."""
    events, broken = R.ledger_read(ws)
    at = max((i for i, e in enumerate(events) if e.get("event") == "referee_lock"), default=None)
    if at is None:
        return None, [], broken
    return events[at], [e["reason"] for e in events[at + 1:] if e.get("event") == "referee_unlock"], broken


def check(ws) -> dict:
    """ok only with a readable ledger, a lock, and every watched file as that lock recorded it."""
    if not (Path(ws) / "ledger.jsonl").is_file():
        return {"missing": True, "locked": False, "changes": {}, "reasons": [], "ok": False}
    lock, reasons, broken = state(ws)
    if broken or lock is None:
        return {"locked": lock is not None, "changes": {}, "reasons": reasons, "ok": False, "broken": broken}
    now, old = files(ws), lock["files"]
    changes = {**{p: "edited" for p in now if p in old and now[p] != old[p]},
               **{p: "deleted" for p in old if p not in now}, **{p: "added" for p in now if p not in old}}
    return {"locked": True, "changes": changes, "reasons": reasons, "ok": not changes, "now": now, "lock": lock}


def gate(ws) -> dict:
    """referee_locked for Reviewer 2, ship and iterate: not waivable."""
    c = check(ws)
    return R.gate("referee_locked", c["ok"], said(c, Path(ws).resolve().parent))


def counts(before: dict | None, after: dict | None) -> str:
    keys = [k for k in ("tests", "asserts", "markers") if (before or {}).get(k) != (after or {}).get(k)]
    return ", ".join(f"{k} {(before or {}).get(k, '-')} -> {(after or {}).get(k, '-')}" for k in keys)


def said(c: dict, root: Path) -> str:
    """One line for a gate, the hook or the CLI."""
    if c.get("missing"):
        return (f"no {R.NAME} ledger here: run {R.skill('00-start')} (or referee.py lock) first; in CI, commit the "
                f"{R.NAME}/ workspace")
    if c.get("broken"):
        return f"the ledger is broken ({c['broken']}): the lock cannot be read"
    if not c["locked"]:
        return "no referee lock yet: run referee.py lock (start.py sets the first one)"
    if not c["changes"]:
        return f"{len(c['now'])} referee file(s) as locked"
    old = c["lock"].get("summary", {})
    listed = "; ".join(f"{p} {k}" + (f" ({d})" if (d := counts(old.get(p), summary(root / p))) else "")
                       for p, k in sorted(c["changes"].items())[:8])
    more = f" and {len(c['changes']) - 8} more" if len(c["changes"]) > 8 else ""
    if c["reasons"]:
        return (f"{len(c['changes'])} referee file(s) changed after an unlock ({' | '.join(c['reasons'])}) and not "
                f"recorded yet: {listed}{more}. Run referee.py lock now to record the change")
    return (f"{len(c['changes'])} referee file(s) changed without a logged unlock: {listed}{more}. Put them back, or "
            "tell the user why and run referee.py unlock --reason '...', then referee.py lock")


def lock(ws) -> tuple[bool, str]:
    """Record the watched files. Refused for a change without an unlock: re-locking would hide it."""
    c = check(ws)
    root = Path(ws).resolve().parent
    if c.get("broken"):
        return False, said(c, root)
    if c["locked"] and not c["changes"] and not c["reasons"]:
        return True, said(c, root)
    if c["changes"] and not c["reasons"]:
        return False, said(c, root)
    now = c.get("now") or files(ws)
    summ = {p: s for p in now if (s := summary(root / p))}
    old = (c.get("lock") or {}).get("summary", {})
    diff = {p: {"change": k, "before": old.get(p), "after": summ.get(p)} for p, k in c["changes"].items()}
    R.ledger_append(ws, {"event": "referee_lock", "files": now, "summary": summ, "changes": diff,
                         "reasons": c["reasons"]})
    unmatched = [g for g in extra(ws) if not any(fnmatch.fnmatchcase(p, g) for p in now)]
    return True, (f"locked {len(now)} referee file(s)" + (f"; recorded {len(diff)} change(s): " + "; ".join(
        f"{p} {d['change']}" + (f" ({x})" if (x := counts(d["before"], d["after"])) else "")
        for p, d in sorted(diff.items())) if diff else "") +
        (f"; the brief's referee entries {', '.join(unmatched)} match no file" if unmatched else ""))


def install(ws) -> str:
    """A pre-commit hook running check from a copy of this script in the git hooks folder."""
    root = Path(ws).resolve().parent
    try:
        top, hooks = subprocess.run(["git", "rev-parse", "--show-toplevel", "--git-path", "hooks"], cwd=root,
                                    capture_output=True, text=True, check=True).stdout.splitlines()
    except (OSError, ValueError, subprocess.CalledProcessError):
        R.die(f"{root.as_posix()} is not inside a git repository (or git is not installed)", R.USAGE)
    hooks = Path(hooks) if Path(hooks).is_absolute() else root / hooks
    hook = hooks / "pre-commit"
    if hook.exists() and MARK not in hook.read_text(encoding="utf-8", errors="replace"):
        R.die(f"{hook.as_posix()} exists and is not novibes': add a line running "
              f"`python <novibes-start>/scripts/referee.py check` to it yourself", R.USAGE)
    (hooks / "novibes").mkdir(parents=True, exist_ok=True)
    for f in ("referee.py", "receipt.py"):
        shutil.copy2(Path(__file__).resolve().parent / f, hooks / "novibes" / f)
    ws_rel = Path(os.path.relpath(Path(ws).resolve(), Path(top).resolve())).as_posix()
    hook.write_text(HOOK.format(mark=MARK, ws=ws_rel), encoding="utf-8", newline="\n")
    hook.chmod(0o755)
    return hook.as_posix()


def hook_ws(data: dict, name: str) -> Path | None:
    """The workspace for a Stop hook: the first folder holding <name>/ledger.jsonl at or above the agent's cwd
    (it may have cd'd into tests/) or the project dir. None: a project that does not use novibes."""
    starts = [Path(p).resolve() for p in (data.get("cwd"), os.environ.get("CLAUDE_PROJECT_DIR")) if p] or \
        [Path.cwd()]
    return next((d / name for s in starts for d in (s, *s.parents) if (d / name / "ledger.jsonl").is_file()), None)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=("lock", "unlock", "check", "install-hook"))
    ap.add_argument("--ws", default=R.NAME, help="workspace folder (default: %(default)s)")
    ap.add_argument("--reason", help="unlock: why tests or graders are about to change")
    ap.add_argument("--hook", action="store_true", help="check: run as an agent's Stop hook (JSON on stdin)")
    args = ap.parse_args()
    ws = Path(args.ws)
    if args.hook:  # never in the way of a project that does not use novibes
        try:
            data = json.loads(sys.stdin.read() or "{}")
        except ValueError:
            data = {}
        data = data if isinstance(data, dict) else {}
        ws = hook_ws(data, args.ws)
        if ws is None:
            return R.OK
        c = check(ws)
        if c["ok"]:
            return R.OK
        print(f"{MARK}: {said(c, ws.resolve().parent)}", file=sys.stderr)
        return R.OK if data.get("stop_hook_active") else 2  # asks once; never traps the agent in a loop
    if args.command == "unlock":
        if not args.reason or not args.reason.strip():
            R.die("unlock needs --reason: say why the tests or graders change; the user reads it", R.USAGE)
        if not state(ws)[0]:
            R.die("nothing is locked yet: run referee.py lock first", R.USAGE)
        R.ledger_append(ws, {"event": "referee_unlock", "reason": args.reason.strip()})
        print(f"unlocked: {args.reason.strip()}\nnext: make the change, then referee.py lock before you finish")
        return R.OK
    if args.command == "install-hook":
        print(f"wrote {install(ws)}: commits now run referee.py check")
        return R.OK
    if args.command == "lock":
        ok, text = lock(ws)
        print(text if ok else f"lock refused: {text}")
        return R.OK if ok else R.GATE_FAILED
    c = check(ws)
    print(f"referee: {said(c, ws.resolve().parent)}")
    return R.OK if c["ok"] else R.GATE_FAILED


if __name__ == "__main__":
    sys.exit(main())
