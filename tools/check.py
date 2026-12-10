"""Repo checks: plugin manifests, SKILL.md frontmatter (Agent Skills spec), size limits, shared-core copies.

Usage: python tools/check.py          exit 0 = clean, 1 = problems listed
       python tools/check.py --fix    first copy each shared/*.py into every skill whose scripts import it
"""
from __future__ import annotations

import ast
import json
import os
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHARED = ROOT / "shared"
SCHEMA_URL = "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json"
ROOT_KEYS = {"$schema", "name", "version", "description", "author", "homepage", "repository",
             "license", "keywords", "extensions"}
SKILL_KEYS = {"name", "description", "license", "compatibility", "metadata", "allowed-tools"}
NAME_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
MAX_FILES, MAX_BYTES, MAX_LINES = 512, 256 * 1024, 500
# Gate scripts never reach the network: user data must not leave the machine.
NETWORK = {"socket", "ssl", "urllib", "http", "ftplib", "smtplib", "poplib", "imaplib", "telnetlib", "xmlrpc",
           "asyncio", "requests", "httpx", "aiohttp", "urllib3"}
problems: list[str] = []


def load(rel: str):
    try:
        return json.loads((ROOT / rel).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        problems.append(f"{rel}: {e}")
        return {}


def frontmatter(text: str) -> dict | None:
    """The flat YAML subset our SKILL.md files use: `key: value` lines plus one indented map."""
    m = re.match(r"^---\r?\n(.*?)\r?\n---\r?\n", text, re.S)
    if not m:
        return None
    fm, parent = {}, None
    for line in m.group(1).splitlines():
        if not line.strip():
            continue
        key, _, value = line.strip().partition(":")
        key, value = key.strip(), value.strip()
        if line[0] in " \t" and parent:
            fm[parent][key] = value
        elif value:
            fm[key], parent = value, None
        else:
            fm[key], parent = {}, key
    return fm


def check_manifests() -> str:
    top = load("plugin.json")
    name, version = top.get("name", ""), top.get("version")
    if set(top) - ROOT_KEYS:
        problems.append(f"plugin.json: keys outside the closed schema: {sorted(set(top) - ROOT_KEYS)}")
    if top.get("$schema") != SCHEMA_URL:
        problems.append(f"plugin.json: $schema must be {SCHEMA_URL}")
    if not (NAME_RE.match(name) and len(name) <= 64):
        problems.append(f"plugin.json: bad name {name!r}")
    claude = load(".claude-plugin/plugin.json")
    if (claude.get("name"), claude.get("version")) != (name, version):
        problems.append(".claude-plugin/plugin.json: name/version differ from plugin.json")
    market = load(".claude-plugin/marketplace.json")
    if not market.get("owner", {}).get("name"):
        problems.append(".claude-plugin/marketplace.json: owner.name is required")
    if market.get("metadata", {}).get("version") != version:
        problems.append(".claude-plugin/marketplace.json: metadata.version differs from plugin.json")
    if not any(p.get("name") == name and p.get("source") == "./" for p in market.get("plugins", [])):
        problems.append(f".claude-plugin/marketplace.json: needs a plugin entry named {name} with source ./")
    codex = load(".agents/plugins/marketplace.json")
    if not any(p.get("name") == name and p.get("source", {}).get("path") == "./" for p in codex.get("plugins", [])):
        problems.append(f".agents/plugins/marketplace.json: needs a plugin entry named {name} with path ./")
    core = (SHARED / "receipt.py").read_text(encoding="utf-8")
    if f'NAME = "{name}"' not in core or f'VERSION = "{version}"' not in core:
        problems.append("shared/receipt.py: NAME/VERSION differ from plugin.json")
    return name


def check_skill(d: Path, pack: str, fix: bool) -> None:
    rel = f"skills/{d.name}"
    md = d / "SKILL.md"
    if not md.is_file():
        problems.append(f"{rel}: no SKILL.md")
        return
    text = md.read_text(encoding="utf-8")
    fm = frontmatter(text)
    if fm is None:
        problems.append(f"{rel}/SKILL.md: no frontmatter")
        return
    if set(fm) - SKILL_KEYS:
        problems.append(f"{rel}/SKILL.md: keys outside the spec: {sorted(set(fm) - SKILL_KEYS)}")
    if fm.get("name") != d.name or not NAME_RE.match(d.name) or len(d.name) > 64:
        problems.append(f"{rel}/SKILL.md: name must equal the folder name, kebab-case, at most 64 chars")
    if not d.name.startswith(pack + "-"):
        problems.append(f"{rel}: folder must start with '{pack}-' (flat installs need unique names)")
    desc = fm.get("description")
    if not isinstance(desc, str) or not 0 < len(desc) <= 1024 or "<" in desc or ">" in desc:
        problems.append(f"{rel}/SKILL.md: description must be 1-1024 chars without < or >")
    if len(fm.get("compatibility", "")) > 500:
        problems.append(f"{rel}/SKILL.md: compatibility is over 500 chars")
    for key, value in fm.items():  # plain YAML scalars break on ': ', ' #' and some leading chars
        if isinstance(value, str) and value[:1] not in "\"'" and (
                ": " in value or " #" in value or value[:1] in "&*!|>%@`[{"):
            problems.append(f"{rel}/SKILL.md: quote the {key} value, YAML parsers would misread it")
    if text.count("\n") > MAX_LINES:
        problems.append(f"{rel}/SKILL.md: over {MAX_LINES} lines; move detail to references/")

    evals = load(f"{rel}/evals/evals.json")
    if not (isinstance(evals, dict) and evals.get("skill_name") == d.name and evals.get("evals")):
        problems.append(f"{rel}/evals/evals.json: needs skill_name {d.name} and at least one eval")
    else:
        for case in evals["evals"]:
            problems.extend(f"{rel}/evals/evals.json: missing file {f}" for f in case.get("files", [])
                            if not (d / f).is_file())
    triggers = load(f"{rel}/evals/triggers.json")
    if not (isinstance(triggers, list) and triggers
            and all(isinstance(t, dict) and {"query", "should_trigger"} <= set(t) for t in triggers)):
        problems.append(f"{rel}/evals/triggers.json: needs a list of query/should_trigger objects")

    scripts = d / "scripts"
    if scripts.is_dir():
        own = [p.read_text(encoding="utf-8") for p in scripts.glob("*.py") if not (SHARED / p.name).exists()]
        need, texts = set(), {src.stem: src.read_text(encoding="utf-8") for src in SHARED.glob("*.py")}
        while True:  # a skill gets a copy of every shared module its scripts import, and of what those import
            more = {m for m in texts if any(re.search(rf"^import {m}\b", s, re.M)
                                            for s in own + [texts[n] for n in need])} - need
            if not more:
                break
            need |= more
        for src in sorted(SHARED.glob("*.py")):
            copy = scripts / src.name
            if src.stem not in need:
                continue
            if fix:
                shutil.copyfile(src, copy)
            elif not copy.is_file() or copy.read_bytes() != src.read_bytes():
                problems.append(f"{rel}/scripts/{src.name} differs from shared/{src.name} (run tools/check.py --fix)")


def network_imports(source: str) -> list[str]:
    """Network modules imported anywhere in the source, including `import os, socket` and inside functions."""
    names = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and not node.level:
            names.append(node.module)
    return [n for n in names if n.split(".")[0] in NETWORK]


def check_files() -> int:
    count = 0
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [n for n in dirnames if n not in (".git", "__pycache__", ".venv")]
        links = [n for n in dirnames if os.path.islink(os.path.join(dirpath, n))]
        for n in filenames + links:
            p = Path(dirpath) / n
            rel = p.relative_to(ROOT).as_posix()
            count += 1
            if p.is_symlink():
                problems.append(f"{rel}: symlinks are not allowed")
            elif p.stat().st_size >= MAX_BYTES:
                problems.append(f"{rel}: {p.stat().st_size} bytes, limit is 256 KiB")
    if count > MAX_FILES:
        problems.append(f"{count} files, limit is {MAX_FILES}")
    if (ROOT / "SKILL.md").exists():
        problems.append("root SKILL.md is not allowed (hosts would load the whole repo as one skill)")
    if (ROOT / "bin").exists():
        problems.append("a top-level bin/ folder is not allowed")
    return count


def check_entry_points() -> None:
    """The Stop hook and the GitHub Action call scripts by path: a rename must not break them silently."""
    load("hooks/hooks.json")
    for rel, var in (("hooks/hooks.json", r"\$\{CLAUDE_PLUGIN_ROOT\}"), ("action.yml", r"\$GITHUB_ACTION_PATH")):
        text = (ROOT / rel).read_text(encoding="utf-8") if (ROOT / rel).is_file() else ""
        found = re.findall(var + r"/([\w./-]+)", text)
        problems.extend(f"{rel}: calls {f}, which does not exist" for f in found if not (ROOT / f).is_file())
        if not found:
            problems.append(f"{rel}: missing, or it calls no script of this repo")


CASE_KEYS = {"schema_version", "name", "description", "tags", "plugins", "runs", "expected_outcome", "model",
             "max_turns", "timeout_seconds", "allowed_tools", "disallowed_tools", "append_system_prompt", "env"}
GRADER_KEYS = {"type", "weight", "arm", "pattern", "flags", "match", "target", "tool", "input_match", "min", "max",
               "before", "after", "path", "exists", "criteria", "focus", "baseline_file"}
GRADERS = {"regex", "tool_used", "tool_order", "file_exists", "llm", "baseline"}


def check_evals() -> None:
    """claude plugin eval refuses a case with an unknown key or no grader; it runs only with the user's model
    calls, so the format is checked here (field names from code.claude.com/docs/en/plugin-evals)."""
    for d in sorted(p for p in (ROOT / "evals").glob("*") if p.is_dir()):
        fm = frontmatter((d / "prompt.md").read_text(encoding="utf-8")) if (d / "prompt.md").is_file() else None
        graders = sorted((d / "graders").glob("*.md"))
        if fm is None or not graders:
            problems.append(f"evals/{d.name}: needs prompt.md with frontmatter and at least one graders/*.md")
            continue
        problems.extend(f"evals/{d.name}/prompt.md: unknown key {k}" for k in sorted(set(fm) - CASE_KEYS))
        for g in graders:
            gm = frontmatter(g.read_text(encoding="utf-8")) or {}
            rel = f"evals/{d.name}/graders/{g.name}"
            problems.extend(f"{rel}: unknown key {k}" for k in sorted(set(gm) - GRADER_KEYS))
            if gm.get("type") not in GRADERS:
                problems.append(f"{rel}: type {gm.get('type')!r} is not a grader type")
            problems.extend(f"{rel}: names skill {s}, which does not exist"
                            for s in re.findall(r"(novibes-[\w-]+)\"", gm.get("input_match", ""))
                            if not (ROOT / "skills" / s).is_dir())


def main() -> int:
    fix = "--fix" in sys.argv[1:]
    pack = check_manifests()
    skills = sorted(p for p in (ROOT / "skills").iterdir() if p.is_dir())
    for d in skills:
        check_skill(d, pack, fix)
    files = check_files()
    check_entry_points()
    check_evals()
    for p in [*SHARED.glob("*.py"), *ROOT.glob("skills/*/scripts/*.py")]:
        problems.extend(f"{p.relative_to(ROOT).as_posix()}: imports {m}; gate scripts must not use the network"
                        for m in network_imports(p.read_text(encoding="utf-8")))
    for p in problems:
        print("FAIL", p)
    print(f"{'OK' if not problems else f'{len(problems)} problem(s)'}: {len(skills)} skill(s), {files} file(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
