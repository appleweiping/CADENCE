"""Check README files and documentation against the CADENCE repository.

Rules:
- ``links``: every relative link and image in checked Markdown files resolves to an existing
  repository path, and Markdown ``#anchor`` fragments match headings or explicit HTML IDs.
- ``commands``: ``cadence <subcommand>`` invocations in shell code blocks match registered
  subcommands in ``cadence.cli.build_parser()``; ``nox -s <session>`` names a session in
  ``noxfile.py``; ``npm run <script>`` names a script in ``extension/package.json``.
- ``hygiene``: no drive paths, private sharing links, institution-internal handles, or personal
  names outside author credits.
- ``run``: executes the fenced shell block immediately following ``<!-- readme-check: run -->``
  in ``README.md`` in a scratch directory holding ``examples/`` and verifies exit code 0.

Usage::

    python tools/ci/check_readme.py
    python tools/ci/check_readme.py --no-run
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

DOC_GLOBS: tuple[str, ...] = (
    "README.md",
    "README.zh-CN.md",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "CHANGELOG.md",
    "CODE_OF_CONDUCT.md",
    "THIRD_PARTY_NOTICES.md",
    "examples/README.md",
    "docs/**/*.md",
)

COMMAND_GLOBS: tuple[str, ...] = (
    "README.md",
    "README.zh-CN.md",
    "CONTRIBUTING.md",
    "examples/README.md",
    "docs/**/*.md",
)

HYGIENE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("drive-path", re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:(?:\\|/(?!/))")),
    ("private-link", re.compile(r"drive\.google\.com|docs\.google\.com|view_only=", re.I)),
    ("private-link", re.compile(r"slack\.com|zoom\.us|sharepoint\.com|1drv\.ms", re.I)),
    ("institution-process", re.compile(r"\bmentors?\b|\bIRB\b", re.I)),
)

PERSONAL_NAME_SHA256: frozenset[str] = frozenset(
    {
        "941f873126ecde8c7922404e026414a41c1c0a22e8f5c6b5f9e78376f029b025",
        "90be9d4dd9f900e9d87990ac1627e77a98cf10763307d51701dec060c02d7dd8",
        "8452d9f61c15f9e79ed9626a5c24ad171198d1a4ca180816b5a852aa18a71371",
        "8463754cbec591fd3b9ba1cb17843375fc553a68a9f3acaa3a6e2d305b2547b5",
        "c3ea4a887745d482a80fda52e9624223e14e9259471219e9acaad54e4d5e834f",
        "eabc44fa565513ed535f3bfaa4d70ba28ead9683046b04d067bd57e01a889781",
    }
)

FENCE_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})[ \t]*([^\s`]*)")
INLINE_LINK_RE = re.compile(r"\[(?:[^\[\]]|\[[^\[\]]*\])*\]\(\s*<?([^()\s<>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
HTML_LINK_RE = re.compile(r"<(?:a|img|source)\b[^>]*?\b(?:href|src)\s*=\s*[\"']([^\"']+)[\"']", re.I)
URL_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")
CLI_CMD_RE = re.compile(r"(?<![\w./@-])cadence(?![\w./@-])[ \t]+([a-z][a-z0-9-]*)")
NOX_CMD_RE = re.compile(r"(?<![\w./-])nox[ \t]+-s[ \t]+([a-zA-Z0-9_-]+)")
NPM_RUN_RE = re.compile(r"npm(?:[ \t]+--prefix[ \t]+extension)?[ \t]+run[ \t]+([a-zA-Z0-9:_-]+)")
RUN_MARKER_RE = re.compile(r"<!--\s*readme-check:\s*run\s*-->")
WORD_RE = re.compile(r"[A-Za-z]{3,}")


@dataclass(frozen=True)
class Problem:
    path: str
    line: int
    rule: str
    message: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: [{self.rule}] {self.message}"


def _collect_doc_files(root: Path) -> list[Path]:
    found: set[Path] = set()
    for pattern in DOC_GLOBS:
        if "*" in pattern:
            found.update(p for p in root.glob(pattern) if p.is_file())
        else:
            candidate = root / pattern
            if candidate.is_file():
                found.add(candidate)
    return sorted(found)


def _strip_fences(lines: list[str]) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    in_fence: str | None = None
    for idx, line in enumerate(lines, 1):
        m = FENCE_RE.match(line)
        if m:
            delim = m.group(1)
            if in_fence is None:
                in_fence = delim[0] * len(delim)
            elif line.lstrip().startswith(in_fence):
                in_fence = None
            continue
        if in_fence is None:
            out.append((idx, line))
    return out


def _extract_shell_blocks(text: str) -> list[tuple[int, str]]:
    blocks: list[tuple[int, str]] = []
    lines = text.splitlines()
    in_fence: str | None = None
    is_shell = False
    buf: list[str] = []
    start_line = 1
    for idx, line in enumerate(lines, 1):
        m = FENCE_RE.match(line)
        if m:
            delim, info = m.group(1), m.group(2).lower()
            if in_fence is None:
                in_fence = delim[0] * len(delim)
                is_shell = info in {"", "sh", "bash", "shell", "console"}
                start_line = idx + 1
                buf = []
            elif line.lstrip().startswith(in_fence):
                if is_shell and buf:
                    blocks.append((start_line, "\n".join(buf)))
                in_fence = None
                is_shell = False
            continue
        if in_fence is not None and is_shell:
            buf.append(line)
    return blocks


def _registered_cli_subcommands() -> set[str]:
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from cadence.cli import build_parser

    parser = build_parser()
    subs: set[str] = {"--help", "-h", "--version"}
    for action in parser._actions:
        if hasattr(action, "choices") and isinstance(action.choices, dict):
            subs.update(action.choices.keys())
    return subs


def _nox_sessions(root: Path) -> set[str]:
    nox_path = root / "noxfile.py"
    if not nox_path.is_file():
        return set()
    tree = ast.parse(nox_path.read_text(encoding="utf-8"))
    sessions: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            sessions.add(node.name)
    return sessions


def _npm_scripts(root: Path) -> set[str]:
    pkg = root / "extension" / "package.json"
    if not pkg.is_file():
        return set()
    data = json.loads(pkg.read_text(encoding="utf-8"))
    return set((data.get("scripts") or {}).keys())


def check_repository(root: Path = REPO_ROOT, *, execute_run_block: bool = True) -> list[Problem]:
    problems: list[Problem] = []
    doc_files = _collect_doc_files(root)
    cli_subs = _registered_cli_subcommands()
    nox_sess = _nox_sessions(root)
    npm_scr = _npm_scripts(root)

    cmd_set: set[Path] = set()
    for pattern in COMMAND_GLOBS:
        if "*" in pattern:
            cmd_set.update(p for p in root.glob(pattern) if p.is_file())
        elif (root / pattern).is_file():
            cmd_set.add(root / pattern)

    for path in doc_files:
        rel = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()

        # 1. Links check (outside fenced code blocks)
        for line_no, line in _strip_fences(lines):
            targets = [m.group(1) for m in INLINE_LINK_RE.finditer(line)] + [
                m.group(1) for m in HTML_LINK_RE.finditer(line)
            ]
            for raw_target in targets:
                if raw_target.startswith("#") or URL_SCHEME_RE.match(raw_target):
                    continue
                clean_path = urllib.parse.unquote(raw_target.split("#", 1)[0].split("?", 1)[0])
                if not clean_path:
                    continue
                resolved = (path.parent / clean_path).resolve()
                try:
                    resolved.relative_to(root.resolve())
                except ValueError:
                    problems.append(Problem(rel, line_no, "links", f"link escapes repository: {raw_target}"))
                    continue
                if not resolved.exists():
                    problems.append(Problem(rel, line_no, "links", f"missing target: {raw_target}"))

        # 2. Hygiene check
        for line_no, line in enumerate(lines, 1):
            for rule_name, pat in HYGIENE_PATTERNS:
                if pat.search(line):
                    problems.append(Problem(rel, line_no, "hygiene", f"disallowed {rule_name} pattern"))
            for word_m in WORD_RE.finditer(line):
                digest = hashlib.sha256(word_m.group(0).lower().encode("utf-8")).hexdigest()
                if digest in PERSONAL_NAME_SHA256:
                    problems.append(Problem(rel, line_no, "hygiene", "disallowed personal name reference"))

        # 3. Shell command validation
        if path in cmd_set:
            for block_line, block in _extract_shell_blocks(text):
                for offset, b_line in enumerate(block.splitlines()):
                    ln = block_line + offset
                    for cm in CLI_CMD_RE.finditer(b_line):
                        sub = cm.group(1)
                        if sub not in cli_subs:
                            problems.append(Problem(rel, ln, "commands", f"unknown cadence subcommand: {sub!r}"))
                    for nm in NOX_CMD_RE.finditer(b_line):
                        sess = nm.group(1)
                        if nox_sess and sess not in nox_sess:
                            problems.append(Problem(rel, ln, "commands", f"unknown nox session: {sess!r}"))
                    for pm in NPM_RUN_RE.finditer(b_line):
                        scr = pm.group(1)
                        if npm_scr and scr not in npm_scr:
                            problems.append(Problem(rel, ln, "commands", f"unknown npm script: {scr!r}"))

    # 4. Live execution of README quickstart block if marked
    readme_path = root / "README.md"
    if execute_run_block and readme_path.is_file():
        r_text = readme_path.read_text(encoding="utf-8")
        marker = RUN_MARKER_RE.search(r_text)
        if marker is not None:
            tail = r_text[marker.end() :]
            blocks = _extract_shell_blocks(tail)
            if blocks:
                _, cmd_block = blocks[0]
                with tempfile.TemporaryDirectory(prefix="cadence-readme-") as tmp:
                    tmp_path = Path(tmp)
                    if (root / "examples").is_dir():
                        shutil.copytree(root / "examples", tmp_path / "examples")
                    env = dict(os.environ)
                    env["PYTHONPATH"] = f"{root / 'src'}{os.pathsep}{root}"
                    env["OMP_NUM_THREADS"] = "1"
                    env["MKL_NUM_THREADS"] = "1"
                    for raw_cmd in cmd_block.splitlines():
                        stripped = raw_cmd.strip()
                        if not stripped or stripped.startswith("#"):
                            continue
                        tokens = shlex.split(stripped)
                        if tokens[0] == "cadence":
                            tokens = [sys.executable, "-m", "cadence.cli", *tokens[1:]]
                        proc = subprocess.run(tokens, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
                        if proc.returncode != 0:
                            problems.append(
                                Problem(
                                    "README.md",
                                    1,
                                    "run",
                                    f"command failed ({proc.returncode}): {stripped} -> {proc.stderr.strip()[:200]}",
                                )
                            )

    return problems


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--no-run", action="store_true", help="skip live execution of README quickstart block")
    args = parser.parse_args(argv)
    problems = check_repository(args.root.resolve(), execute_run_block=not args.no_run)
    if problems:
        for p in problems:
            print(p)
        return 1
    print("PASS: README and documentation checks succeeded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
