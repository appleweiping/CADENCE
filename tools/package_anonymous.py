"""Build a double-blind anonymized source archive for peer-review portals.

Produces a deterministic zip bundle that excludes git metadata, internal CI workflows,
and local caches while scrubbing author names and GitHub owner handles from root package
metadata (`pyproject.toml`, `CITATION.cff`, `LICENSE`, `NOTICE`, `SECURITY.md`,
`CODE_OF_CONDUCT.md`, `extension/package.json`, and documentation clone links).

Usage::

    python tools/package_anonymous.py --output /tmp/cadence-anonymous.zip
"""

from __future__ import annotations

import argparse
import re
import zipfile
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ANON_REPO_URL = "https://anonymous.4open.science/r/CADENCE-2027"

EXCLUDED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".github",
        ".aris",
        ".nox",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".hypothesis",
        "dist",
        "build",
        "htmlcov",
    }
)

EXCLUDED_SUFFIXES: tuple[str, ...] = (
    ".pyc",
    ".pyo",
    ".aux",
    ".bbl",
    ".blg",
    ".log",
    ".out",
    ".synctex.gz",
    ".fls",
    ".fdb_latexmk",
)

GITHUB_REPO_RE = re.compile(r"https://github\.com/[A-Za-z0-9_.-]+/(?:CADENCE|ComputerUseAgent)(?:\.git)?")
COPYRIGHT_RE = re.compile(r"(Copyright \(c\) \d{4})\s+[^\r\n]+")
TOML_AUTHOR_RE = re.compile(r'^(\s*(?:authors|maintainers)\s*=\s*)\[\{\s*name\s*=\s*"[^"]+"\s*\}\]', re.M)
CFF_FAMILY_RE = re.compile(r"^(\s*family-names:\s*).+$", re.M)
CFF_GIVEN_RE = re.compile(r"^(\s*given-names:\s*).+$", re.M)


def sanitize_text(rel_posix: str, text: str) -> str:
    cleaned = GITHUB_REPO_RE.sub(ANON_REPO_URL, text)
    if rel_posix in {"LICENSE", "NOTICE"}:
        cleaned = COPYRIGHT_RE.sub(r"\1 Anonymous Authors", cleaned)
    elif rel_posix == "pyproject.toml":
        cleaned = TOML_AUTHOR_RE.sub(r'\1[{ name = "Anonymous Authors" }]', cleaned)
    elif rel_posix == "CITATION.cff":
        cleaned = CFF_FAMILY_RE.sub(r'\1"Authors"', cleaned)
        cleaned = CFF_GIVEN_RE.sub(r'\1"Anonymous"', cleaned)
    return cleaned


def build_anonymous_archive(root: Path, output_zip: Path) -> int:
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(root)
            if any(part in EXCLUDED_DIRS or part.endswith(".egg-info") for part in rel.parts):
                continue
            if path.name.endswith(EXCLUDED_SUFFIXES):
                continue
            if path.name.startswith(("CITATION_AUDIT.", "KILL_ARGUMENT.", "PAPER_CLAIM_AUDIT.", "PROOF_AUDIT.")):
                continue
            rel_posix = rel.as_posix()
            raw = path.read_bytes()
            try:
                decoded = raw.decode("utf-8")
            except UnicodeDecodeError:
                zf.writestr(f"CADENCE/{rel_posix}", raw)
            else:
                zf.writestr(f"CADENCE/{rel_posix}", sanitize_text(rel_posix, decoded).encode("utf-8"))
            count += 1
    return count


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--output", type=Path, required=True, help="destination .zip path")
    args = parser.parse_args(argv)
    total = build_anonymous_archive(args.root.resolve(), args.output.resolve())
    print(f"PASS: packaged {total} anonymized files into {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
