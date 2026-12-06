"""Task runner for CADENCE (works identically on Linux, macOS, and Windows).

nox                # default sessions: lint, typecheck, tests, node
nox -l             # list every session
nox -s fmt         # auto-format and auto-fix (ruff)
nox -s studio      # launch CADENCE Studio interactive workbench
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

import nox

ROOT = Path(__file__).resolve().parent
EXTENSION = ROOT / "extension"
PYTHON = "3.12"
PYTHONS = ["3.12", "3.13"]

nox.needs_version = ">=2025.2.9"
nox.options.default_venv_backend = "uv"
nox.options.sessions = ["lint", "typecheck", "tests", "node"]
nox.options.reuse_existing_virtualenvs = True


def _npm(session: nox.Session, *args: str) -> None:
    npm = shutil.which("npm")
    if npm is None:
        session.error("npm was not found on PATH; install Node.js >= 22.12")
    session.run(npm, "--prefix", str(EXTENSION), *args, external=True)


def _npm_ci(session: nox.Session) -> None:
    if not (EXTENSION / "node_modules").is_dir() or "--fresh" in session.posargs:
        _npm(session, "ci", "--no-audit", "--no-fund")


@nox.session(python=PYTHON)
def lint(session: nox.Session) -> None:
    """ruff check, ruff format --check, pinned Actions, version check, and secret scan."""

    session.install("ruff==0.17.0")
    session.run("ruff", "check", ".")
    session.run("ruff", "format", "--check", ".")
    session.run("python", "tools/ci/check_actions_pinned.py")
    session.run("python", "tools/ci/check_versions.py")
    session.run("python", "tools/ci/scan_secrets.py")


@nox.session(python=PYTHON)
def fmt(session: nox.Session) -> None:
    """Apply ruff's safe fixes and format."""

    session.install("ruff==0.17.0")
    session.run("ruff", "check", "--fix", ".")
    session.run("ruff", "format", ".")


@nox.session(python=PYTHON)
def typecheck(session: nox.Session) -> None:
    """mypy --strict over src/cadence."""

    session.install("-e", ".", "mypy>=1.13", "pytest>=8.3", "pyyaml>=6.0")
    session.run("mypy", *session.posargs)


@nox.session(python=PYTHONS)
def tests(session: nox.Session) -> None:
    """Unit and property tests with branch coverage (fail_under=80)."""

    session.install("-e", ".", "pytest>=8.3", "hypothesis>=6.120", "coverage[toml]>=7.6", "pyyaml>=6.0")
    if session.python == PYTHON:
        session.run("coverage", "run", "-m", "pytest", *session.posargs)
        if session.posargs:
            session.run("coverage", "report", "--fail-under=0")
        else:
            session.run("coverage", "report")
            session.run("coverage", "xml")
    else:
        session.run("pytest", *session.posargs)


@nox.session(python=False)
def node(session: nox.Session) -> None:
    """Extension: npm ci, eslint, unit tests, coverage gate, and version check."""

    session.env.setdefault("PUPPETEER_SKIP_DOWNLOAD", "true")
    _npm_ci(session)
    _npm(session, "run", "lint")
    _npm(session, "test")
    _npm(session, "run", "test:coverage")
    _npm(session, "run", "version:check")


@nox.session(python=PYTHON)
def e2e(session: nox.Session) -> None:
    """Headful recorder E2E, then validate bundle."""

    result_dir = os.environ.get("CUA_E2E_RESULT_DIR") or str(
        Path(tempfile.gettempdir()) / "cadence-recorder-e2e-results"
    )
    session.env["CUA_E2E_RESULT_DIR"] = result_dir
    _npm_ci(session)
    npm = shutil.which("npm")
    if npm is None:
        session.error("npm was not found on PATH; install Node.js >= 22.12")
    command = [npm, "--prefix", str(EXTENSION), "run", "e2e"]
    xvfb = shutil.which("xvfb-run")
    if sys.platform.startswith("linux") and xvfb and not os.environ.get("DISPLAY"):
        command = [xvfb, "-a", *command]
    session.run(*command, external=True)
    session.run("python", "tools/ci/validate_e2e_bundle.py", result_dir)


@nox.session(python=PYTHON)
def build(session: nox.Session) -> None:
    """Wheel + sdist, twine check, extension ZIP, and version consistency."""

    session.install("build>=1.2", "twine>=6.1")
    session.run("python", "tools/ci/check_versions.py")
    dist = ROOT / "dist"
    session.run("python", "-m", "build", "--outdir", str(dist))
    artifacts = [str(path) for path in (*dist.glob("*.whl"), *dist.glob("*.tar.gz"))]
    session.run("twine", "check", "--strict", *artifacts)
    _npm_ci(session)
    _npm(session, "run", "package")


@nox.session(python=PYTHON)
def evidence(session: nox.Session) -> None:
    """Verify benchmarks/results/*.json evidence integrity."""

    session.run("python", "tools/ci/verify_evidence.py", *session.posargs)


@nox.session(python=PYTHON)
def docs(session: nox.Session) -> None:
    """README links, CLI commands, and hygiene checks."""

    session.install("-e", ".")
    session.run("python", "tools/ci/check_readme.py", *session.posargs)
