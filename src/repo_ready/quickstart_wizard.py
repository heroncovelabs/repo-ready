"""Generate copy-paste shell onboarding steps for a repository.

Pure standard library.  :func:`build_quickstart` inspects only root-level files
under ``root`` (manifests are parsed, never executed) and detects the primary
language, package manager and test runner, checking Python, Node, Go and Rust
in that order and falling back to a ``Makefile`` ``test`` target.  It returns
a :class:`Quickstart` whose ordered :class:`Step` entries hold the shell
commands to check the toolchain, install dependencies and run the tests.

Detection rules:

- Python (``pyproject.toml``, ``setup.py``, ``setup.cfg`` or
  ``requirements*.txt``): ``uv.lock`` selects uv, ``poetry.lock`` selects
  poetry, otherwise pip inside a ``.venv``.  pytest is chosen when
  ``pytest.ini``, ``conftest.py``, ``[tool.pytest.ini_options]`` or a
  ``pytest`` requirement is present; otherwise ``unittest``.
- Node (``package.json``): ``pnpm-lock.yaml``, ``yarn.lock`` or
  ``package-lock.json`` select the package manager (npm by default).  The
  runner is vitest, jest or mocha when declared as a dependency; a real
  ``test`` script is run through the package manager.
- Go (``go.mod``) runs ``go test ./...``; Rust (``Cargo.toml``) runs
  ``cargo test``.

Malformed manifests never raise: they are treated as empty.  Identical trees
always produce identical output, and :func:`render_quickstart` turns the
result into a POSIX shell script.
"""

from __future__ import annotations

import json
import os
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = ["Quickstart", "Step", "build_quickstart", "render_quickstart"]

PYTHON_MANIFESTS = ("pyproject.toml", "setup.py", "setup.cfg")
PYTHON_LOCKFILES = (("uv.lock", "uv", "uv sync"), ("poetry.lock", "poetry", "poetry install"))
NODE_RUNNERS = ("vitest", "jest", "mocha")
NODE_LOCKFILES = (("pnpm-lock.yaml", "pnpm"), ("yarn.lock", "yarn"), ("package-lock.json", "npm"))
NODE_INSTALL = {
    "npm": "npm install",
    "pnpm": "pnpm install --frozen-lockfile",
    "yarn": "yarn install --frozen-lockfile",
}
NODE_RUNNER_COMMANDS = {"vitest": "npx vitest run", "jest": "npx jest", "mocha": "npx mocha"}
_NPM_PLACEHOLDER_TEST = "no test specified"
_MAKE_TEST_RE = re.compile(r"^test\s*:(?!=)", re.MULTILINE)
_PYTEST_REQUIREMENT_RE = re.compile(r"^\s*pytest(?![\w.-])", re.IGNORECASE | re.MULTILINE)


@dataclass(frozen=True)
class Step:
    """One titled onboarding step and the shell commands it runs, in order."""

    title: str
    commands: tuple[str, ...]


@dataclass(frozen=True)
class Quickstart:
    """Detected stack and the onboarding steps tailored to it.

    ``language``, ``package_manager`` and ``test_runner`` are ``None`` when
    not detected; ``evidence`` lists the sorted root file names relied on.
    """

    language: str | None
    package_manager: str | None
    test_runner: str | None
    evidence: tuple[str, ...]
    steps: tuple[Step, ...]


def build_quickstart(root: str | os.PathLike[str]) -> Quickstart:
    """Detect the stack of the repository at ``root`` and plan its quickstart.

    Raises ``NotADirectoryError`` when ``root`` is not a directory.
    """
    root = Path(root)
    if not root.is_dir():
        raise NotADirectoryError(f"not a directory: {root}")
    for planner in (_plan_python, _plan_node, _plan_go, _plan_rust, _plan_make):
        quickstart = planner(root)
        if quickstart is not None:
            return quickstart
    return Quickstart(None, None, None, (), ())


def render_quickstart(quickstart: Quickstart) -> str:
    """Render ``quickstart`` as a copy-paste POSIX shell script."""
    if not quickstart.steps:
        return "#!/bin/sh\n# No supported language or test runner was detected.\n"
    summary = f"{quickstart.language} project"
    if quickstart.package_manager:
        summary += f", package manager: {quickstart.package_manager}"
    if quickstart.test_runner:
        summary += f", test runner: {quickstart.test_runner}"
    lines = ["#!/bin/sh", f"# Quickstart for this {summary}", "set -eu"]
    for number, step in enumerate(quickstart.steps, start=1):
        lines += ["", f"# {number}. {step.title}", *step.commands]
    return "\n".join(lines) + "\n"


def _plan_python(root: Path) -> Quickstart | None:
    requirements = sorted(p.name for p in root.glob("requirements*.txt") if p.is_file())
    manifests = [name for name in PYTHON_MANIFESTS if (root / name).is_file()]
    if not manifests and not requirements:
        return None
    evidence = manifests + requirements

    for lockfile, manager, sync in PYTHON_LOCKFILES:
        if (root / lockfile).is_file():
            check, install, prefix = f"{manager} --version", (sync,), f"{manager} run "
            evidence.append(lockfile)
            break
    else:
        manager, check, prefix = "pip", "python3 --version", ""
        install = (
            "python3 -m venv .venv",
            ". .venv/bin/activate",
            "python -m pip install --upgrade pip",
            *(f"python -m pip install -r {name}" for name in requirements),
            *(("python -m pip install -e .",) if manifests else ()),
        )

    runner_evidence = _pytest_evidence(root, requirements)
    if runner_evidence:
        runner, test = "pytest", f"{prefix}python -m pytest -q"
        evidence += runner_evidence
    else:
        runner, test = "unittest", f"{prefix}python -m unittest discover -v"
    steps = (
        Step("Check the toolchain", (check,)),
        Step("Install dependencies", install),
        Step("Run the tests", (test,)),
    )
    return Quickstart("python", manager, runner, tuple(sorted(set(evidence))), steps)


def _pytest_evidence(root: Path, requirements: list[str]) -> list[str]:
    evidence = [name for name in ("conftest.py", "pytest.ini") if (root / name).is_file()]
    pyproject = _read_text(root / "pyproject.toml")
    if pyproject is not None:
        try:
            data = tomllib.loads(pyproject)
        except tomllib.TOMLDecodeError:
            data = {}
        if "pytest" in _table(data, "tool") or _PYTEST_REQUIREMENT_RE.search(
            "\n".join(_python_requirements(data))
        ):
            evidence.append("pyproject.toml")
    for name in requirements:
        if _PYTEST_REQUIREMENT_RE.search(_read_text(root / name) or ""):
            evidence.append(name)
    return evidence


def _python_requirements(pyproject: dict[str, Any]) -> list[str]:
    project = _table(pyproject, "project")
    groups = [project.get("dependencies")]
    groups += _table(project, "optional-dependencies").values()
    groups += _table(pyproject, "dependency-groups").values()
    return [
        item
        for group in groups
        if isinstance(group, list)
        for item in group
        if isinstance(item, str)
    ]


def _table(data: dict[str, Any], key: str) -> dict[str, Any]:
    """Return ``data[key]`` when it is a table, otherwise an empty dict."""
    value = data.get(key)
    return value if isinstance(value, dict) else {}


def _plan_node(root: Path) -> Quickstart | None:
    if not (root / "package.json").is_file():
        return None
    evidence = ["package.json"]
    try:
        package = json.loads(_read_text(root / "package.json") or "")
    except ValueError:
        package = {}
    if not isinstance(package, dict):
        package = {}
    manager = "npm"
    for lockfile, name in NODE_LOCKFILES:
        if (root / lockfile).is_file():
            manager = name
            evidence.append(lockfile)
            break
    install = "npm ci" if "package-lock.json" in evidence else NODE_INSTALL[manager]

    declared: set[str] = set()
    for section in ("dependencies", "devDependencies"):
        deps = package.get(section)
        if isinstance(deps, dict):
            declared.update(deps)
    runner = next((name for name in NODE_RUNNERS if name in declared), None)

    scripts = package.get("scripts")
    script = scripts.get("test") if isinstance(scripts, dict) else None
    if isinstance(script, str) and script.strip() and _NPM_PLACEHOLDER_TEST not in script:
        test = f"{manager} test"
        runner = runner or f"{manager} test"
    elif runner:
        test = NODE_RUNNER_COMMANDS[runner]
    else:
        test = None

    steps = [
        Step("Check the toolchain", ("node --version", f"{manager} --version")),
        Step("Install dependencies", (install,)),
    ]
    if test:
        steps.append(Step("Run the tests", (test,)))
    return Quickstart("node", manager, runner, tuple(sorted(evidence)), tuple(steps))


def _plan_go(root: Path) -> Quickstart | None:
    if not (root / "go.mod").is_file():
        return None
    evidence = ("go.mod", "go.sum") if (root / "go.sum").is_file() else ("go.mod",)
    steps = (
        Step("Check the toolchain", ("go version",)),
        Step("Install dependencies", ("go mod download",)),
        Step("Run the tests", ("go test ./...",)),
    )
    return Quickstart("go", "go modules", "go test", evidence, steps)


def _plan_rust(root: Path) -> Quickstart | None:
    if not (root / "Cargo.toml").is_file():
        return None
    locked = (root / "Cargo.lock").is_file()
    evidence = ("Cargo.lock", "Cargo.toml") if locked else ("Cargo.toml",)
    steps = (
        Step("Check the toolchain", ("cargo --version",)),
        Step("Install dependencies", ("cargo fetch --locked" if locked else "cargo fetch",)),
        Step("Run the tests", ("cargo test",)),
    )
    return Quickstart("rust", "cargo", "cargo test", evidence, steps)


def _plan_make(root: Path) -> Quickstart | None:
    if not _MAKE_TEST_RE.search(_read_text(root / "Makefile") or ""):
        return None
    steps = (
        Step("Check the toolchain", ("make --version",)),
        Step("Run the tests", ("make test",)),
    )
    return Quickstart("make", None, "make test", ("Makefile",), steps)


def _read_text(path: Path) -> str | None:
    """Return the UTF-8 text of ``path``, or ``None`` when it cannot be read."""
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
