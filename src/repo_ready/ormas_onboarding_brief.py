"""Generate a concise ``ORMAS_READY.md`` onboarding brief for a repository.

Pure standard library.  :func:`build_brief` inspects only root-level files
under ``root`` (manifests are parsed, never executed) and returns a
JSON-serializable dict with deterministic ordering:

- ``verify_command``: the first match of pytest (``pyproject.toml`` plus a
  ``tests``/``test`` directory), the ``test`` script of ``package.json`` (run
  with pnpm, yarn or npm depending on the lockfile), ``go test ./...``,
  ``cargo test`` or ``make test``; ``None`` when nothing is detected.  A
  ``src`` layout without ``tool.pytest.ini_options.pythonpath`` gets a
  ``PYTHONPATH=src`` prefix.
- ``allowed_paths``: conventional source and test directories that exist,
  as ``dir/**`` globs.
- ``runtime_hints``: declared interpreter/toolchain versions and lockfiles.
- ``blockers``: problems that stop onboarding, such as malformed manifests or
  a missing verify command.

Approved terminology is used throughout: a repository is a *public repo* or a
*private repo*, and review-backed jobs are *Graded*.  :func:`render_brief`
turns the dict into Markdown and :func:`write_brief` saves it to
``ORMAS_READY.md``.
"""

from __future__ import annotations

import json
import os
import re
import tomllib
from pathlib import Path
from typing import Any

__all__ = ["BRIEF_FILENAME", "build_brief", "render_brief", "write_brief"]

BRIEF_FILENAME = "ORMAS_READY.md"
VISIBILITY_LABELS = {"public": "public repo", "private": "private repo"}
SOURCE_DIRS = ("src", "lib", "pkg", "cmd", "internal", "app")
TEST_DIRS = ("tests", "test", "__tests__")
LOCKFILES = (
    "Cargo.lock",
    "go.sum",
    "package-lock.json",
    "pnpm-lock.yaml",
    "poetry.lock",
    "uv.lock",
    "yarn.lock",
)
_NPM_PLACEHOLDER_TEST = "no test specified"
_MAKE_TEST_RE = re.compile(r"^test\s*:(?!=)", re.MULTILINE)
_GO_VERSION_RE = re.compile(r"^go\s+(\S+)\s*$", re.MULTILINE)


def _load_toml(root: Path, name: str, blockers: list[str]) -> dict[str, Any] | None:
    path = root / name
    if not path.is_file():
        return None
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        blockers.append(f"{name} could not be parsed as TOML")
        return None


def _load_package_json(root: Path, blockers: list[str]) -> dict[str, Any] | None:
    path = root / "package.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        data = None
    if not isinstance(data, dict):
        blockers.append("package.json could not be parsed as a JSON object")
        return None
    return data


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ""


def _first_line(path: Path) -> str | None:
    for line in _read_text(path).splitlines():
        text = line.split("#", 1)[0].strip()
        if text:
            return text
    return None


def _node_runner(root: Path) -> str:
    if (root / "pnpm-lock.yaml").is_file():
        return "pnpm"
    if (root / "yarn.lock").is_file():
        return "yarn"
    return "npm"


def _pytest_command(root: Path, pyproject: dict[str, Any]) -> str:
    options: Any = pyproject
    for key in ("tool", "pytest", "ini_options"):
        options = options.get(key) if isinstance(options, dict) else None
    has_pythonpath = isinstance(options, dict) and "pythonpath" in options
    if (root / "src").is_dir() and not has_pythonpath:
        return "PYTHONPATH=src pytest -q"
    return "pytest -q"


def _verify_command(
    root: Path, pyproject: dict[str, Any] | None, package_json: dict[str, Any] | None
) -> str | None:
    if pyproject is not None and any((root / name).is_dir() for name in TEST_DIRS):
        return _pytest_command(root, pyproject)
    scripts = package_json.get("scripts") if package_json else None
    test_script = scripts.get("test") if isinstance(scripts, dict) else None
    if isinstance(test_script, str) and test_script.strip():
        if _NPM_PLACEHOLDER_TEST not in test_script:
            return f"{_node_runner(root)} test"
    if (root / "go.mod").is_file():
        return "go test ./..."
    if (root / "Cargo.toml").is_file():
        return "cargo test"
    if _MAKE_TEST_RE.search(_read_text(root / "Makefile")):
        return "make test"
    return None


def _runtime_hints(
    root: Path, pyproject: dict[str, Any] | None, package_json: dict[str, Any] | None
) -> list[str]:
    hints: list[str] = []
    project = pyproject.get("project") if pyproject else None
    requires_python = project.get("requires-python") if isinstance(project, dict) else None
    if isinstance(requires_python, str) and requires_python.strip():
        hints.append(f"Python {requires_python.strip()} (pyproject.toml requires-python)")
    python_pin = _first_line(root / ".python-version")
    if python_pin:
        hints.append(f"Python {python_pin} (.python-version)")
    engines = package_json.get("engines") if package_json else None
    node_engine = engines.get("node") if isinstance(engines, dict) else None
    if isinstance(node_engine, str) and node_engine.strip():
        hints.append(f"Node {node_engine.strip()} (package.json engines.node)")
    node_pin = _first_line(root / ".nvmrc")
    if node_pin:
        hints.append(f"Node {node_pin} (.nvmrc)")
    go_version = _GO_VERSION_RE.search(_read_text(root / "go.mod"))
    if go_version:
        hints.append(f"Go {go_version.group(1)} (go.mod)")
    for name in ("rust-toolchain.toml", "rust-toolchain"):
        if (root / name).is_file():
            hints.append(f"Rust toolchain pinned in {name}")
    lockfiles = sorted(
        [name for name in LOCKFILES if (root / name).is_file()]
        + [path.name for path in root.glob("requirements*.lock") if path.is_file()]
    )
    if lockfiles:
        hints.append("Install dependencies from " + ", ".join(lockfiles))
    else:
        hints.append("No lockfile found; dependency installs may not be reproducible")
    return hints


def build_brief(
    root: str | os.PathLike[str], *, visibility: str = "public", graded: bool = False
) -> dict[str, Any]:
    """Inspect ``root`` and return the onboarding brief as a dict.

    ``visibility`` is ``"public"`` or ``"private"``; ``graded`` marks a Graded
    job, which additionally requires a test directory.
    """
    if visibility not in VISIBILITY_LABELS:
        raise ValueError(f"visibility must be 'public' or 'private', got {visibility!r}")
    root = Path(root)
    blockers: list[str] = []
    pyproject = _load_toml(root, "pyproject.toml", blockers)
    package_json = _load_package_json(root, blockers)

    verify_command = _verify_command(root, pyproject, package_json)
    if verify_command is None:
        blockers.append("No verify command detected; add a test runner configuration")

    present = [name for name in SOURCE_DIRS + TEST_DIRS if (root / name).is_dir()]
    if not present:
        blockers.append("No conventional source or test directories found for allowed_paths")
    if graded and not any(name in present for name in TEST_DIRS):
        blockers.append("Graded jobs need a test directory (tests/, test/ or __tests__/)")

    runtime_hints = _runtime_hints(root, pyproject, package_json)
    if visibility == "private":
        runtime_hints.append("private repo: grant the runner read access before onboarding")

    return {
        "visibility": VISIBILITY_LABELS[visibility],
        "graded": graded,
        "verify_command": verify_command,
        "allowed_paths": [f"{name}/**" for name in present],
        "runtime_hints": runtime_hints,
        "blockers": blockers,
        "ready": not blockers,
    }


def _bullets(items: list[str], empty: str) -> list[str]:
    return [f"- {item}" for item in items] if items else [f"- {empty}"]


def render_brief(brief: dict[str, Any]) -> str:
    """Render a brief from :func:`build_brief` as Markdown."""
    mode = "Graded" if brief["graded"] else "Not Graded"
    status = "ready" if brief["ready"] else "blocked"
    command = brief["verify_command"]
    lines = [
        "# ORMAS onboarding brief",
        "",
        f"- Repository: {brief['visibility']}",
        f"- Mode: {mode}",
        f"- Status: {status}",
        "",
        "## Verify command",
        "",
        f"`{command}`" if command else "_None detected._",
        "",
        "## Recommended allowed_paths",
        "",
        *_bullets([f"`{path}`" for path in brief["allowed_paths"]], "_None found._"),
        "",
        "## Runtime hints",
        "",
        *_bullets(brief["runtime_hints"], "_None._"),
        "",
        "## Blockers",
        "",
        *_bullets(brief["blockers"], "_None._"),
    ]
    return "\n".join(lines) + "\n"


def write_brief(
    root: str | os.PathLike[str], *, visibility: str = "public", graded: bool = False
) -> Path:
    """Build, render and write ``ORMAS_READY.md`` under ``root``; return its path."""
    brief = build_brief(root, visibility=visibility, graded=graded)
    path = Path(root) / BRIEF_FILENAME
    path.write_text(render_brief(brief), encoding="utf-8")
    return path
