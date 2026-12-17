"""Deterministic CI & contributor setup cookbook generation.

``generate_setup_cookbook`` inspects root manifests (``pyproject.toml`` /
``requirements.lock``, ``package.json`` / ``package-lock.json`` /
``pnpm-workspace.yaml``, ``go.mod`` and ``Cargo.toml``) and renders a
``CONTRIBUTING.md`` setup section plus a minimal GitHub Actions workflow.
Manifests are parsed, never executed; malformed manifests are treated as empty
so generation never raises. Identical repository trees yield identical output.
"""

from __future__ import annotations

import json
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PYPROJECT = "pyproject.toml"
REQUIREMENTS_LOCK = "requirements.lock"
PACKAGE_JSON = "package.json"
NPM_LOCK = "package-lock.json"
PNPM_LOCK = "pnpm-lock.yaml"
PNPM_WORKSPACE = "pnpm-workspace.yaml"
GO_MOD = "go.mod"
GO_SUM = "go.sum"
CARGO_TOML = "Cargo.toml"
CARGO_LOCK = "Cargo.lock"

DEFAULT_PYTHON = "3.12"
DEFAULT_NODE = "20"
DEFAULT_RUST = "stable"
RUNNER = "ubuntu-24.04"

# Third-party actions are pinned to full commit SHAs (tag kept as a comment).
CHECKOUT_ACTION = "actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683 # v4.2.2"
SETUP_PYTHON_ACTION = "actions/setup-python@0b93645e9fea7318ecaed2b359559ac225c90a2b # v5.3.0"
SETUP_NODE_ACTION = "actions/setup-node@39370e3970a6d050c480ffad4ff0ed4d3fdee5af # v4.1.0"
SETUP_GO_ACTION = "actions/setup-go@3041bf56c941b39c61721a86cd11f3bb1338122a # v5.2.0"

_VERSION = re.compile(r"\d+(?:\.\d+)*")
_GO_DIRECTIVE = re.compile(r"^\s*go\s+(\d+(?:\.\d+)*)\s*$", re.MULTILINE)


@dataclass(frozen=True)
class SetupAction:
    """A pinned ``uses:`` step and its ``with:`` inputs."""

    uses: str
    inputs: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class Recipe:
    """Reproducible setup instructions for one detected ecosystem."""

    job_id: str
    title: str
    toolchain: str
    evidence: tuple[str, ...]
    setup: tuple[SetupAction, ...]
    install: tuple[str, ...]
    test: tuple[str, ...]
    notes: tuple[str, ...] = ()


def generate_setup_cookbook(repo_root: Path) -> dict[str, str]:
    """Return ``contributing_md`` and ``github_actions_yml`` for ``repo_root``."""
    root = Path(repo_root)
    recipes = [
        recipe
        for recipe in (_python(root), _node(root), _go(root), _rust(root))
        if recipe is not None
    ]
    return {
        "contributing_md": _render_markdown(recipes),
        "github_actions_yml": _render_workflow(recipes),
    }


def _python(root: Path) -> Recipe | None:
    pyproject_path = root / PYPROJECT
    lock_path = root / REQUIREMENTS_LOCK
    if not pyproject_path.is_file() and not lock_path.is_file():
        return None
    pyproject = _load_toml(pyproject_path)
    project = _table(pyproject, "project")
    version = _lower_bound(project.get("requires-python"), DEFAULT_PYTHON)
    evidence = _present(root, PYPROJECT, REQUIREMENTS_LOCK)
    install = []
    notes = []
    if lock_path.is_file():
        lock_text = _read_text(lock_path)
        hashes = " --require-hashes" if "--hash=" in lock_text else ""
        install.append(f"python -m pip install{hashes} -r {REQUIREMENTS_LOCK}")
        uses_pytest = "pytest" in lock_text
    else:
        notes.append(f"No {REQUIREMENTS_LOCK} found; dependencies are not pinned.")
        uses_pytest = "pytest" in _read_text(pyproject_path)
    if pyproject_path.is_file():
        install.append("python -m pip install --no-deps -e .")
    test = "python -m pytest -q" if uses_pytest else "python -m unittest discover -s tests"
    return Recipe(
        job_id="python",
        title="Python",
        toolchain=f"Python {version}",
        evidence=evidence,
        setup=(SetupAction(SETUP_PYTHON_ACTION, (("python-version", f'"{version}"'),)),),
        install=tuple(install),
        test=(test,),
        notes=tuple(notes),
    )


def _node(root: Path) -> Recipe | None:
    package_path = root / PACKAGE_JSON
    if not package_path.is_file():
        return None
    package = _load_json(package_path)
    version = _lower_bound(_table(package, "engines").get("node"), DEFAULT_NODE)
    has_test = isinstance(_table(package, "scripts").get("test"), str)
    manager = package.get("packageManager")
    is_pnpm = (
        (root / PNPM_WORKSPACE).is_file()
        or (root / PNPM_LOCK).is_file()
        or (isinstance(manager, str) and manager.startswith("pnpm@"))
    )
    lock = PNPM_LOCK if is_pnpm else NPM_LOCK
    locked = (root / lock).is_file()
    evidence = _present(root, PACKAGE_JSON, NPM_LOCK, PNPM_LOCK, PNPM_WORKSPACE)
    notes = [] if locked else [f"No {lock} found; dependencies are not pinned."]
    if not has_test:
        notes.append(f"No `test` script in {PACKAGE_JSON}; add one to run tests in CI.")
    if is_pnpm:
        install = ("corepack enable", "pnpm install --frozen-lockfile" if locked else "pnpm install")
        test = ("pnpm test",) if has_test else ()
    else:
        install = ("npm ci" if locked else "npm install",)
        test = ("npm test",) if has_test else ()
    return Recipe(
        job_id="node",
        title="Node.js (pnpm)" if is_pnpm else "Node.js (npm)",
        toolchain=f"Node.js {version}",
        evidence=evidence,
        setup=(SetupAction(SETUP_NODE_ACTION, (("node-version", f'"{version}"'),)),),
        install=install,
        test=test,
        notes=tuple(notes),
    )


def _go(root: Path) -> Recipe | None:
    go_mod = root / GO_MOD
    if not go_mod.is_file():
        return None
    match = _GO_DIRECTIVE.search(_read_text(go_mod))
    locked = (root / GO_SUM).is_file()
    install = ("go mod download", "go mod verify") if locked else ("go mod download",)
    notes = () if locked else (f"No {GO_SUM} found; module checksums are not pinned.",)
    return Recipe(
        job_id="go",
        title="Go",
        toolchain=f"Go {match.group(1)}" if match else f"Go (from {GO_MOD})",
        evidence=_present(root, GO_MOD, GO_SUM),
        setup=(SetupAction(SETUP_GO_ACTION, (("go-version-file", GO_MOD),)),),
        install=install,
        test=("go test ./...",),
        notes=notes,
    )


def _rust(root: Path) -> Recipe | None:
    cargo_toml = root / CARGO_TOML
    if not cargo_toml.is_file():
        return None
    cargo = _load_toml(cargo_toml)
    workspace_package = _table(_table(cargo, "workspace"), "package")
    rust_version = _table(cargo, "package").get("rust-version") or workspace_package.get(
        "rust-version"
    )
    toolchain = _lower_bound(rust_version, DEFAULT_RUST)
    locked = (root / CARGO_LOCK).is_file()
    flag = " --locked" if locked else ""
    return Recipe(
        job_id="rust",
        title="Rust",
        toolchain=f"Rust {toolchain}",
        evidence=_present(root, CARGO_TOML, CARGO_LOCK),
        setup=(),
        install=(
            f"rustup toolchain install {toolchain} --profile minimal",
            f"rustup default {toolchain}",
            f"cargo fetch{flag}",
        ),
        test=(f"cargo test{flag}",),
        notes=() if locked else (f"No {CARGO_LOCK} found; dependencies are not pinned.",),
    )


def _render_markdown(recipes: list[Recipe]) -> str:
    lines = [
        "# Contributing",
        "",
        "## Development setup",
        "",
        "Run these commands from the repository root to reproduce the CI environment.",
        "",
    ]
    if not recipes:
        lines += [
            "No supported ecosystem manifest (pyproject.toml, package.json, go.mod, "
            "Cargo.toml) was detected; there are no setup steps to run.",
            "",
        ]
    for recipe in recipes:
        lines += [
            f"### {recipe.title}",
            "",
            f"- Toolchain: {recipe.toolchain}",
            f"- Detected from: {', '.join(f'`{path}`' for path in recipe.evidence)}",
            *(f"- Note: {note}" for note in recipe.notes),
            "",
            "Install:",
            "",
            "```sh",
            *recipe.install,
            "```",
            "",
        ]
        if recipe.test:
            lines += ["Test:", "", "```sh", *recipe.test, "```", ""]
    return "\n".join(lines).rstrip("\n") + "\n"


def _render_workflow(recipes: list[Recipe]) -> str:
    lines = [
        "name: CI",
        "",
        "on:",
        "  push:",
        "    branches: [main]",
        "  pull_request:",
        "",
        "permissions:",
        "  contents: read",
        "",
        "jobs:",
    ]
    if not recipes:
        lines += [
            "  noop:",
            f"    runs-on: {RUNNER}",
            "    steps:",
            "      - run: echo \"No supported ecosystem detected.\"",
        ]
    for recipe in recipes:
        lines += [
            f"  {recipe.job_id}:",
            f"    runs-on: {RUNNER}",
            "    steps:",
            f"      - uses: {CHECKOUT_ACTION}",
            "        with:",
            "          persist-credentials: false",
        ]
        for action in recipe.setup:
            lines += [f"      - uses: {action.uses}", "        with:"]
            lines += [f"          {key}: {value}" for key, value in action.inputs]
        lines += [f"      - run: {command}" for command in (*recipe.install, *recipe.test)]
    return "\n".join(lines) + "\n"


def _lower_bound(spec: Any, default: str) -> str:
    """Return the first version number in a constraint such as ``">=3.11"``."""
    match = _VERSION.search(spec) if isinstance(spec, str) else None
    return match.group(0) if match else default


def _present(root: Path, *names: str) -> tuple[str, ...]:
    return tuple(name for name in names if (root / name).is_file())


def _table(data: dict[str, Any], key: str) -> dict[str, Any]:
    value = data.get(key)
    return value if isinstance(value, dict) else {}


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ""


def _load_toml(path: Path) -> dict[str, Any]:
    try:
        return tomllib.loads(_read_text(path))
    except tomllib.TOMLDecodeError:
        return {}


def _load_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(_read_text(path))
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}
