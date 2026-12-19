"""Per-package readiness scoring for Python, TypeScript and Go monorepos.

Workspace members are found with :func:`repo_ready.workspaces.discover_workspaces`
(``pyproject.toml`` ``[tool.uv.workspace]``, ``pnpm-workspace.yaml``,
``package.json`` ``workspaces`` and ``go.work``).  Each Python, Node and Go member
is scored from local signals only: a README, test files, and an
ecosystem-specific test/build setup.  Node members are reported as
``typescript`` when they have a ``tsconfig.json`` or depend on ``typescript``
and as ``javascript`` otherwise.  Every package also gets an ``allowed_paths``
template that confines edits to its own directory.

The scan never executes code, never follows directory symlinks and ignores
files that belong to nested members or to vendored/generated directories, so
results depend only on repository contents and are stable across runs.
"""

from __future__ import annotations

import json
import os
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from repo_ready.workspaces import WorkspaceMember, discover_workspaces

_SCANNED_ECOSYSTEMS = frozenset({"go", "node", "python"})
_SKIP_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".mypy_cache",
        ".pytest_cache",
        ".tox",
        ".venv",
        "__pycache__",
        "build",
        "dist",
        "node_modules",
        "vendor",
        "venv",
    }
)
_NPM_DEFAULT_TEST = "no test specified"
_PY_TEST = re.compile(r"(?:test_.*|.*_test)\.py")
_JS_TEST = re.compile(r".+\.(?:test|spec)\.[cm]?[jt]sx?")
_JS_SOURCE = re.compile(r".+\.[cm]?[jt]sx?")
_GO_TEST = re.compile(r".+_test\.go")
_GO_DIRECTIVE = re.compile(r"^\s*go\s+\d+\.\d+", re.MULTILINE)


@dataclass(frozen=True)
class PackageReadiness:
    """Readiness of one workspace package.

    ``score`` is the percentage (0-100) of the ecosystem's checks that pass;
    ``present`` and ``missing`` hold the sorted check names.
    """

    ecosystem: str
    name: str
    path: str
    manifest: str
    score: int
    present: tuple[str, ...]
    missing: tuple[str, ...]
    allowed_paths: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ecosystem": self.ecosystem,
            "name": self.name,
            "path": self.path,
            "manifest": self.manifest,
            "score": self.score,
            "present": list(self.present),
            "missing": list(self.missing),
            "allowed_paths": list(self.allowed_paths),
        }


@dataclass(frozen=True)
class MonorepoScan:
    """All scored packages, sorted by ``(path, ecosystem)``."""

    packages: tuple[PackageReadiness, ...]

    @property
    def is_monorepo(self) -> bool:
        """Whether the repository declares at least two packages."""
        return len(self.packages) >= 2

    @property
    def ecosystems(self) -> tuple[str, ...]:
        return tuple(sorted({package.ecosystem for package in self.packages}))

    @property
    def score(self) -> int:
        """Rounded mean package score, ``0`` when there are no packages."""
        if not self.packages:
            return 0
        return round(sum(package.score for package in self.packages) / len(self.packages))

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_monorepo": self.is_monorepo,
            "ecosystems": list(self.ecosystems),
            "score": self.score,
            "packages": [package.to_dict() for package in self.packages],
        }


def scan_monorepo(repo_root: Path) -> MonorepoScan:
    """Discover workspace packages under ``repo_root`` and score each one."""
    root = Path(repo_root).resolve()
    members = [m for m in discover_workspaces(root) if m.ecosystem in _SCANNED_ECOSYSTEMS]
    member_paths = {member.root_relpath for member in members}
    packages = []
    for member in members:
        nested = {path for path in member_paths if _is_below(path, member.root_relpath)}
        packages.append(_assess(root, member, nested))
    packages.sort(key=lambda package: (package.path, package.ecosystem))
    return MonorepoScan(tuple(packages))


def allowed_paths_template(package_path: str) -> tuple[str, ...]:
    """Return the glob patterns a task scoped to ``package_path`` may edit."""
    return ("**",) if package_path == "." else (f"{package_path}/**",)


def _assess(root: Path, member: WorkspaceMember, nested: set[str]) -> PackageReadiness:
    files = _package_files(root, member.root_relpath, nested)
    manifest = _read(root / member.manifest_relpath)
    if member.ecosystem == "python":
        ecosystem, checks = "python", _python_checks(files, _load_toml(manifest))
    elif member.ecosystem == "go":
        ecosystem, checks = "go", _go_checks(files, manifest or "")
    else:
        ecosystem, checks = _node_checks(files, _load_json(manifest))
    checks["readme"] = any(
        len(parts) == 1 and parts[0].lower().startswith("readme") for parts in files
    )
    present = tuple(sorted(name for name, ok in checks.items() if ok))
    missing = tuple(sorted(name for name, ok in checks.items() if not ok))
    return PackageReadiness(
        ecosystem=ecosystem,
        name=member.name,
        path=member.root_relpath,
        manifest=member.manifest_relpath,
        score=round(100 * len(present) / len(checks)),
        present=present,
        missing=missing,
        allowed_paths=allowed_paths_template(member.root_relpath),
    )


def _python_checks(files: list[tuple[str, ...]], pyproject: dict[str, Any]) -> dict[str, bool]:
    tool = pyproject.get("tool")
    return {
        "build_system": isinstance(pyproject.get("build-system"), dict),
        "test_config": (isinstance(tool, dict) and "pytest" in tool) or ("pytest.ini",) in files,
        "tests": any(_PY_TEST.fullmatch(parts[-1]) for parts in files),
    }


def _node_checks(
    files: list[tuple[str, ...]], package_json: dict[str, Any]
) -> tuple[str, dict[str, bool]]:
    scripts = _dict(package_json.get("scripts"))
    test_script = scripts.get("test")
    checks = {
        "test_script": isinstance(test_script, str)
        and bool(test_script.strip())
        and _NPM_DEFAULT_TEST not in test_script,
        "tests": any(
            _JS_TEST.fullmatch(parts[-1])
            or ("__tests__" in parts[:-1] and _JS_SOURCE.fullmatch(parts[-1]))
            for parts in files
        ),
    }
    has_tsconfig = ("tsconfig.json",) in files
    depends_on_typescript = any(
        "typescript" in _dict(package_json.get(key))
        for key in ("dependencies", "devDependencies")
    )
    if not (has_tsconfig or depends_on_typescript):
        return "javascript", checks
    checks["tsconfig"] = has_tsconfig
    return "typescript", checks


def _go_checks(files: list[tuple[str, ...]], go_mod: str) -> dict[str, bool]:
    return {
        "go_directive": bool(_GO_DIRECTIVE.search(go_mod)),
        "tests": any(_GO_TEST.fullmatch(parts[-1]) for parts in files),
    }


def _package_files(root: Path, relpath: str, nested: set[str]) -> list[tuple[str, ...]]:
    """Return sorted path parts (relative to the package) of the package's files."""
    package_dir = root / relpath
    files: list[tuple[str, ...]] = []
    for dirpath, dirnames, filenames in os.walk(package_dir):
        rel_dir = Path(dirpath).relative_to(package_dir).parts
        dirnames[:] = [
            name
            for name in dirnames
            if name not in _SKIP_DIRS
            and PurePosixPath(relpath, *rel_dir, name).as_posix() not in nested
        ]
        files.extend((*rel_dir, name) for name in filenames)
    return sorted(files)


def _is_below(path: str, parent: str) -> bool:
    if path == parent:
        return False
    return parent == "." or PurePosixPath(path).is_relative_to(parent)


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def _load_json(text: str | None) -> dict[str, Any]:
    try:
        return _dict(json.loads(text)) if text is not None else {}
    except ValueError:
        return {}


def _load_toml(text: str | None) -> dict[str, Any]:
    try:
        return tomllib.loads(text) if text is not None else {}
    except tomllib.TOMLDecodeError:
        return {}


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}
