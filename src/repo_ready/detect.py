"""Root-only, evidence-based project detection.

Only files at the repository root (plus TypeScript test files inside the root
project) are inspected; nested sub-projects and workspaces are not followed.
Manifests are parsed with ``tomllib`` / ``json`` and never executed. Every
classification carries repository-relative POSIX path evidence, and malformed
manifests produce ``FAIL`` findings instead of exceptions.
"""

from __future__ import annotations

import json
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .models import FAIL, WARN, Finding

PYPROJECT = "pyproject.toml"
PACKAGE_JSON = "package.json"
TSCONFIG = "tsconfig.json"
PNPM_LOCK = "pnpm-lock.yaml"
NPM_LOCK = "package-lock.json"
LOCKFILE_MANAGERS = ((NPM_LOCK, "npm"), (PNPM_LOCK, "pnpm"))
REQUIREMENTS_LOCK_GLOB = "requirements*.lock"
TS_TEST_SUFFIXES = (".test.ts", ".spec.ts")
GO_MOD = "go.mod"
GO_SUM = "go.sum"
CARGO_TOML = "Cargo.toml"
CARGO_LOCK = "Cargo.lock"
_SKIPPED_DIRS = frozenset({"node_modules"})


@dataclass(frozen=True)
class Classification:
    """A detected property of the root project and the paths proving it."""

    name: str
    evidence: tuple[str, ...]


@dataclass(frozen=True)
class Detection:
    python: Classification | None = None
    node: Classification | None = None
    typescript: Classification | None = None
    package_manager: Classification | None = None
    findings: tuple[Finding, ...] = ()
    pyproject: dict[str, Any] | None = None
    package_json: dict[str, Any] | None = None
    go: Classification | None = None
    rust: Classification | None = None


def load_pyproject(root: Path) -> tuple[dict[str, Any] | None, Finding | None]:
    """Parse the root ``pyproject.toml``; return ``(None, None)`` if absent."""
    path = root / PYPROJECT
    if not path.is_file():
        return None, None
    try:
        with path.open("rb") as handle:
            return tomllib.load(handle), None
    except (OSError, ValueError) as exc:
        return None, Finding(
            "detect.pyproject_invalid", FAIL, f"{PYPROJECT} is not valid TOML: {exc}", (PYPROJECT,)
        )


def load_package_json(root: Path) -> tuple[dict[str, Any] | None, Finding | None]:
    """Parse the root ``package.json``; return ``(None, None)`` if absent."""
    path = root / PACKAGE_JSON
    if not path.is_file():
        return None, None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, Finding(
            "detect.package_json_invalid",
            FAIL,
            f"{PACKAGE_JSON} is not valid JSON: {exc}",
            (PACKAGE_JSON,),
        )
    if not isinstance(data, dict):
        return None, Finding(
            "detect.package_json_invalid",
            FAIL,
            f"{PACKAGE_JSON} must contain a JSON object",
            (PACKAGE_JSON,),
        )
    return data, None


def detect(root: str | os.PathLike[str]) -> Detection:
    """Classify the project rooted at ``root`` without executing anything."""
    root = Path(root)
    findings: list[Finding] = []

    pyproject, error = load_pyproject(root)
    if error:
        findings.append(error)
    python = _detect_python(root)

    package_json, error = load_package_json(root)
    if error:
        findings.append(error)
    node = Classification("node", (PACKAGE_JSON,)) if (root / PACKAGE_JSON).is_file() else None

    typescript = package_manager = None
    if node:
        typescript = _detect_typescript(root, package_json)
        package_manager, ambiguity = _detect_package_manager(root)
        if ambiguity:
            findings.append(ambiguity)

    return Detection(
        python=python,
        node=node,
        typescript=typescript,
        package_manager=package_manager,
        findings=tuple(sorted(findings, key=Finding.sort_key)),
        pyproject=pyproject,
        package_json=package_json,
        go=_detect_manifest(root, "go", GO_MOD, GO_SUM),
        rust=_detect_manifest(root, "rust", CARGO_TOML, CARGO_LOCK),
    )


def _detect_manifest(
    root: Path, name: str, manifest: str, lockfile: str
) -> Classification | None:
    """Classify ``name`` when the root ``manifest`` exists, citing ``lockfile`` if present."""
    if not (root / manifest).is_file():
        return None
    evidence = [manifest]
    if (root / lockfile).is_file():
        evidence.append(lockfile)
    return Classification(name, tuple(evidence))


def _detect_python(root: Path) -> Classification | None:
    evidence = [PYPROJECT] if (root / PYPROJECT).is_file() else []
    evidence += sorted(p.name for p in root.glob(REQUIREMENTS_LOCK_GLOB) if p.is_file())
    return Classification("python", tuple(evidence)) if evidence else None


def _detect_typescript(root: Path, package_json: dict[str, Any] | None) -> Classification | None:
    evidence = []
    if (root / TSCONFIG).is_file():
        evidence.append(TSCONFIG)
    if package_json and _declares_typescript(package_json):
        evidence.append(PACKAGE_JSON)
    evidence += _ts_test_files(root)
    return Classification("typescript", tuple(evidence)) if evidence else None


def _declares_typescript(package_json: dict[str, Any]) -> bool:
    for section in ("dependencies", "devDependencies"):
        deps = package_json.get(section)
        if isinstance(deps, dict) and "typescript" in deps:
            return True
    return False


def _ts_test_files(root: Path) -> list[str]:
    """Find ``*.test.ts`` / ``*.spec.ts`` files in the root project, skipping
    ``node_modules``, hidden directories and nested packages."""
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        current = Path(dirpath)
        dirnames[:] = sorted(
            name
            for name in dirnames
            if name not in _SKIPPED_DIRS
            and not name.startswith(".")
            and not (current / name / PACKAGE_JSON).exists()
        )
        found += [
            (current / name).relative_to(root).as_posix()
            for name in filenames
            if name.endswith(TS_TEST_SUFFIXES)
        ]
    return sorted(found)


def lock_managers(root: Path) -> tuple[Classification, ...]:
    """Return one package-manager classification per root lockfile, sorted by name."""
    return tuple(
        Classification(manager, (lockfile,))
        for lockfile, manager in LOCKFILE_MANAGERS
        if (root / lockfile).is_file()
    )


def _detect_package_manager(root: Path) -> tuple[Classification | None, Finding | None]:
    managers = lock_managers(root)
    if len(managers) > 1:
        lockfiles = tuple(path for manager in managers for path in manager.evidence)
        return None, Finding(
            "detect.lock_manager_ambiguous",
            WARN,
            f"multiple lockfiles exist ({', '.join(lockfiles)}); package manager is ambiguous",
            lockfiles,
        )
    return (managers[0] if managers else None), None
