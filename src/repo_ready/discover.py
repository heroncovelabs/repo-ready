"""Non-executing, root-only test command discovery.

Candidate commands are derived from root manifests and file layout only; no
discovered command, package manager or other subprocess is ever run.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .detect import PACKAGE_JSON, PYPROJECT, Detection, detect, lock_managers
from .models import WARN, Finding

PYTEST_COMMAND = "python -m pytest -q"
UNITTEST_COMMAND = "python -m unittest discover -s tests -v"
TESTS_DIR = "tests"

_REQUIREMENT_NAME = re.compile(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)")
_PLACEHOLDER_EXIT = re.compile(r"(?:^|&&|;)\s*exit\s+1\s*$")


@dataclass(frozen=True)
class CommandCandidate:
    """A test command for the root project and the paths it was derived from."""

    ecosystem: str
    command: str
    evidence: tuple[str, ...]


@dataclass(frozen=True)
class Discovery:
    commands: tuple[CommandCandidate, ...] = ()
    findings: tuple[Finding, ...] = ()


def discover(root: str | os.PathLike[str], detection: Detection | None = None) -> Discovery:
    """Discover root-level test commands for ``root`` without executing anything.

    Commands are sorted by ``(ecosystem, command)``. A missing command yields a
    ``test.command_missing`` finding listing the paths searched; more than one
    candidate yields a ``test.command_multiple`` finding instead of a silent pick.
    """
    root = Path(root)
    if detection is None:
        detection = detect(root)
    commands: list[CommandCandidate] = []
    findings: list[Finding] = []

    if detection.python:
        candidate = _python_command(root, detection)
        if candidate:
            commands.append(candidate)
        else:
            searched = (*detection.python.evidence, TESTS_DIR)
            findings.append(_missing("python", "no pytest configuration or tests/test_*.py", searched))
    if detection.node:
        node_commands = _node_commands(root, detection.package_json)
        if node_commands:
            commands += node_commands
        else:
            findings.append(_missing("node", "no non-placeholder scripts.test", (PACKAGE_JSON,)))
    if not detection.python and not detection.node:
        findings.append(_missing("any", "no Python or Node project", (PACKAGE_JSON, PYPROJECT)))

    commands.sort(key=lambda c: (c.ecosystem, c.command))
    if len(commands) > 1:
        findings.append(
            Finding(
                "test.command_multiple",
                WARN,
                "multiple root-level test commands: " + "; ".join(c.command for c in commands),
                tuple(path for c in commands for path in c.evidence),
            )
        )
    return Discovery(tuple(commands), tuple(sorted(findings, key=Finding.sort_key)))


def _missing(ecosystem: str, reason: str, searched: tuple[str, ...]) -> Finding:
    return Finding(
        "test.command_missing", WARN, f"no {ecosystem} test command found: {reason}", searched
    )


def _python_command(root: Path, detection: Detection) -> CommandCandidate | None:
    if detection.pyproject and _uses_pytest(detection.pyproject):
        return CommandCandidate("python", PYTEST_COMMAND, (PYPROJECT,))
    test_files = _unittest_files(root)
    if test_files:
        return CommandCandidate("python", UNITTEST_COMMAND, test_files)
    return None


def _uses_pytest(pyproject: dict[str, Any]) -> bool:
    tool = pyproject.get("tool")
    if isinstance(tool, dict) and "pytest" in tool:
        return True
    project = pyproject.get("project")
    project = project if isinstance(project, dict) else {}
    requirement_lists = [project.get("dependencies")]
    for section in (project.get("optional-dependencies"), pyproject.get("dependency-groups")):
        if isinstance(section, dict):
            requirement_lists += section.values()
    return any(
        _requirement_name(item) == "pytest"
        for requirements in requirement_lists
        if isinstance(requirements, list)
        for item in requirements
    )


def _requirement_name(requirement: object) -> str | None:
    if not isinstance(requirement, str):
        return None  # e.g. {include-group = "..."} entries in dependency-groups
    match = _REQUIREMENT_NAME.match(requirement)
    return re.sub(r"[-_.]+", "-", match.group(1)).lower() if match else None


def _unittest_files(root: Path) -> tuple[str, ...]:
    tests = root / TESTS_DIR
    if not tests.is_dir():
        return ()
    return tuple(
        sorted(
            f"{TESTS_DIR}/{path.name}"
            for path in tests.glob("test_*.py")
            if path.is_file() and path.stem.isidentifier()
        )
    )


def _node_commands(root: Path, package_json: dict[str, Any] | None) -> list[CommandCandidate]:
    scripts = (package_json or {}).get("scripts")
    test_script = scripts.get("test") if isinstance(scripts, dict) else None
    if not _is_real_test_script(test_script):
        return []
    managers = lock_managers(root)
    if not managers:
        return [CommandCandidate("node", "npm test", (PACKAGE_JSON,))]
    return [
        CommandCandidate("node", f"{manager.name} test", (PACKAGE_JSON, *manager.evidence))
        for manager in managers
    ]


def _is_real_test_script(script: object) -> bool:
    """Reject missing, empty and ``npm init`` placeholder test scripts."""
    if not isinstance(script, str) or not script.strip():
        return False
    return "no test specified" not in script.lower() and not _PLACEHOLDER_EXIT.search(script)
