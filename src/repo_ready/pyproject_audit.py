"""Audit a repository's ``pyproject.toml`` metadata.

``audit_pyproject`` reads ``root/pyproject.toml`` with :mod:`tomllib` and
checks two things:

- the required fields are present and well typed: ``[project]`` ``name``,
  ``version``, ``requires-python`` and ``license`` (PEP 621), and a
  ``[build-system]`` table with a ``requires`` list (PEP 518).  ``version``,
  ``requires-python`` and ``license`` also count as present when listed in
  ``project.dynamic``;
- every version specifier in ``requires-python``, ``project.dependencies``,
  ``project.optional-dependencies`` and ``build-system.requires`` has both a
  lower and an upper bound.  ``==``, ``===`` and ``~=`` bound both sides,
  ``>=``/``>`` only the lower side, ``<=``/``<`` only the upper side and
  ``!=`` neither.  Direct references (``name @ url``) are treated as pinned.

Results are plain dicts listed in document order, so the same file always
produces identical output.  Only the Python standard library is used.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import Any

__all__ = ["DYNAMIC_FIELDS", "PYPROJECT", "REQUIRED_FIELDS", "audit_pyproject", "specifier_bounds"]

PYPROJECT = "pyproject.toml"

# Field names reported in ``missing_fields``, in the order they are checked.
REQUIRED_FIELDS = ("name", "version", "requires-python", "license", "build-system")

# Required ``[project]`` fields that PEP 621 allows a backend to fill in.
DYNAMIC_FIELDS: frozenset[str] = frozenset({"version", "requires-python", "license"})

_REQUIREMENT = re.compile(r"^\s*([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*(?:\[[^\]]*\])?\s*(.*)$")
_SPECIFIER = re.compile(r"^\s*(~=|===|==|!=|<=|>=|<|>)\s*([^\s,;]+)\s*$")

_BOUNDS = {
    "==": (True, True),
    "===": (True, True),
    "~=": (True, True),
    ">=": (True, False),
    ">": (True, False),
    "<=": (False, True),
    "<": (False, True),
    "!=": (False, False),
}


def _finding(rule_id: str, field: str, message: str, requirement: str | None = None) -> dict:
    return {"rule_id": rule_id, "field": field, "requirement": requirement, "message": message}


def specifier_bounds(specifiers: str) -> tuple[bool, bool] | None:
    """Return ``(has_lower, has_upper)`` for a comma-separated specifier set.

    An empty string has neither bound.  Returns ``None`` when any clause is
    not a valid PEP 440 comparison.
    """
    lower = upper = False
    text = specifiers.strip()
    if not text:
        return False, False
    for clause in text.split(","):
        match = _SPECIFIER.match(clause)
        if not match:
            return None
        clause_lower, clause_upper = _BOUNDS[match.group(1)]
        lower = lower or clause_lower
        upper = upper or clause_upper
    return lower, upper


def _check_bounds(field: str, requirement: str, specifiers: str, findings: list[dict]) -> None:
    bounds = specifier_bounds(specifiers)
    if bounds is None:
        findings.append(_finding("invalid-specifier", field, f"unparseable version specifier in {field}", requirement))
        return
    has_lower, has_upper = bounds
    if not has_lower:
        findings.append(_finding("no-lower-bound", field, f"no lower version bound in {field}", requirement))
    if not has_upper:
        findings.append(_finding("no-upper-bound", field, f"no upper version bound in {field}", requirement))


def _check_requirement(field: str, requirement: Any, findings: list[dict]) -> None:
    if not isinstance(requirement, str):
        findings.append(_finding("invalid-field", field, f"{field} entries must be strings"))
        return
    match = _REQUIREMENT.match(requirement)
    if not match:
        findings.append(_finding("invalid-specifier", field, f"unparseable requirement in {field}", requirement))
        return
    rest = match.group(2).strip()
    if rest.startswith("@"):
        return
    specifiers = rest.split(";", 1)[0].strip()
    if specifiers.startswith("(") and specifiers.endswith(")"):
        specifiers = specifiers[1:-1]
    _check_bounds(field, requirement, specifiers, findings)


def _check_requirement_list(field: str, value: Any, findings: list[dict]) -> None:
    if value is None:
        return
    if not isinstance(value, list):
        findings.append(_finding("invalid-field", field, f"{field} must be an array of strings"))
        return
    for requirement in value:
        _check_requirement(field, requirement, findings)


def _valid_license(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, dict):
        return isinstance(value.get("text"), str) or isinstance(value.get("file"), str)
    return False


def _check_required(project: dict, build_system: Any, findings: list[dict]) -> list[str]:
    dynamic = project.get("dynamic", [])
    if not isinstance(dynamic, list):
        dynamic = []
    validators = {
        "name": lambda value: isinstance(value, str) and bool(value.strip()),
        "version": lambda value: isinstance(value, str) and bool(value.strip()),
        "requires-python": lambda value: isinstance(value, str),
        "license": _valid_license,
    }
    missing: list[str] = []
    for name, is_valid in validators.items():
        if name not in project:
            if not (name in DYNAMIC_FIELDS and name in dynamic):
                missing.append(name)
                findings.append(_finding("missing-field", f"project.{name}", f"project.{name} is required"))
        elif not is_valid(project[name]):
            findings.append(_finding("invalid-field", f"project.{name}", f"project.{name} has an invalid value"))

    if not isinstance(build_system, dict) or "requires" not in build_system:
        missing.append("build-system")
        findings.append(_finding("missing-field", "build-system", "[build-system] with a requires list is required"))
    return missing


def audit_pyproject(root: str | Path) -> dict:
    """Audit ``root/pyproject.toml``.

    Returns a dict with:

    - ``pyproject_present``: whether ``pyproject.toml`` exists at the root
    - ``parse_error``: true when the file is not valid TOML (no other checks run)
    - ``missing_fields``: entries of ``REQUIRED_FIELDS`` that are absent
    - ``findings``: ``{"rule_id", "field", "requirement", "message"}`` per
      problem, where ``rule_id`` is one of ``missing-pyproject``,
      ``invalid-toml``, ``missing-field``, ``invalid-field``,
      ``invalid-specifier``, ``no-lower-bound`` or ``no-upper-bound`` and
      ``requirement`` is the offending specifier string, if any
    - ``ok``: true when there are no findings
    """
    root = Path(root)
    if not root.is_dir():
        raise NotADirectoryError(f"not a directory: {root}")

    path = root / PYPROJECT
    result: dict = {
        "pyproject_present": path.is_file(),
        "parse_error": False,
        "missing_fields": [],
        "findings": [],
        "ok": False,
    }
    if not result["pyproject_present"]:
        result["missing_fields"] = list(REQUIRED_FIELDS)
        result["findings"].append(_finding("missing-pyproject", PYPROJECT, f"{PYPROJECT} not found"))
        return result

    try:
        data = tomllib.loads(path.read_text(encoding="utf-8", errors="replace"))
    except tomllib.TOMLDecodeError:
        result["parse_error"] = True
        result["findings"].append(_finding("invalid-toml", PYPROJECT, f"{PYPROJECT} is not valid TOML"))
        return result

    findings: list[dict] = result["findings"]
    project = data.get("project")
    if not isinstance(project, dict):
        project = {}
    build_system = data.get("build-system")
    result["missing_fields"] = _check_required(project, build_system, findings)

    requires_python = project.get("requires-python")
    if isinstance(requires_python, str):
        _check_bounds("project.requires-python", requires_python, requires_python, findings)
    _check_requirement_list("project.dependencies", project.get("dependencies"), findings)

    optional = project.get("optional-dependencies")
    if isinstance(optional, dict):
        for extra, requirements in optional.items():
            _check_requirement_list(f"project.optional-dependencies.{extra}", requirements, findings)
    elif optional is not None:
        findings.append(
            _finding("invalid-field", "project.optional-dependencies", "project.optional-dependencies must be a table")
        )

    if isinstance(build_system, dict):
        _check_requirement_list("build-system.requires", build_system.get("requires"), findings)

    result["ok"] = not findings
    return result
