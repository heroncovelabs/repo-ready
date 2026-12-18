"""Readiness policy from a root ``.repo-ready.json`` or ``.repo-ready.toml`` file.

A policy tells CI what "ready" means for one repository.  The file holds a
single object (a JSON object or a TOML document) with only these optional
keys:

- ``min_score``: overall score threshold, a number from 0 to 100 (default 0);
- ``category_thresholds``: object mapping non-empty category names to score
  thresholds from 0 to 100;
- ``required_checks``: list of unique, non-empty check names that must pass;
- ``ignore_paths``: list of repository-relative POSIX paths to skip (a path
  also covers everything beneath it).

The keys ``fail_on`` and ``ignore_finding_ids`` belong to
:mod:`repo_ready.config`, which reads the same JSON file; they are accepted
and ignored here.  Any other key is an error.

Validation collects every problem before raising :class:`PolicyConfigError`,
whose ``errors`` are sorted so the same input always fails identically.
Loaded values are normalized and sorted, so equal policies compare equal.
Only the standard library is used.
"""

from __future__ import annotations

import json
import math
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .models import repo_path

__all__ = [
    "JSON_FILE",
    "POLICY_FILES",
    "PolicyConfig",
    "PolicyConfigError",
    "TOML_FILE",
    "load_policy",
    "load_policy_file",
    "parse_policy",
]

JSON_FILE = ".repo-ready.json"
TOML_FILE = ".repo-ready.toml"
POLICY_FILES = (JSON_FILE, TOML_FILE)

MIN_THRESHOLD = 0.0
MAX_THRESHOLD = 100.0

_POLICY_KEYS = ("category_thresholds", "ignore_paths", "min_score", "required_checks")
# Keys owned by ``repo_ready.config`` that may share the JSON file.
_SHARED_KEYS = ("fail_on", "ignore_finding_ids")


class PolicyConfigError(ValueError):
    """Raised when a policy file is unreadable, malformed or invalid."""

    def __init__(self, source: str, errors: list[str]) -> None:
        self.source = source
        self.errors = tuple(sorted(errors))
        super().__init__(f"invalid {source}: " + "; ".join(self.errors))


@dataclass(frozen=True)
class PolicyConfig:
    """A validated, normalized readiness policy."""

    min_score: float = 0.0
    category_thresholds: tuple[tuple[str, float], ...] = ()
    required_checks: tuple[str, ...] = ()
    ignore_paths: tuple[str, ...] = ()

    def threshold_for(self, category: str) -> float:
        """Return the threshold for ``category``, falling back to ``min_score``."""
        return dict(self.category_thresholds).get(category, self.min_score)

    def is_ignored(self, path: str) -> bool:
        """Return whether repository-relative ``path`` is covered by ``ignore_paths``."""
        normalized = repo_path(path)
        return any(
            normalized == ignored or normalized.startswith(ignored + "/")
            for ignored in self.ignore_paths
        )


def load_policy(root: str | Path) -> PolicyConfig:
    """Load the policy file at the root of ``root``.

    Returns the default policy when neither file exists and raises
    :class:`PolicyConfigError` when both exist, since the choice would be
    ambiguous.
    """
    present = [name for name in POLICY_FILES if Path(root, name).is_file()]
    if not present:
        return PolicyConfig()
    if len(present) > 1:
        raise PolicyConfigError(
            "policy", [f"found both {JSON_FILE} and {TOML_FILE}; keep only one"]
        )
    return load_policy_file(Path(root, present[0]))


def load_policy_file(path: str | Path) -> PolicyConfig:
    """Load and validate one policy file, parsed by its ``.json``/``.toml`` suffix."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in (".json", ".toml"):
        raise PolicyConfigError(path.name, ["file must end in .json or .toml"])
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise PolicyConfigError(
            path.name, [f"could not read file: {type(error).__name__}"]
        ) from None
    try:
        data = json.loads(text) if suffix == ".json" else tomllib.loads(text)
    except ValueError as error:
        kind = "JSON" if suffix == ".json" else "TOML"
        raise PolicyConfigError(
            path.name, [f"could not parse {kind}: {type(error).__name__}"]
        ) from None
    return parse_policy(data, source=path.name)


def parse_policy(data: Any, source: str = "policy") -> PolicyConfig:
    """Validate already-parsed policy ``data`` and return a :class:`PolicyConfig`."""
    if not isinstance(data, Mapping):
        raise PolicyConfigError(source, [f"root must be an object, not {_type_name(data)}"])
    errors = [
        f"unknown key {key!r}"
        for key in sorted(set(data) - set(_POLICY_KEYS) - set(_SHARED_KEYS), key=str)
    ]

    min_score = 0.0
    if "min_score" in data:
        threshold_error = _threshold_error("'min_score'", data["min_score"])
        if threshold_error:
            errors.append(threshold_error)
        else:
            min_score = float(data["min_score"])

    category_thresholds: dict[str, float] = {}
    if "category_thresholds" in data:
        value = data["category_thresholds"]
        if not isinstance(value, Mapping):
            errors.append(f"'category_thresholds' must be an object, not {_type_name(value)}")
        else:
            for name, threshold in value.items():
                if not isinstance(name, str) or not name.strip():
                    errors.append("'category_thresholds' names must be non-empty strings")
                    continue
                threshold_error = _threshold_error(f"'category_thresholds' {name!r}", threshold)
                if threshold_error:
                    errors.append(threshold_error)
                else:
                    category_thresholds[name] = float(threshold)

    required_checks: list[str] = []
    if "required_checks" in data:
        string_errors = _string_list_errors("required_checks", data["required_checks"])
        errors.extend(string_errors)
        if not string_errors:
            required_checks = data["required_checks"]
            duplicates = sorted({c for c in required_checks if required_checks.count(c) > 1})
            errors.extend(f"'required_checks' entry {c!r} is duplicated" for c in duplicates)

    ignore_paths: set[str] = set()
    if "ignore_paths" in data:
        string_errors = _string_list_errors("ignore_paths", data["ignore_paths"])
        errors.extend(string_errors)
        if not string_errors:
            for item in data["ignore_paths"]:
                try:
                    normalized = repo_path(item)
                except ValueError:
                    normalized = "."
                if normalized == ".":
                    errors.append(
                        f"'ignore_paths' entry {item!r} must be a path inside the repository"
                    )
                else:
                    ignore_paths.add(normalized)

    if errors:
        raise PolicyConfigError(source, errors)
    return PolicyConfig(
        min_score=min_score,
        category_thresholds=tuple(sorted(category_thresholds.items())),
        required_checks=tuple(sorted(required_checks)),
        ignore_paths=tuple(sorted(ignore_paths)),
    )


def _threshold_error(label: str, value: Any) -> str | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return f"{label} must be a number, not {_type_name(value)}"
    if not math.isfinite(value) or not MIN_THRESHOLD <= value <= MAX_THRESHOLD:
        return f"{label} must be between 0 and 100, not {value!r}"
    return None


def _string_list_errors(key: str, value: Any) -> list[str]:
    if not isinstance(value, list):
        return [f"{key!r} must be a list of strings, not {_type_name(value)}"]
    return [
        f"{key!r} entries must be non-empty strings, not {_type_name(item)}"
        if not isinstance(item, str)
        else f"{key!r} entries must be non-empty strings, not {item!r}"
        for item in value
        if not isinstance(item, str) or not item.strip()
    ]


def _type_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, Mapping):
        return "object"
    return type(value).__name__
