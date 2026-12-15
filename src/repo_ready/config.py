"""Optional repository configuration from a root ``.repo-ready.json`` file.

The file is a JSON object with only these optional keys:

- ``ignore_paths``: list of repository-relative POSIX paths whose findings are
  ignored (a path also covers everything beneath it);
- ``ignore_finding_ids``: list of finding IDs to ignore;
- ``fail_on``: ``"warn"`` (default) or ``"fail"``.

Invalid configuration never raises: the default configuration is returned
together with deterministic ``config.invalid`` FAIL findings.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .models import FAIL, Finding, repo_path

CONFIG_FILE = ".repo-ready.json"
INVALID = "config.invalid"

FAIL_ON_VALUES = ("fail", "warn")
_KNOWN_KEYS = ("fail_on", "ignore_finding_ids", "ignore_paths")


@dataclass(frozen=True)
class RepoReadyConfig:
    ignore_paths: tuple[str, ...] = ()
    ignore_finding_ids: tuple[str, ...] = ()
    fail_on: str = "warn"


def load_config(root: str | Path) -> tuple[RepoReadyConfig, tuple[Finding, ...]]:
    """Return ``(config, findings)`` for the optional root config file.

    An absent file yields the default config and no findings. Any invalid
    content yields the default config and sorted ``config.invalid`` findings.
    """
    path = Path(root, CONFIG_FILE)
    if not path.is_file():
        return RepoReadyConfig(), ()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as error:
        return RepoReadyConfig(), (_invalid(f"could not parse JSON: {type(error).__name__}"),)

    errors = _validate(data)
    if errors:
        findings = sorted((_invalid(error) for error in errors), key=Finding.sort_key)
        return RepoReadyConfig(), tuple(findings)
    return (
        RepoReadyConfig(
            ignore_paths=tuple(sorted({repo_path(p) for p in data.get("ignore_paths", [])})),
            ignore_finding_ids=tuple(sorted(set(data.get("ignore_finding_ids", [])))),
            fail_on=data.get("fail_on", "warn"),
        ),
        (),
    )


def filter_findings(
    findings: Iterable[Finding], config: RepoReadyConfig
) -> tuple[Finding, ...]:
    """Drop findings with ignored IDs or whose evidence paths are all ignored.

    Findings without evidence are only dropped by ID.
    """
    ignored_ids = set(config.ignore_finding_ids)
    return tuple(
        finding
        for finding in findings
        if finding.id not in ignored_ids
        and not (
            finding.evidence
            and all(_is_ignored(path, config.ignore_paths) for path in finding.evidence)
        )
    )


def _is_ignored(path: str, ignore_paths: tuple[str, ...]) -> bool:
    return any(path == ignored or path.startswith(ignored + "/") for ignored in ignore_paths)


def _validate(data: Any) -> list[str]:
    if not isinstance(data, dict):
        return [f"root must be a JSON object, not {_json_type(data)}"]
    errors = [f"unknown key {key!r}" for key in sorted(set(data) - set(_KNOWN_KEYS))]
    if "ignore_paths" in data:
        path_errors = _validate_strings("ignore_paths", data["ignore_paths"])
        if not path_errors:
            for item in data["ignore_paths"]:
                try:
                    repo_path(item)
                except ValueError:
                    path_errors.append(
                        f"'ignore_paths' entry {item!r} must be a repository-relative path"
                    )
        errors.extend(path_errors)
    if "ignore_finding_ids" in data:
        errors.extend(_validate_strings("ignore_finding_ids", data["ignore_finding_ids"]))
    if "fail_on" in data:
        value = data["fail_on"]
        if not isinstance(value, str):
            errors.append(f"'fail_on' must be a string, not {_json_type(value)}")
        elif value not in FAIL_ON_VALUES:
            errors.append(f"'fail_on' must be one of 'fail', 'warn', not {value!r}")
    return errors


def _validate_strings(key: str, value: Any) -> list[str]:
    if not isinstance(value, list):
        return [f"{key!r} must be a list of strings, not {_json_type(value)}"]
    return [
        f"{key!r} entries must be non-empty strings, not {_json_type(item)}"
        if not isinstance(item, str)
        else f"{key!r} entries must be non-empty strings, not ''"
        for item in value
        if not isinstance(item, str) or not item
    ]


def _json_type(value: Any) -> str:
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
    return "object"


def _invalid(reason: str) -> Finding:
    return Finding(INVALID, FAIL, f"invalid {CONFIG_FILE}: {reason}", (CONFIG_FILE,))
