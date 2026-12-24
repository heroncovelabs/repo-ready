"""Policy linter for resolved multi-environment configuration.

Rules:

- ``secret.plaintext`` (FAIL): a key whose name looks secret-like holds a
  non-empty literal string that is not an ``${VAR}`` reference.
- ``debug.production`` (FAIL): an environment named ``production`` sets a
  ``debug`` key to ``True``.
- ``schema.missing_required`` (FAIL): a required schema path is absent.
- ``override.unused`` (WARN): an override key that is not set by any
  environment layer (it only introduces a new key that nothing consumes
  from the base layers) is reported.

Findings are returned sorted by ``(path, rule, severity)`` for determinism.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .config_resolver_l23_c04 import ResolvedConfig, validate_schema, FieldSchema

FAIL = "FAIL"
WARN = "WARN"
SECRET_PLAINTEXT = "secret.plaintext"
DEBUG_PRODUCTION = "debug.production"
MISSING_REQUIRED = "schema.missing_required"
UNUSED_OVERRIDE = "override.unused"

_SECRET_NAME = re.compile(r"(password|passwd|secret|token|api_?key|private_?key)", re.IGNORECASE)
_VAR_ONLY = re.compile(r"^\$\{[A-Za-z_][A-Za-z0-9_]*\}$")
_SEVERITY_ORDER = {FAIL: 0, WARN: 1}


@dataclass(frozen=True)
class LintFinding:
    """One policy finding with an exact dotted key path and provenance."""

    rule: str
    severity: str
    path: str
    layer: str
    message: str

    def sort_key(self) -> tuple[str, str, int]:
        return (self.path, self.rule, _SEVERITY_ORDER[self.severity])


def lint_resolved(
    resolved: ResolvedConfig,
    schema: Mapping[str, FieldSchema] | None = None,
    override: Mapping[str, Any] | None = None,
    environment_layers: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[LintFinding, ...]:
    """Lint a resolved configuration and return sorted findings.

    ``override`` is the override layer used for the unused-key rule; a key of
    the override is unused when no environment layer in
    ``environment_layers`` sets the same dotted path. When ``environment_layers``
    is omitted, the unused-key rule is skipped.
    """
    findings: list[LintFinding] = []
    for path, value in _flatten(resolved.values):
        layer = resolved.provenance.get(path, "unknown")
        leaf = path.rsplit(".", 1)[-1]
        if _SECRET_NAME.search(leaf) and isinstance(value, str) and value:
            if not _VAR_ONLY.match(value):
                findings.append(
                    LintFinding(
                        SECRET_PLAINTEXT,
                        FAIL,
                        path,
                        layer,
                        f"secret-like key {path!r} holds a plaintext value; use ${{VAR}}",
                    )
                )
        if leaf == "debug" and value is True and resolved.environment == "production":
            findings.append(
                LintFinding(
                    DEBUG_PRODUCTION,
                    FAIL,
                    path,
                    layer,
                    f"debug flag {path!r} is enabled in production",
                )
            )

    if schema:
        for error in validate_schema(resolved.values, schema):
            path = error.split(": ", 1)[0]
            if error.endswith("required key is missing"):
                findings.append(
                    LintFinding(
                        MISSING_REQUIRED,
                        FAIL,
                        path,
                        "none",
                        f"required key {path!r} is missing",
                    )
                )

    if override is not None and environment_layers is not None:
        env_paths: set[str] = set()
        for layer in environment_layers.values():
            env_paths.update(path for path, _ in _flatten(layer))
        for path, _ in _flatten(override):
            if path not in env_paths:
                findings.append(
                    LintFinding(
                        UNUSED_OVERRIDE,
                        WARN,
                        path,
                        "override",
                        f"override key {path!r} is not set by any environment layer",
                    )
                )

    return tuple(sorted(findings, key=LintFinding.sort_key))


def _flatten(data: Mapping[str, Any], prefix: str = "") -> list[tuple[str, Any]]:
    items: list[tuple[str, Any]] = []
    for key, value in data.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping) and value:
            items.extend(_flatten(value, path))
        else:
            items.append((path, value))
    return sorted(items, key=lambda item: item[0])
