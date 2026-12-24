"""Policy linter for resolved multi-environment configuration.

:func:`lint` inspects the flat values produced by
:func:`repo_ready.config_resolver_l23_a04.resolve` and reports findings for:

- ``secret.plaintext`` (FAIL): a secret-like key (``password``, ``secret``,
  ``token``, ``api_key``, ``private_key``) holding a literal non-empty string
  instead of a ``${VAR}`` placeholder;
- ``debug.production`` (FAIL): a ``debug`` flag enabled in a production
  environment (``production`` or ``prod``);
- ``schema.required_missing`` (FAIL): a schema-required key that is absent;
- ``override.unused`` (WARN): an override key that no base or environment
  layer defines and that the schema does not declare.

Findings are returned sorted by ``(key_path, rule, layer, message)`` with exact
dotted key paths and the layer that set the value (``"none"`` when absent).
Values are never copied into messages.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from .config_resolver_l23_a04 import FieldSpec

FAIL = "FAIL"
WARN = "WARN"
SEVERITIES = (FAIL, WARN)

SECRET_PLAINTEXT = "secret.plaintext"
DEBUG_PRODUCTION = "debug.production"
REQUIRED_MISSING = "schema.required_missing"
OVERRIDE_UNUSED = "override.unused"
RULES = (SECRET_PLAINTEXT, DEBUG_PRODUCTION, REQUIRED_MISSING, OVERRIDE_UNUSED)

PRODUCTION_NAMES = ("prod", "production")
NO_LAYER = "none"

_SECRET_RE = re.compile(r"(?:^|[._])(password|passwd|secret|token|api_?key|private_key)$", re.I)
_PLACEHOLDER_RE = re.compile(r"^\$\{[A-Za-z_][A-Za-z0-9_]*\}$")
_TRUTHY_STRINGS = ("1", "on", "true", "yes")


@dataclass(frozen=True)
class LintFinding:
    """One policy finding with exact dotted key path and provenance."""

    rule: str
    severity: str
    key_path: str
    layer: str
    message: str

    def __post_init__(self) -> None:
        if self.severity not in SEVERITIES:
            raise ValueError(f"unknown severity: {self.severity!r}")
        if self.rule not in RULES:
            raise ValueError(f"unknown rule: {self.rule!r}")

    def sort_key(self) -> tuple[str, str, str, str]:
        return (self.key_path, self.rule, self.layer, self.message)


def lint(
    values: Mapping[str, Any],
    provenance: Mapping[str, str],
    environment: str,
    schema: Mapping[str, FieldSpec] | None = None,
    override: Mapping[str, Any] | None = None,
    lower_layer_keys: Iterable[str] = (),
) -> tuple[LintFinding, ...]:
    """Lint resolved ``values`` for ``environment`` and return sorted findings.

    ``values`` and ``provenance`` are flat dotted-path mappings.  ``override``
    holds the flat override layer; ``lower_layer_keys`` lists dotted keys
    defined by the base or environment layers.
    """
    if not isinstance(environment, str) or not environment:
        raise ValueError("environment must be a non-empty string")
    schema = schema or {}
    override = override or {}
    lower = set(lower_layer_keys)
    findings: list[LintFinding] = []

    for path in sorted(values):
        value = values[path]
        layer = provenance.get(path, NO_LAYER)
        if _SECRET_RE.search(path) and isinstance(value, str) and value and not _PLACEHOLDER_RE.match(value):
            findings.append(
                LintFinding(SECRET_PLAINTEXT, FAIL, path, layer, "secret-like key holds a plaintext value")
            )
        if _is_debug_key(path) and _is_truthy(value) and environment.lower() in PRODUCTION_NAMES:
            findings.append(
                LintFinding(DEBUG_PRODUCTION, FAIL, path, layer, "debug flag enabled in production")
            )

    for path in sorted(schema):
        if schema[path].required and path not in values:
            findings.append(
                LintFinding(REQUIRED_MISSING, FAIL, path, NO_LAYER, "required key is missing")
            )

    for path in sorted(override):
        if path not in lower and path not in schema:
            findings.append(
                LintFinding(OVERRIDE_UNUSED, WARN, path, "override", "override key is not used by any layer")
            )

    return tuple(sorted(findings, key=LintFinding.sort_key))


def _is_debug_key(path: str) -> bool:
    return path.rsplit(".", 1)[-1].lower() == "debug"


def _is_truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in _TRUTHY_STRINGS
    return False
