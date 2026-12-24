"""Policy linter for resolved multi-environment configuration.

Rules:

- ``secret.plaintext`` (FAIL): a secret-like key holds a literal string instead
  of a ``${VAR}`` reference.
- ``debug.production`` (FAIL): a ``debug`` flag is true in the production
  environment.
- ``schema.missing_required`` (FAIL): a required key is absent after merging.
- ``override.unused`` (WARN): a key set by an override layer is not declared
  in the schema, so nothing consumes it.

Findings are returned sorted by ``(key, rule, layer, message)`` and carry the
exact dotted key path and the layer that set the value (provenance).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from .config_resolver_l23_a04 import Field, ResolvedConfig

PASS = "PASS"
WARN = "WARN"
FAIL = "FAIL"

PRODUCTION = "production"
SECRET_PATTERN = re.compile(r"(password|passwd|secret|token|api_key|private_key)", re.I)
DEBUG_PATTERN = re.compile(r"(^|\.)debug$", re.I)
_REFERENCE = re.compile(r"^\$\{[A-Za-z_][A-Za-z0-9_]*\}$")


@dataclass(frozen=True)
class LintFinding:
    rule: str
    severity: str
    key: str
    layer: str | None
    message: str

    def sort_key(self) -> tuple[str, str, str, str]:
        return (self.key, self.rule, self.layer or "", self.message)


def lint_config(
    resolved: ResolvedConfig,
    schema: Mapping[str, Field] | None = None,
    override_layers: Iterable[str] = (),
) -> tuple[LintFinding, ...]:
    """Lint a ``ResolvedConfig`` and return deterministic sorted findings.

    ``override_layers`` names the layers whose keys are checked for being
    unused. When ``schema`` is None, no schema-based rule runs.
    """
    schema = dict(schema or {})
    overrides = set(override_layers)
    findings: list[LintFinding] = []
    for key in sorted(resolved.values):
        value = resolved.values[key]
        layer = resolved.provenance.get(key)
        if _is_secret_key(key) and _is_plaintext(value):
            findings.append(
                LintFinding(
                    "secret.plaintext",
                    FAIL,
                    key,
                    layer,
                    f"{key} looks like a secret but holds a plaintext value",
                )
            )
        if (
            resolved.environment == PRODUCTION
            and DEBUG_PATTERN.search(key)
            and value is True
        ):
            findings.append(
                LintFinding(
                    "debug.production",
                    FAIL,
                    key,
                    layer,
                    f"{key} enables debug in production",
                )
            )
        if schema and layer in overrides and key not in schema:
            findings.append(
                LintFinding(
                    "override.unused",
                    WARN,
                    key,
                    layer,
                    f"{key} is set by override layer {layer!r} but not declared",
                )
            )
    for key in sorted(schema):
        if schema[key].required and key not in resolved.values:
            findings.append(
                LintFinding(
                    "schema.missing_required",
                    FAIL,
                    key,
                    None,
                    f"required key {key} is missing",
                )
            )
    return tuple(sorted(findings, key=LintFinding.sort_key))


def _is_secret_key(key: str) -> bool:
    return bool(SECRET_PATTERN.search(key.rsplit(".", 1)[-1]))


def _is_plaintext(value: Any) -> bool:
    return isinstance(value, str) and value != "" and not _REFERENCE.match(value)
