"""Policy linter for configurations resolved by ``config_resolver_l23_b04``.

:func:`lint_config` inspects a :class:`ResolvedConfig` and reports
:class:`Finding` records for these rules:

- ``secret-plaintext`` (error): a secret-like key (``password``, ``secret``,
  ``token``, ``api_key``, ``private_key``, ``credential``...) holds a literal
  string, or any string looks like a well-known credential format.  Values
  that are exactly one ``${VAR}`` reference are allowed;
- ``production-debug`` (error): a ``debug`` flag is truthy while the
  inheritance chain contains a production layer;
- ``missing-required-key`` (error): a key the schema marks as required is
  absent;
- ``invalid-value`` (error): a present key fails its schema type, enum or
  range check;
- ``unused-override-key`` (warning): the target layer of a multi-layer chain
  sets a key that no ancestor layer defines and the schema does not declare,
  so the override changes nothing that is known.

Secrets are checked on the raw merged values so that ``${VAR}`` references
are not mistaken for literals; the other checks run on the interpolated
values, and interpolation fails closed with
:class:`~repo_ready.config_resolver_l23_b04.UnresolvedVariableError`.

Findings carry the exact dotted key path, the layer that set the key (``None``
for missing keys) and a severity, and are sorted by path, rule and layer.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from repo_ready.config_resolver_l23_b04 import (
    FieldSpec,
    ResolvedConfig,
    flatten,
    interpolate,
    validate_schema,
)

__all__ = [
    "DEFAULT_PRODUCTION_LAYERS",
    "ERROR",
    "INVALID_VALUE",
    "MISSING_REQUIRED_KEY",
    "PRODUCTION_DEBUG",
    "SECRET_PLAINTEXT",
    "UNUSED_OVERRIDE_KEY",
    "WARNING",
    "Finding",
    "lint_config",
]

ERROR = "error"
WARNING = "warning"

SECRET_PLAINTEXT = "secret-plaintext"
PRODUCTION_DEBUG = "production-debug"
MISSING_REQUIRED_KEY = "missing-required-key"
INVALID_VALUE = "invalid-value"
UNUSED_OVERRIDE_KEY = "unused-override-key"

DEFAULT_PRODUCTION_LAYERS = ("prod", "production")

_SECRET_KEY = re.compile(
    r"(^|_)(password|passwd|secret|token|api_?key|private_?key|credentials?)(_|$)"
)
_SECRET_VALUES = (
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36}\b"),
)
_REFERENCE_ONLY = re.compile(r"\$\{[^{}]*\}")
_DEBUG_KEY = re.compile(r"(^|_)debug(_|$)")
_TRUTHY_STRINGS = frozenset({"1", "true", "yes", "on"})


@dataclass(frozen=True)
class Finding:
    """One policy violation at a dotted key path."""

    path: str
    rule: str
    severity: str
    layer: str | None
    message: str


def lint_config(
    resolved: ResolvedConfig,
    *,
    schema: Mapping[str, FieldSpec] | None = None,
    variables: Mapping[str, Any] | None = None,
    production_layers: Iterable[str] = DEFAULT_PRODUCTION_LAYERS,
) -> list[Finding]:
    """Return the sorted policy findings for ``resolved``."""
    schema = schema or {}
    raw = flatten(resolved.values)
    values = interpolate(resolved.values, variables or {})
    leaves = flatten(values)
    findings: list[Finding] = []

    for path, value in raw.items():
        if _is_plaintext_secret(path, value):
            findings.append(
                Finding(
                    path,
                    SECRET_PLAINTEXT,
                    ERROR,
                    resolved.provenance.get(path),
                    "secret-like value is stored in plaintext",
                )
            )

    production = {name.lower() for name in production_layers}
    if any(name.lower() in production for name in resolved.chain):
        for path, value in leaves.items():
            if _DEBUG_KEY.search(_last_segment(path)) and _is_truthy(value):
                findings.append(
                    Finding(
                        path,
                        PRODUCTION_DEBUG,
                        ERROR,
                        resolved.provenance.get(path),
                        "debug flag is enabled in a production environment",
                    )
                )

    for violation in validate_schema(values, schema):
        if violation.code == "required":
            findings.append(
                Finding(violation.path, MISSING_REQUIRED_KEY, ERROR, None, violation.message)
            )
        else:
            findings.append(
                Finding(
                    violation.path,
                    INVALID_VALUE,
                    ERROR,
                    resolved.provenance.get(violation.path),
                    violation.message,
                )
            )

    if len(resolved.chain) > 1:
        override = resolved.chain[-1]
        known = set(schema)
        for name in resolved.chain[:-1]:
            known.update(resolved.layer_keys[name])
        for path in resolved.layer_keys[override]:
            if not any(_overlaps(path, other) for other in known):
                findings.append(
                    Finding(
                        path,
                        UNUSED_OVERRIDE_KEY,
                        WARNING,
                        override,
                        "override key is not defined by any parent layer or the schema",
                    )
                )

    return sorted(findings, key=lambda f: (f.path, f.rule, f.layer or "", f.message))


def _last_segment(path: str) -> str:
    return path.rsplit(".", 1)[-1].lower().replace("-", "_")


def _is_plaintext_secret(path: str, value: Any) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    if any(pattern.search(value) for pattern in _SECRET_VALUES):
        return True
    if _REFERENCE_ONLY.fullmatch(value.strip()):
        return False
    return bool(_SECRET_KEY.search(_last_segment(path)))


def _is_truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in _TRUTHY_STRINGS
    return False


def _overlaps(path: str, other: str) -> bool:
    return path == other or path.startswith(other + ".") or other.startswith(path + ".")
