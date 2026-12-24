"""Lint a resolved layered configuration against deployment policy.

:func:`lint` inspects a :class:`~repo_ready.config_resolver_l23_c04.ResolvedConfig`
and reports :class:`Finding` records for these rules:

- ``secret-plaintext`` (error): a leaf whose key looks like a secret
  (``password``, ``token``, ``api_key`` ...) holds a literal string instead of
  a ``${VAR}`` reference, or any leaf whose raw value matches a well-known
  credential format (AWS access key id, PEM private key header);
- ``production-debug`` (error): a debug flag is truthy in a production chain;
- ``missing-required`` (error): a schema key marked required is absent;
- ``schema-violation`` (error): a present value fails its schema type, enum
  or range check;
- ``unused-override`` (warning): the target layer of a multi-layer chain sets
  a path that no ancestor layer defines and the schema does not declare,
  which usually means a misspelled override.

Each finding carries the exact dotted key path, the layer that set the value
(``None`` when the key is absent) and a severity.  Findings are sorted by
severity (errors first), then path, rule and message, so output is
deterministic.

Only the standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from repo_ready.config_resolver_l23_c04 import FieldSpec, ResolvedConfig, flatten, validate

__all__ = [
    "ERROR",
    "Finding",
    "PRODUCTION_ENVIRONMENTS",
    "RULE_MISSING_REQUIRED",
    "RULE_PRODUCTION_DEBUG",
    "RULE_SCHEMA_VIOLATION",
    "RULE_SECRET_PLAINTEXT",
    "RULE_UNUSED_OVERRIDE",
    "WARNING",
    "lint",
    "render_findings",
]

ERROR = "error"
WARNING = "warning"

RULE_SECRET_PLAINTEXT = "secret-plaintext"
RULE_PRODUCTION_DEBUG = "production-debug"
RULE_MISSING_REQUIRED = "missing-required"
RULE_SCHEMA_VIOLATION = "schema-violation"
RULE_UNUSED_OVERRIDE = "unused-override"

PRODUCTION_ENVIRONMENTS = frozenset({"prod", "production"})

_SEVERITY_RANK = {ERROR: 0, WARNING: 1}
_SECRET_KEY = re.compile(
    r"(password|passwd|secret|token|api[_-]?key|private[_-]?key|access[_-]?key|credential)",
    re.IGNORECASE,
)
_SECRET_VALUES = (
    ("AWS access key id", re.compile(r"\b(AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
)
_REFERENCE = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}")
_DEBUG_KEY = re.compile(r"(enable_)?debug(_mode|_enabled)?", re.IGNORECASE)
_TRUTHY_STRINGS = frozenset({"1", "true", "yes", "on"})


@dataclass(frozen=True)
class Finding:
    """One policy violation at a dotted key path."""

    rule: str
    path: str
    severity: str
    layer: str | None
    message: str


def lint(
    resolved: ResolvedConfig,
    schema: Mapping[str, FieldSpec] | None = None,
    *,
    production: bool | None = None,
) -> list[Finding]:
    """Return sorted findings for ``resolved``.

    ``production`` defaults to whether any layer in the chain is named like a
    production environment (see :data:`PRODUCTION_ENVIRONMENTS`).
    """
    schema = schema or {}
    if production is None:
        production = any(name.lower() in PRODUCTION_ENVIRONMENTS for name in resolved.chain)
    findings = [
        *_secret_findings(resolved),
        *_schema_findings(resolved, schema),
        *_unused_override_findings(resolved, schema),
    ]
    if production:
        findings.extend(_debug_findings(resolved))
    return sorted(findings, key=lambda f: (_SEVERITY_RANK[f.severity], f.path, f.rule, f.message))


def render_findings(findings: Iterable[Finding]) -> str:
    """Render findings as one ``severity rule path [layer]: message`` line each."""
    return "".join(
        f"{f.severity} {f.rule} {f.path} [{f.layer or '-'}]: {f.message}\n" for f in findings
    )


def _secret_findings(resolved: ResolvedConfig) -> Iterable[Finding]:
    for path, value in flatten(resolved.raw_values).items():
        if not isinstance(value, str) or not value:
            continue
        layer = resolved.provenance.get(path)
        for label, pattern in _SECRET_VALUES:
            if pattern.search(value):
                yield Finding(RULE_SECRET_PLAINTEXT, path, ERROR, layer, f"value looks like a plaintext {label}")
                break
        else:
            key = path.rsplit(".", 1)[-1]
            if _SECRET_KEY.search(key) and not _REFERENCE.search(value):
                yield Finding(
                    RULE_SECRET_PLAINTEXT, path, ERROR, layer, "secret-like key holds a plaintext value; use ${VAR}"
                )


def _debug_findings(resolved: ResolvedConfig) -> Iterable[Finding]:
    for path, value in flatten(resolved.values).items():
        key = path.rsplit(".", 1)[-1]
        if _DEBUG_KEY.fullmatch(key) and _is_truthy(value):
            yield Finding(
                RULE_PRODUCTION_DEBUG,
                path,
                ERROR,
                resolved.provenance.get(path),
                f"debug flag is enabled ({value!r}) in production",
            )


def _schema_findings(resolved: ResolvedConfig, schema: Mapping[str, FieldSpec]) -> Iterable[Finding]:
    for violation in validate(resolved.values, schema):
        if violation.code == "required":
            yield Finding(RULE_MISSING_REQUIRED, violation.path, ERROR, None, violation.message)
        else:
            layer = resolved.provenance.get(violation.path)
            yield Finding(RULE_SCHEMA_VIOLATION, violation.path, ERROR, layer, violation.message)


def _unused_override_findings(resolved: ResolvedConfig, schema: Mapping[str, FieldSpec]) -> Iterable[Finding]:
    if len(resolved.chain) < 2:
        return
    override = resolved.chain[-1]
    known = set(schema)
    for name in resolved.chain[:-1]:
        known.update(resolved.layer_paths[name])
    for path in sorted(resolved.layer_paths[override] - known):
        yield Finding(
            RULE_UNUSED_OVERRIDE,
            path,
            WARNING,
            override,
            "override key is not defined by any parent layer or the schema",
        )


def _is_truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in _TRUTHY_STRINGS
    return isinstance(value, (bool, int, float)) and bool(value)
