"""Lint a resolved multi-environment configuration against policy rules.

``lint_config(resolved, schema)`` inspects a
:class:`~repo_ready.config_resolver_l23_d04.ResolvedConfig` and returns
:class:`Finding` records for these rules:

- ``secret-plaintext`` (error): a string leaf whose key name looks secret
  (password, token, api key, ...) or whose value matches a well-known
  credential shape, written in plaintext rather than as a ``${VAR}``
  reference.  Checked on the configuration before interpolation.
- ``production-debug`` (error): a truthy ``debug``-style flag when the chain
  includes a production layer.  Checked after interpolation.
- ``missing-required`` (error): a schema key marked required that no layer
  sets.
- ``unused-override`` (warning): a leaf set by the override layer (the last
  layer of a chain of two or more) that no earlier layer defines and the
  schema does not declare, which usually means a typo.

Each finding carries the exact dotted key path and the layer that set it
(``None`` when no layer did).  Findings are sorted by severity, path, rule,
layer and message, so output is deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from repo_ready.config_resolver_l23_d04 import (
    FieldSpec,
    ResolvedConfig,
    flatten_leaves,
    validate_config,
)

__all__ = [
    "DEFAULT_PRODUCTION_LAYERS",
    "ERROR",
    "Finding",
    "RULE_MISSING_REQUIRED",
    "RULE_PRODUCTION_DEBUG",
    "RULE_SECRET_PLAINTEXT",
    "RULE_UNUSED_OVERRIDE",
    "WARNING",
    "lint_config",
]

ERROR = "error"
WARNING = "warning"

RULE_SECRET_PLAINTEXT = "secret-plaintext"
RULE_PRODUCTION_DEBUG = "production-debug"
RULE_MISSING_REQUIRED = "missing-required"
RULE_UNUSED_OVERRIDE = "unused-override"

DEFAULT_PRODUCTION_LAYERS = ("prod", "production")

_SEVERITY_RANK = {ERROR: 0, WARNING: 1}

_SECRET_KEY = re.compile(
    r"password|passwd|secret|token|credential|api[_-]?key|private[_-]?key|access[_-]?key",
    re.IGNORECASE,
)
_SECRET_VALUE = re.compile(
    r"AKIA[0-9A-Z]{16}"
    r"|gh[pousr]_[A-Za-z0-9]{36}"
    r"|xox[abpr]-[A-Za-z0-9-]{10,}"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
)
_REFERENCE = re.compile(r"\$\{[^}]*\}")
_DEBUG_KEY = re.compile(r"debug|debug_\w+|\w+_debug", re.IGNORECASE)
_TRUTHY_STRINGS = frozenset({"1", "true", "yes", "on"})


@dataclass(frozen=True)
class Finding:
    """One policy violation at a dotted key path."""

    rule: str
    severity: str
    path: str
    layer: str | None
    message: str

    def sort_key(self) -> tuple[int, str, str, str, str]:
        return (
            _SEVERITY_RANK[self.severity],
            self.path,
            self.rule,
            self.layer or "",
            self.message,
        )


def lint_config(
    resolved: ResolvedConfig,
    schema: Mapping[str, FieldSpec] | None = None,
    *,
    production_layers: Iterable[str] = DEFAULT_PRODUCTION_LAYERS,
) -> list[Finding]:
    """Apply every policy rule to ``resolved`` and return sorted findings."""
    schema = schema or {}
    findings = [
        *_secret_findings(resolved),
        *_production_debug_findings(resolved, frozenset(production_layers)),
        *_missing_required_findings(resolved, schema),
        *_unused_override_findings(resolved, schema),
    ]
    return sorted(findings, key=Finding.sort_key)


def _secret_findings(resolved: ResolvedConfig) -> Iterator[Finding]:
    for path, value in flatten_leaves(resolved.raw).items():
        layer = resolved.provenance.get(path)
        key = path.rsplit(".", 1)[-1]
        for item_path, text in _strings(path, value):
            plaintext = _REFERENCE.sub("", text)
            if _SECRET_VALUE.search(plaintext):
                reason = "value matches a known credential pattern"
            elif _SECRET_KEY.search(key) and plaintext.strip():
                reason = "secret-like key holds a plaintext value"
            else:
                continue
            yield Finding(
                RULE_SECRET_PLAINTEXT,
                ERROR,
                item_path,
                layer,
                f"{reason}; use a ${{VAR}} reference instead",
            )


def _strings(path: str, value: Any) -> Iterator[tuple[str, str]]:
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _strings(f"{path}[{index}]", item)


def _production_debug_findings(
    resolved: ResolvedConfig, production_layers: frozenset[str]
) -> Iterator[Finding]:
    production = [name for name in resolved.chain if name in production_layers]
    if not production:
        return
    for path, value in flatten_leaves(resolved.values).items():
        if _DEBUG_KEY.fullmatch(path.rsplit(".", 1)[-1]) and _is_truthy(value):
            yield Finding(
                RULE_PRODUCTION_DEBUG,
                ERROR,
                path,
                resolved.provenance.get(path),
                f"debug flag is enabled in production layer {production[0]!r}",
            )


def _is_truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in _TRUTHY_STRINGS
    if isinstance(value, (bool, int, float)):
        return bool(value)
    return False


def _missing_required_findings(
    resolved: ResolvedConfig, schema: Mapping[str, FieldSpec]
) -> Iterator[Finding]:
    for violation in validate_config(resolved.values, schema):
        if violation.code == "required":
            yield Finding(
                RULE_MISSING_REQUIRED,
                ERROR,
                violation.path,
                None,
                f"required key is not set by any layer of {resolved.target!r}",
            )


def _unused_override_findings(
    resolved: ResolvedConfig, schema: Mapping[str, FieldSpec]
) -> Iterator[Finding]:
    if len(resolved.chain) < 2:
        return
    override = resolved.chain[-1]
    known = set(schema)
    for name in resolved.chain[:-1]:
        known.update(resolved.layer_paths[name])
    for path in resolved.layer_paths[override]:
        if not _is_known(path, known):
            yield Finding(
                RULE_UNUSED_OVERRIDE,
                WARNING,
                path,
                override,
                "override key is not defined by any inherited layer or the schema",
            )


def _is_known(path: str, known: set[str]) -> bool:
    return any(
        path == other or path.startswith(other + ".") or other.startswith(path + ".")
        for other in known
    )
