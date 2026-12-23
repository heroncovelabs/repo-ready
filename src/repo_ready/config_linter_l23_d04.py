"""Lint layered configuration against deployment policy rules.

:func:`lint_config` statically inspects the inheritance chain of a target
layer (see :mod:`repo_ready.config_resolver_l23_d04`) without interpolating
variables, and reports :class:`LintFinding` records for these rules:

- ``secret-plaintext`` (error): a layer stores a plaintext secret, either a
  string under a secret-like key (``password``, ``api_key``, ``token`` ...)
  that holds no ``${VAR}`` reference, or a value shaped like a known
  credential (AWS access key id, PEM private key) under any key;
- ``production-debug`` (error): a production configuration resolves a debug
  flag (a key named ``debug`` or ``*_debug``/``debug_*``) to a truthy value.
  The target counts as production when ``production`` is true or, if left as
  ``None``, when any layer of its chain is named ``prod`` or ``production``;
- ``missing-required`` (error): a key marked required in the schema is absent
  from the merged configuration;
- ``unused-override`` (warning): a non-root layer sets a key that none of its
  ancestors defines and that the schema (when given) does not declare, so the
  override overrides nothing.

Each finding carries the exact dotted key path, the layer it is attributed to
(``None`` when no layer is involved, as for missing keys) and its severity.
Findings are returned sorted by path, rule, layer and message.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from repo_ready.config_resolver_l23_d04 import (
    ConfigLayer,
    FieldSpec,
    deep_merge,
    find_path,
    index_layers,
    iter_leaves,
    resolve_chain,
)

__all__ = [
    "ERROR",
    "LintFinding",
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

_PRODUCTION_NAMES = frozenset({"prod", "production"})
_TRUTHY_STRINGS = frozenset({"true", "1", "yes", "on"})

_SECRET_KEY_RE = re.compile(
    r"(?:^|[_-])(?:password|passwd|secret|token|credentials?|"
    r"api[_-]?key|private[_-]?key|access[_-]?key)(?:$|[_-])",
    re.IGNORECASE,
)
_SECRET_VALUE_RES = (
    ("AWS access key id", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("PEM private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
)
_DEBUG_KEY_RE = re.compile(r"(?:^|[_-])debug(?:$|[_-])", re.IGNORECASE)
_VAR_REF_RE = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}")


@dataclass(frozen=True)
class LintFinding:
    """One policy violation at a dotted key path."""

    path: str
    rule: str
    severity: str
    layer: str | None
    message: str

    def sort_key(self) -> tuple[str, str, str, str]:
        return (self.path, self.rule, self.layer or "", self.message)


def lint_config(
    layers: Iterable[ConfigLayer],
    target: str,
    *,
    schema: Mapping[str, FieldSpec] | None = None,
    production: bool | None = None,
) -> tuple[LintFinding, ...]:
    """Return the sorted policy findings for the configuration of ``target``."""
    indexed = index_layers(layers)
    chain = [indexed[name] for name in resolve_chain(indexed.values(), target)]
    values, provenance = deep_merge(chain)
    if production is None:
        production = any(layer.name.lower() in _PRODUCTION_NAMES for layer in chain)

    findings: list[LintFinding] = []
    for layer in chain:
        findings.extend(_secret_findings(layer))
    if production:
        findings.extend(_debug_findings(values, provenance))
    if schema:
        findings.extend(_missing_required_findings(values, schema))
    findings.extend(_unused_override_findings(chain, schema or {}))
    return tuple(sorted(findings, key=LintFinding.sort_key))


def _secret_findings(layer: ConfigLayer) -> Iterable[LintFinding]:
    for path, value in iter_leaves(layer.data):
        if not isinstance(value, str):
            continue
        key = path.rsplit(".", 1)[-1]
        if _SECRET_KEY_RE.search(key) and value and not _VAR_REF_RE.search(value):
            yield LintFinding(
                path,
                RULE_SECRET_PLAINTEXT,
                ERROR,
                layer.name,
                f"secret-like key {key!r} holds a plaintext value; use a ${{VAR}} reference",
            )
            continue
        for label, pattern in _SECRET_VALUE_RES:
            if pattern.search(value):
                yield LintFinding(
                    path,
                    RULE_SECRET_PLAINTEXT,
                    ERROR,
                    layer.name,
                    f"value looks like a plaintext {label}",
                )
                break


def _debug_findings(
    values: Mapping[str, Any], provenance: Mapping[str, str]
) -> Iterable[LintFinding]:
    for path, value in iter_leaves(values):
        key = path.rsplit(".", 1)[-1]
        if _DEBUG_KEY_RE.search(key) and _is_truthy(value):
            yield LintFinding(
                path,
                RULE_PRODUCTION_DEBUG,
                ERROR,
                provenance.get(path),
                f"debug flag {key!r} is enabled in a production configuration",
            )


def _missing_required_findings(
    values: Mapping[str, Any], schema: Mapping[str, FieldSpec]
) -> Iterable[LintFinding]:
    for path, spec in schema.items():
        if spec.required and not find_path(values, path)[0]:
            yield LintFinding(
                path,
                RULE_MISSING_REQUIRED,
                ERROR,
                None,
                "required key is not set by any layer",
            )


def _unused_override_findings(
    chain: list[ConfigLayer], schema: Mapping[str, FieldSpec]
) -> Iterable[LintFinding]:
    for index in range(1, len(chain)):
        layer = chain[index]
        ancestors, _ = deep_merge(chain[:index])
        for path, _value in iter_leaves(layer.data):
            if path in schema or find_path(ancestors, path)[0]:
                continue
            yield LintFinding(
                path,
                RULE_UNUSED_OVERRIDE,
                WARNING,
                layer.name,
                f"override key is not defined by any ancestor of layer {layer.name!r}",
            )


def _is_truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in _TRUTHY_STRINGS
    return False
