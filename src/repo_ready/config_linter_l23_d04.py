"""Lint a layered configuration against deployment policy.

:func:`lint_config` resolves a target layer's inheritance chain with
:mod:`repo_ready.config_resolver_l23_d04` and inspects the merged values
*before* interpolation, so ``${VAR}`` references still show where a value is
injected rather than written inline.  It reports :class:`Finding` records for
these rules:

- ``secret-plaintext`` (error): a secret-like key (``password``, ``token``,
  ``api_key`` ...) holds a literal string instead of a ``${VAR}`` reference,
  or any value looks like a private key block or an AWS access key id;
- ``production-debug`` (error): a debug flag is enabled in a production
  chain;
- ``missing-required`` (error): a key the schema marks required is absent;
- ``unused-override`` (warning): the top layer of a chain sets a key that no
  ancestor layer defines and the schema does not declare.

Each finding carries the exact dotted key path, the layer that set the value
(``None`` when the key is absent) and a severity.  Findings are returned
sorted by path, rule, layer and message, so output is deterministic.

Only the standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from repo_ready.config_resolver_l23_d04 import (
    FieldSpec,
    Layer,
    get_path,
    iter_leaves,
    merge_layers,
    resolve_chain,
)

__all__ = [
    "ERROR",
    "MISSING_REQUIRED",
    "PRODUCTION_DEBUG",
    "SECRET_PLAINTEXT",
    "UNUSED_OVERRIDE",
    "WARNING",
    "Finding",
    "is_production_chain",
    "lint_config",
]

ERROR = "error"
WARNING = "warning"

SECRET_PLAINTEXT = "secret-plaintext"
PRODUCTION_DEBUG = "production-debug"
MISSING_REQUIRED = "missing-required"
UNUSED_OVERRIDE = "unused-override"

_PRODUCTION_NAMES = frozenset({"prod", "production"})
_SECRET_KEY = re.compile(
    r"(password|passwd|secret|token|api_?key|private_?key|credential)", re.IGNORECASE
)
_SECRET_VALUE = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----|\bAKIA[0-9A-Z]{16}\b")
_REFERENCE_ONLY = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}")
_DEBUG_KEY = re.compile(r"(^|_)debug($|_)", re.IGNORECASE)
_TRUTHY = frozenset({"1", "true", "yes", "on"})
_ABSENT = object()


@dataclass(frozen=True)
class Finding:
    """One policy violation at a dotted key path."""

    rule: str
    severity: str
    path: str
    layer: str | None
    message: str

    def sort_key(self) -> tuple[str, str, str, str]:
        return (self.path, self.rule, self.layer or "", self.message)


def is_production_chain(chain: tuple[str, ...]) -> bool:
    """Return whether any layer in ``chain`` is named ``prod`` or ``production``."""
    return any(name.lower() in _PRODUCTION_NAMES for name in chain)


def lint_config(
    layers: Mapping[str, Layer],
    target: str,
    schema: Mapping[str, FieldSpec] | None = None,
    *,
    production: bool | None = None,
) -> list[Finding]:
    """Lint the ``target`` layer's resolved configuration.

    ``production`` defaults to :func:`is_production_chain` for the target's
    inheritance chain.  Raises the resolver's errors for cycles or undefined
    layers.
    """
    schema = schema or {}
    chain = resolve_chain(layers, target)
    merged = merge_layers([layers[name] for name in chain])
    if production is None:
        production = is_production_chain(chain)

    findings: list[Finding] = []
    for path, value in iter_leaves(merged.values):
        layer = merged.provenance[path]
        key = path.rsplit(".", 1)[-1]
        if _is_plaintext_secret(key, value):
            findings.append(
                Finding(SECRET_PLAINTEXT, ERROR, path, layer, "secret-like value stored in plaintext")
            )
        if production and _DEBUG_KEY.search(key) and _is_enabled(value):
            findings.append(
                Finding(PRODUCTION_DEBUG, ERROR, path, layer, "debug flag enabled in production")
            )

    for path, spec in schema.items():
        if spec.required and get_path(merged.values, path, _ABSENT) is _ABSENT:
            findings.append(Finding(MISSING_REQUIRED, ERROR, path, None, "required key is missing"))

    findings.extend(_unused_overrides(layers, chain, schema))
    return sorted(findings, key=Finding.sort_key)


def _is_plaintext_secret(key: str, value: Any) -> bool:
    if not isinstance(value, str) or not value:
        return False
    if _SECRET_VALUE.search(value):
        return True
    return bool(_SECRET_KEY.search(key)) and not _REFERENCE_ONLY.fullmatch(value)


def _is_enabled(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in _TRUTHY
    return value is True or (isinstance(value, int) and value > 0)


def _unused_overrides(
    layers: Mapping[str, Layer],
    chain: tuple[str, ...],
    schema: Mapping[str, FieldSpec],
) -> list[Finding]:
    if len(chain) < 2:
        return []
    override = chain[-1]
    inherited = merge_layers([layers[name] for name in chain[:-1]]).values
    return [
        Finding(
            UNUSED_OVERRIDE,
            WARNING,
            path,
            override,
            "override key is not defined by any parent layer or the schema",
        )
        for path, _ in iter_leaves(layers[override].values)
        if path not in schema and get_path(inherited, path, _ABSENT) is _ABSENT
    ]
