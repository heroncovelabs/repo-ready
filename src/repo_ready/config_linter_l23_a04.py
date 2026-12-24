"""Policy linter for layered configuration resolved by ``config_resolver_l23_a04``.

Pure standard library.  :func:`lint_config` resolves a target layer's
``extends`` chain (``base -> environment -> override``) and reports a
:class:`LintFinding` for each policy breach, attributed to the layer that set
the offending key:

- ``secret-plaintext`` (error): a leaf whose key looks secret (``password``,
  ``token``, ``api_key`` ...) holds a literal string instead of a ``${VAR}``
  reference, or any string value that looks like a credential (cloud access
  key, private key block, GitHub token);
- ``production-debug`` (error): a truthy ``debug``-style flag when the chain
  contains a production layer (see :data:`PRODUCTION_LAYERS`);
- ``missing-required`` (error): a key the schema marks required is absent;
- ``unused-override`` (warning): the target layer sets a key that no ancestor
  layer defines and the schema does not declare, which is usually a typo.

Findings are sorted by severity (errors first), dotted path, rule and layer,
so output is deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any

from repo_ready.config_resolver_l23_a04 import (
    FieldSpec,
    flatten,
    merge_layers,
    resolve_layers,
    validate_schema,
)

__all__ = ["PRODUCTION_LAYERS", "SEVERITY_ORDER", "LintFinding", "lint_config"]

#: Layer names (case-insensitive) that mark a chain as production.
PRODUCTION_LAYERS: tuple[str, ...] = ("prod", "production")

#: Severity to sort rank; lower ranks sort first.
SEVERITY_ORDER: dict[str, int] = {"error": 0, "warning": 1}

_SECRET_KEY = re.compile(
    r"(password|passwd|secret|token|api[_-]?key|private[_-]?key|credential)", re.IGNORECASE
)
_SECRET_VALUE = re.compile(
    r"AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{36}"
)
_PURE_REFERENCE = re.compile(r"\$\{[^}]*\}")
_DEBUG_KEY = re.compile(r"(^|[_-])debug($|[_-])", re.IGNORECASE)
_TRUTHY_STRINGS = frozenset({"1", "true", "yes", "on"})


@dataclass(frozen=True)
class LintFinding:
    """One policy breach at a dotted key path."""

    rule: str
    severity: str
    path: str
    layer: str | None
    message: str

    def sort_key(self) -> tuple[int, str, str, str]:
        return (SEVERITY_ORDER[self.severity], self.path, self.rule, self.layer or "")


def lint_config(
    layers: Mapping[str, Mapping[str, Any]],
    target: str,
    *,
    schema: Mapping[str, FieldSpec] | None = None,
    production_layers: Collection[str] = PRODUCTION_LAYERS,
) -> list[LintFinding]:
    """Resolve *target* and return its policy findings in sorted order."""
    schema = schema or {}
    resolved = resolve_layers(layers, target)
    leaves = flatten(resolved.values)
    production = {name.lower() for name in production_layers}
    is_production = any(name.lower() in production for name in resolved.chain)

    findings: list[LintFinding] = []
    for path, value in leaves.items():
        layer = resolved.provenance[path]
        if _looks_secret(path, value):
            message = "secret-like value stored in plaintext; use a ${VAR} reference"
            findings.append(LintFinding("secret-plaintext", "error", path, layer, message))
        if is_production and _is_debug_flag(path, value):
            message = f"debug flag enabled in production ({value!r})"
            findings.append(LintFinding("production-debug", "error", path, layer, message))
    for violation in validate_schema(resolved.values, schema):
        if violation.kind == "required":
            message = "required key is not set by any layer"
            findings.append(LintFinding("missing-required", "error", violation.path, None, message))
    findings.extend(_unused_overrides(layers, resolved.chain, schema))
    return sorted(findings, key=LintFinding.sort_key)


def _looks_secret(path: str, value: Any) -> bool:
    if not isinstance(value, str) or not value:
        return False
    if _SECRET_VALUE.search(value):
        return True
    key = path.rsplit(".", 1)[-1]
    return bool(_SECRET_KEY.search(key)) and not _PURE_REFERENCE.fullmatch(value)


def _is_debug_flag(path: str, value: Any) -> bool:
    if not _DEBUG_KEY.search(path.rsplit(".", 1)[-1]):
        return False
    if isinstance(value, str):
        return value.strip().lower() in _TRUTHY_STRINGS
    return isinstance(value, (bool, int, float)) and bool(value)


def _unused_overrides(
    layers: Mapping[str, Mapping[str, Any]],
    chain: tuple[str, ...],
    schema: Mapping[str, FieldSpec],
) -> list[LintFinding]:
    if len(chain) < 2:
        return []
    override = chain[-1]
    ancestors = merge_layers([(name, layers[name]) for name in chain[:-1]])
    known = set(ancestors.provenance) | set(schema)
    overridden = merge_layers([(override, layers[override])]).provenance
    message = "override key is not defined by any lower layer or the schema"
    return [
        LintFinding("unused-override", "warning", path, override, message)
        for path in overridden
        if not _is_known(path, known)
    ]


def _is_known(path: str, known: set[str]) -> bool:
    """A path is known if it or a key nested under it is defined."""
    return any(path == other or other.startswith(path + ".") for other in known)
