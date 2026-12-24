"""Policy linter for layered multi-environment configuration.

Pure standard library.  :func:`lint_config` resolves the inheritance chain of
a target layer with :mod:`repo_ready.config_resolver_l23_d04` (raw values, no
interpolation) and reports a :class:`LintFinding` for each policy breach:

- ``secret-plaintext`` (error): a leaf in any layer of the chain whose key
  looks secret (``password``, ``token``, ``api_key`` ...) or whose value looks
  like a credential (AWS access key id, private key block, GitHub token) and
  that is stored as plain text rather than a ``${VAR}`` reference;
- ``production-debug`` (error): a debug flag that resolves truthy when the
  chain includes a production layer (see :data:`PRODUCTION_LAYERS`);
- ``missing-required`` (error): a key the schema marks ``required`` that the
  resolved configuration does not set;
- ``unused-override`` (warning): a key a non-root layer sets that no parent
  layer defines and the schema does not declare, which usually means a typo.

Every finding carries the exact dotted key path, the layer it comes from and
its severity.  Findings are sorted by ``(path, rule, layer)``.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any

from repo_ready.config_resolver_l23_d04 import FieldSpec, Layer, flatten, resolve

__all__ = [
    "DEBUG_KEYS",
    "PRODUCTION_LAYERS",
    "LintFinding",
    "lint_config",
]

#: Layer names (case-insensitive) that mark a chain as production.
PRODUCTION_LAYERS = frozenset({"prod", "production"})

#: Final key segments (case-insensitive) treated as debug flags.
DEBUG_KEYS = frozenset({"debug", "debug_mode", "debug_enabled"})

_SECRET_KEY = re.compile(r"passw(or)?d|secret|token|api[_-]?key|private[_-]?key|credential", re.IGNORECASE)
_SECRET_VALUE = re.compile(
    r"AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{36}"
)
_TRUTHY = frozenset({"1", "true", "yes", "on"})


@dataclass(frozen=True, order=True)
class LintFinding:
    """One policy breach at a dotted key path, attributed to a layer."""

    path: str
    rule: str
    layer: str
    severity: str
    message: str


def lint_config(
    layers: Mapping[str, Layer],
    target: str,
    schema: Mapping[str, FieldSpec] | None = None,
    production_layers: Collection[str] = PRODUCTION_LAYERS,
) -> list[LintFinding]:
    """Lint the configuration chain ending at *target*; return sorted findings."""
    schema = schema or {}
    resolved = resolve(layers, target)
    flat = flatten(resolved.values)
    findings = _secret_findings(layers, resolved.chain)
    findings += _unused_override_findings(layers, resolved.chain, schema)
    findings += [
        LintFinding(path, "missing-required", target, "error", "required key is not set by any layer")
        for path, spec in schema.items()
        if spec.required and path not in flat
    ]
    production = {name.lower() for name in production_layers}
    if any(name.lower() in production for name in resolved.chain):
        findings += [
            LintFinding(
                path,
                "production-debug",
                resolved.provenance[path],
                "error",
                f"debug flag is enabled ({value!r}) in a production configuration",
            )
            for path, value in flat.items()
            if path.rsplit(".", 1)[-1].lower() in DEBUG_KEYS and _is_truthy(value)
        ]
    return sorted(findings)


def _secret_findings(layers: Mapping[str, Layer], chain: tuple[str, ...]) -> list[LintFinding]:
    findings = []
    for name in chain:
        for path, value in flatten(layers[name].values).items():
            if not isinstance(value, str) or not value or "${" in value:
                continue
            if _SECRET_VALUE.search(value):
                reason = "value looks like a credential"
            elif _SECRET_KEY.search(path.rsplit(".", 1)[-1]):
                reason = "secret-like key holds a plaintext value"
            else:
                continue
            findings.append(
                LintFinding(path, "secret-plaintext", name, "error", f"{reason}; use a ${{VAR}} reference")
            )
    return findings


def _unused_override_findings(
    layers: Mapping[str, Layer], chain: tuple[str, ...], schema: Mapping[str, FieldSpec]
) -> list[LintFinding]:
    findings = []
    known = set(flatten(layers[chain[0]].values))
    for name in chain[1:]:
        paths = set(flatten(layers[name].values))
        findings += [
            LintFinding(path, "unused-override", name, "warning", "key is not defined by any parent layer or schema")
            for path in paths - known
            if path not in schema
        ]
        known |= paths
    return findings


def _is_truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in _TRUTHY
    return value is True or (isinstance(value, int) and value == 1)
