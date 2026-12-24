"""Lint a layered configuration chain against deployment policy rules.

:func:`lint_config` merges the chain ending at a target layer (see
:mod:`repo_ready.config_resolver_l23_a04`) without expanding variables, so the
values checked are exactly what the layers contain, and reports:

- ``secret-plaintext`` (error): a string leaf whose key looks like a secret
  (password, token, api key, ...) holds a literal value instead of a
  ``${VAR}`` reference, or any string leaf matches a known credential shape
  (AWS access key id, PEM private key header);
- ``production-debug`` (error): a debug flag is enabled while the chain is a
  production one (any layer named ``prod`` or ``production`` unless
  ``production`` is passed explicitly);
- ``missing-required`` (error): a key the schema marks as required is absent;
- ``unused-override`` (warning): the target layer of a multi-layer chain sets
  a key that no ancestor defines and the schema does not declare, or repeats
  the inherited value so the override has no effect.

Findings carry the dotted key path, the layer that set the value (``None``
for missing keys) and a severity, and are sorted by path, rule, layer and
message so reports are deterministic.

Only the standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

from repo_ready.config_resolver_l23_a04 import (
    FieldSpec,
    Layer,
    flatten_leaves,
    lookup,
    merge_layers,
)

__all__ = [
    "ERROR",
    "MISSING_REQUIRED",
    "PRODUCTION_DEBUG",
    "PRODUCTION_LAYER_NAMES",
    "RULES",
    "SECRET_PLAINTEXT",
    "UNUSED_OVERRIDE",
    "WARNING",
    "LintFinding",
    "LintReport",
    "lint_config",
]

ERROR = "error"
WARNING = "warning"

SECRET_PLAINTEXT = "secret-plaintext"
PRODUCTION_DEBUG = "production-debug"
MISSING_REQUIRED = "missing-required"
UNUSED_OVERRIDE = "unused-override"

RULES = {
    SECRET_PLAINTEXT: ERROR,
    PRODUCTION_DEBUG: ERROR,
    MISSING_REQUIRED: ERROR,
    UNUSED_OVERRIDE: WARNING,
}

PRODUCTION_LAYER_NAMES = frozenset({"prod", "production"})

_SECRET_KEY = re.compile(
    r"pass(word|wd)?|secret|token|api[_-]?key|private[_-]?key|access[_-]?key"
    r"|credentials?",
    re.IGNORECASE,
)
_SECRET_VALUE_SHAPES = (
    ("an AWS access key id", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("a private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
)
_REFERENCE = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}")
_DEBUG_KEY = re.compile(r"(^|[_-])debug($|[_-])", re.IGNORECASE)
_TRUTHY_STRINGS = frozenset({"1", "true", "yes", "on"})


@dataclass(frozen=True)
class LintFinding:
    """One policy violation at a dotted key path."""

    rule: str
    severity: str
    path: str
    layer: str | None
    message: str

    def sort_key(self) -> tuple[str, str, str, str]:
        return (self.path, self.rule, self.layer or "", self.message)


@dataclass(frozen=True)
class LintReport:
    """Sorted findings for the chain ending at ``target``."""

    target: str
    chain: tuple[str, ...]
    findings: tuple[LintFinding, ...]

    @property
    def ok(self) -> bool:
        return not any(finding.severity == ERROR for finding in self.findings)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "chain": list(self.chain),
            "ok": self.ok,
            "findings": [asdict(finding) for finding in self.findings],
        }


def _finding(rule: str, path: str, layer: str | None, message: str) -> LintFinding:
    return LintFinding(rule, RULES[rule], path, layer, message)


def _is_enabled(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in _TRUTHY_STRINGS
    return False


def _secret_findings(
    leaves: Mapping[str, Any], provenance: Mapping[str, str]
) -> list[LintFinding]:
    findings = []
    for path, value in leaves.items():
        if not isinstance(value, str) or not value:
            continue
        layer = provenance.get(path)
        key = path.rsplit(".", 1)[-1]
        if _SECRET_KEY.search(key) and not _REFERENCE.search(value):
            findings.append(
                _finding(
                    SECRET_PLAINTEXT,
                    path,
                    layer,
                    "secret-like key holds a plaintext value; use a ${VAR} reference",
                )
            )
            continue
        for label, shape in _SECRET_VALUE_SHAPES:
            if shape.search(value):
                findings.append(
                    _finding(
                        SECRET_PLAINTEXT, path, layer, f"value looks like {label}"
                    )
                )
                break
    return findings


def _debug_findings(
    leaves: Mapping[str, Any], provenance: Mapping[str, str]
) -> list[LintFinding]:
    return [
        _finding(
            PRODUCTION_DEBUG,
            path,
            provenance.get(path),
            "debug flag is enabled in a production chain",
        )
        for path, value in leaves.items()
        if _DEBUG_KEY.search(path.rsplit(".", 1)[-1]) and _is_enabled(value)
    ]


def _missing_required_findings(
    values: Mapping[str, Any], schema: Mapping[str, FieldSpec]
) -> list[LintFinding]:
    missing = object()
    return [
        _finding(MISSING_REQUIRED, path, None, "required key is missing")
        for path, spec in schema.items()
        if spec.required and lookup(values, path, missing) is missing
    ]


def _unused_override_findings(
    layers: Mapping[str, Layer],
    chain: tuple[str, ...],
    schema: Mapping[str, FieldSpec],
) -> list[LintFinding]:
    if len(chain) < 2:
        return []
    *ancestors, target = chain
    inherited = merge_layers(
        [layers[name] for name in ancestors], ancestors[-1]
    ).values
    inherited_leaves = flatten_leaves(inherited)
    findings = []
    for path, value in flatten_leaves(layers[target].data).items():
        if path in inherited_leaves:
            if inherited_leaves[path] == value:
                findings.append(
                    _finding(
                        UNUSED_OVERRIDE,
                        path,
                        target,
                        "override repeats the inherited value and has no effect",
                    )
                )
        elif path not in schema:
            findings.append(
                _finding(
                    UNUSED_OVERRIDE,
                    path,
                    target,
                    "override key is not defined by any parent layer or the schema",
                )
            )
    return findings


def lint_config(
    layers: Iterable[Layer],
    target: str,
    *,
    schema: Mapping[str, FieldSpec] | None = None,
    production: bool | None = None,
) -> LintReport:
    """Lint the chain ending at ``target`` and return a sorted report.

    ``production`` forces the production rules on or off; by default they
    apply when any layer in the chain is named ``prod`` or ``production``.
    """
    layers = list(layers)
    merged = merge_layers(layers, target)
    index = {layer.name: layer for layer in layers}
    schema = schema or {}
    if production is None:
        production = any(
            name.lower() in PRODUCTION_LAYER_NAMES for name in merged.chain
        )
    leaves = flatten_leaves(merged.values)

    findings = _secret_findings(leaves, merged.provenance)
    if production:
        findings += _debug_findings(leaves, merged.provenance)
    findings += _missing_required_findings(merged.values, schema)
    findings += _unused_override_findings(index, merged.chain, schema)
    return LintReport(
        target, merged.chain, tuple(sorted(findings, key=LintFinding.sort_key))
    )
