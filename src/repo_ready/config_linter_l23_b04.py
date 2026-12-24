"""Policy linter for configurations resolved by :mod:`config_resolver_l23_b04`.

:func:`lint_config` inspects a :class:`ResolvedConfig` and returns
:class:`Finding` records for these rules:

- ``secret-plaintext`` (error): a leaf whose key looks like a secret
  (``password``, ``secret``, ``token``, ``api_key`` ...) holds a non-empty
  literal string, or any leaf holds a value shaped like a known credential
  (AWS access key id, PEM private key).  Values written purely as
  ``${VAR}`` references or with a secret-manager scheme (``vault:``,
  ``secret://``, ``env:`` ...) are allowed.  The check runs on the raw,
  pre-interpolation values so references are judged as written.
- ``production-debug`` (error): in a production environment a debug-like
  flag (``debug``, ``debug_mode``, ``*_debug`` ...) is enabled.
- ``missing-required`` (error): a key the schema marks required is absent.
- ``unused-override`` (warning): an override layer sets a key that no lower
  layer defines and the schema does not declare, which usually means a typo.

Every finding carries its exact dotted path, the layer that set the value
(``None`` when the key is absent) and a severity.  Findings are returned
sorted by severity (errors first), then path, rule, layer and message, so the
output is deterministic.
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
    get_path,
    merge_layers,
)

__all__ = [
    "ERROR",
    "Finding",
    "INFO",
    "MISSING_REQUIRED",
    "PRODUCTION_DEBUG",
    "SECRET_PLAINTEXT",
    "UNUSED_OVERRIDE",
    "WARNING",
    "is_production",
    "lint_config",
    "render_findings",
]

ERROR = "error"
WARNING = "warning"
INFO = "info"
_SEVERITY_RANK = {ERROR: 0, WARNING: 1, INFO: 2}

SECRET_PLAINTEXT = "secret-plaintext"
PRODUCTION_DEBUG = "production-debug"
MISSING_REQUIRED = "missing-required"
UNUSED_OVERRIDE = "unused-override"

DEFAULT_PRODUCTION_NAMES = ("prod", "production")

_SECRET_KEY = re.compile(
    r"(^|_)(password|passwd|pwd|secret|token|api_?key|apikey|private_?key|credentials?|access_?key)($|_)",
    re.IGNORECASE,
)
_SECRET_VALUE = (
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
)
_REFERENCE_ONLY = re.compile(r"^\s*\$\{[^}]+\}\s*$")
_SECRET_SCHEMES = ("vault:", "secret://", "secrets://", "env:", "kms:", "ssm:", "aws-sm:", "file:")
_DEBUG_KEY = re.compile(r"(^|_)debug($|_)", re.IGNORECASE)
_TRUTHY_STRINGS = {"1", "true", "yes", "on", "enabled"}


@dataclass(frozen=True)
class Finding:
    """One policy violation."""

    rule: str
    severity: str
    path: str
    layer: str | None
    message: str

    def __post_init__(self) -> None:
        if self.severity not in _SEVERITY_RANK:
            raise ValueError(f"unknown severity {self.severity!r}")

    def sort_key(self) -> tuple[int, str, str, str, str]:
        return (_SEVERITY_RANK[self.severity], self.path, self.rule, self.layer or "", self.message)


def is_production(name: str, production_names: Iterable[str] = DEFAULT_PRODUCTION_NAMES) -> bool:
    """True when environment/layer ``name`` denotes production."""
    lowered = name.lower()
    names = {n.lower() for n in production_names}
    if lowered in names:
        return True
    return any(part in names for part in re.split(r"[-_.]", lowered))


def _leaf_key(path: str) -> str:
    return path.rsplit(".", 1)[-1]


def _is_secret_reference(value: str) -> bool:
    stripped = value.strip()
    if _REFERENCE_ONLY.match(stripped):
        return True
    return stripped.lower().startswith(_SECRET_SCHEMES)


def _check_secrets(raw_leaves: Mapping[str, Any], provenance: Mapping[str, str]) -> list[Finding]:
    findings = []
    for path, value in raw_leaves.items():
        if not isinstance(value, str) or not value.strip():
            continue
        layer = provenance.get(path)
        if any(p.search(value) for p in _SECRET_VALUE):
            findings.append(
                Finding(SECRET_PLAINTEXT, ERROR, path, layer, "value looks like a plaintext credential")
            )
            continue
        if _SECRET_KEY.search(_leaf_key(path)) and not _is_secret_reference(value):
            findings.append(
                Finding(
                    SECRET_PLAINTEXT,
                    ERROR,
                    path,
                    layer,
                    "secret-like key holds a plaintext value; use a ${VAR} reference or secret manager",
                )
            )
    return findings


def _is_enabled(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in _TRUTHY_STRINGS
    return False


def _check_debug(leaves: Mapping[str, Any], provenance: Mapping[str, str]) -> list[Finding]:
    return [
        Finding(PRODUCTION_DEBUG, ERROR, path, provenance.get(path), "debug flag is enabled in production")
        for path, value in leaves.items()
        if _DEBUG_KEY.search(_leaf_key(path)) and _is_enabled(value)
    ]


_ABSENT = object()


def _check_required(values: Mapping[str, Any], schema: Mapping[str, FieldSpec]) -> list[Finding]:
    return [
        Finding(MISSING_REQUIRED, ERROR, path, None, "required key is missing")
        for path in sorted(schema)
        if schema[path].required and get_path(values, path, _ABSENT) is _ABSENT
    ]


def _declared(path: str, known: Iterable[str]) -> bool:
    for other in known:
        if other == path or other.startswith(path + ".") or path.startswith(other + "."):
            return True
    return False


def _check_unused_overrides(
    resolved: ResolvedConfig,
    override_layers: Iterable[str],
    schema: Mapping[str, FieldSpec],
) -> list[Finding]:
    findings = []
    overrides = set(override_layers)
    for index, layer in enumerate(resolved.layers):
        if layer.name not in overrides:
            continue
        lower, _ = merge_layers(l for l in resolved.layers[:index] if l.name not in overrides)
        known = list(flatten(lower)) + list(schema)
        for path in flatten(layer.values):
            if not _declared(path, known):
                findings.append(
                    Finding(
                        UNUSED_OVERRIDE,
                        WARNING,
                        path,
                        layer.name,
                        "override key is not defined by any lower layer or the schema",
                    )
                )
    return findings


def lint_config(
    resolved: ResolvedConfig,
    *,
    schema: Mapping[str, FieldSpec] | None = None,
    environment: str | None = None,
    production_names: Iterable[str] = DEFAULT_PRODUCTION_NAMES,
    override_layers: Iterable[str] | None = None,
) -> list[Finding]:
    """Lint ``resolved`` and return sorted findings.

    ``environment`` names the environment for the production check; when
    omitted, the config counts as production if any layer in its chain has a
    production-like name.  ``override_layers`` defaults to the target layer
    when the chain has more than one layer.
    """
    schema = dict(schema or {})
    production_names = tuple(production_names)
    raw_leaves = flatten(resolved.raw)
    leaves = flatten(resolved.values)
    provenance = resolved.provenance

    findings = _check_secrets(raw_leaves, provenance)

    if environment is not None:
        production = is_production(environment, production_names)
    else:
        production = any(is_production(name, production_names) for name in resolved.chain)
    if production:
        findings.extend(_check_debug(leaves, provenance))

    findings.extend(_check_required(resolved.values, schema))

    if override_layers is None:
        override_layers = (resolved.chain[-1],) if len(resolved.chain) > 1 else ()
    findings.extend(_check_unused_overrides(resolved, override_layers, schema))

    return sorted(set(findings), key=Finding.sort_key)


def render_findings(findings: Iterable[Finding]) -> str:
    """Render findings as sorted ``severity rule path [layer]: message`` lines."""
    lines = [
        f"{f.severity} {f.rule} {f.path} [{f.layer or '-'}]: {f.message}"
        for f in sorted(findings, key=Finding.sort_key)
    ]
    return "\n".join(lines) + ("\n" if lines else "")
