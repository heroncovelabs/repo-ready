"""Policy linter for layered multi-environment configuration.

:func:`lint_config` resolves the chain ending at a target layer (see
:mod:`repo_ready.config_resolver_l23_b04`) and applies these rules:

- ``secret-plaintext`` (error): a key whose name looks secret-like
  (``password``, ``secret``, ``token``, ``api_key``, ``private_key``,
  ``credential``...) holds a non-empty literal string in some layer instead of
  a ``${VAR}`` reference.  Reported once per layer that sets it.
- ``production-debug`` (error): when the environment is a production one, a
  debug-like flag (``debug``, ``debug_mode``, ``*_debug``) resolves to a truthy
  value.  Attributed to the layer that set the effective value.
- ``missing-required`` (error): a key marked ``required`` in the schema is
  absent from the resolved configuration.  It has no layer provenance.
- ``unused-override`` (warning): a leaf set by the target layer of a chain of
  at least two layers that no ancestor layer defines and the schema does not
  declare, i.e. an override that overrides nothing.
- ``schema-<code>`` (error): any other schema violation (``type``, ``enum``,
  ``range``) of the resolved, un-interpolated values.  Values that still hold
  ``${VAR}`` references are not type-checked.

Findings are :class:`LintFinding` records sorted by dotted path, rule and
layer, so output is deterministic.  :func:`render_findings` formats them as
plain text.

Only the standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from repo_ready.config_resolver_l23_b04 import (
    ConfigLayer,
    FieldSpec,
    flatten,
    resolve_chain,
    resolve_config,
    validate_config,
)

__all__ = [
    "DEFAULT_PRODUCTION_ENVIRONMENTS",
    "ERROR",
    "LintFinding",
    "MISSING_REQUIRED",
    "PRODUCTION_DEBUG",
    "SECRET_PLAINTEXT",
    "UNUSED_OVERRIDE",
    "WARNING",
    "is_debug_key",
    "is_secret_key",
    "lint_config",
    "render_findings",
]

ERROR = "error"
WARNING = "warning"

SECRET_PLAINTEXT = "secret-plaintext"
PRODUCTION_DEBUG = "production-debug"
MISSING_REQUIRED = "missing-required"
UNUSED_OVERRIDE = "unused-override"

DEFAULT_PRODUCTION_ENVIRONMENTS = ("prod", "production")

_SEVERITIES = (ERROR, WARNING)
_SECRET_KEY = re.compile(
    r"(^|_)(password|passwd|pwd|secret|token|apikey|api_key|private_key|"
    r"access_key|secret_key|credentials?|auth_key)($|_)",
)
_DEBUG_KEY = re.compile(r"(^|_)debug($|_mode$|_enabled$)")
_REFERENCE_ONLY = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_.]*\}")
_TRUTHY_STRINGS = frozenset({"1", "true", "yes", "on", "enabled"})


@dataclass(frozen=True)
class LintFinding:
    """One policy finding at an exact dotted key path.

    ``layer`` names the layer responsible, or is ``None`` when no layer is
    (for example a missing required key).
    """

    path: str
    rule: str
    severity: str
    message: str
    layer: str | None = None

    def __post_init__(self) -> None:
        if self.severity not in _SEVERITIES:
            raise ValueError(f"unknown severity: {self.severity!r}")
        if not isinstance(self.path, str) or not self.path:
            raise ValueError("LintFinding path must be a non-empty string")

    def sort_key(self) -> tuple[str, str, str, str]:
        return (self.path, self.rule, self.layer or "", self.severity)


def is_secret_key(key: str) -> bool:
    """Return whether the last segment of ``key`` looks like a secret name."""
    leaf = _normalize_key(key.rsplit(".", 1)[-1])
    return bool(_SECRET_KEY.search(leaf))


def is_debug_key(key: str) -> bool:
    """Return whether the last segment of ``key`` looks like a debug flag."""
    leaf = _normalize_key(key.rsplit(".", 1)[-1])
    return bool(_DEBUG_KEY.search(leaf))


def lint_config(
    layers: Mapping[str, ConfigLayer] | Sequence[ConfigLayer],
    target: str,
    schema: Mapping[str, FieldSpec] | None = None,
    *,
    environment: str | None = None,
    production_environments: Iterable[str] = DEFAULT_PRODUCTION_ENVIRONMENTS,
) -> list[LintFinding]:
    """Lint the configuration chain ending at ``target``.

    ``environment`` defaults to ``target``; production detection compares it
    case-insensitively with ``production_environments``.  Resolution errors
    (cycles, unknown layers) propagate unchanged.  Returns sorted findings.
    """
    schema = dict(schema or {})
    resolved = resolve_config(layers, target, interpolate_values=False)
    index = {name: layer for name, layer in _iter_layers(layers)}
    chain = resolve_chain(index, target)
    env = (environment if environment is not None else target).lower()
    production = {name.lower() for name in production_environments}

    findings: list[LintFinding] = []
    findings.extend(_secret_findings(index, chain))
    if env in production:
        findings.extend(_debug_findings(resolved.values, resolved.provenance, env))
    findings.extend(_schema_findings(resolved.values, resolved.provenance, schema))
    findings.extend(_unused_override_findings(index, chain, schema))
    return sorted(set(findings), key=LintFinding.sort_key)


def render_findings(findings: Iterable[LintFinding]) -> str:
    """Render findings, one per line, sorted deterministically::

        <severity> <rule> <path> [<layer>]: <message>
    """
    lines = []
    for finding in sorted(findings, key=LintFinding.sort_key):
        layer = finding.layer if finding.layer is not None else "-"
        lines.append(
            f"{finding.severity} {finding.rule} {finding.path} [{layer}]: {finding.message}\n"
        )
    return "".join(lines)


def _iter_layers(
    layers: Mapping[str, ConfigLayer] | Sequence[ConfigLayer],
) -> Iterable[tuple[str, ConfigLayer]]:
    if isinstance(layers, Mapping):
        return list(layers.items())
    return [(layer.name, layer) for layer in layers]


def _normalize_key(key: str) -> str:
    snake = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", key)
    return re.sub(r"[^a-z0-9]+", "_", snake.lower()).strip("_")


def _is_plaintext_secret(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    stripped = value.strip()
    if not stripped:
        return False
    return not _REFERENCE_ONLY.fullmatch(stripped)


def _is_truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in _TRUTHY_STRINGS
    return False


def _secret_findings(
    index: Mapping[str, ConfigLayer], chain: Sequence[str]
) -> list[LintFinding]:
    findings = []
    for name in chain:
        for path, value in flatten(index[name].values).items():
            if is_secret_key(path) and _is_plaintext_secret(value):
                findings.append(
                    LintFinding(
                        path=path,
                        rule=SECRET_PLAINTEXT,
                        severity=ERROR,
                        message="secret-like key holds a plaintext value; use a ${VAR} reference",
                        layer=name,
                    )
                )
    return findings


def _debug_findings(
    values: Mapping[str, Any], provenance: Mapping[str, str], env: str
) -> list[LintFinding]:
    findings = []
    for path, value in flatten(values).items():
        if is_debug_key(path) and _is_truthy(value):
            findings.append(
                LintFinding(
                    path=path,
                    rule=PRODUCTION_DEBUG,
                    severity=ERROR,
                    message=f"debug flag is enabled in production environment {env!r}",
                    layer=provenance.get(path),
                )
            )
    return findings


def _schema_findings(
    values: Mapping[str, Any],
    provenance: Mapping[str, str],
    schema: Mapping[str, FieldSpec],
) -> list[LintFinding]:
    checkable = {
        path: spec
        for path, spec in schema.items()
        if not _holds_reference(values, path)
    }
    findings = []
    for violation in validate_config(values, checkable):
        if violation.code == "required":
            findings.append(
                LintFinding(
                    path=violation.path,
                    rule=MISSING_REQUIRED,
                    severity=ERROR,
                    message=violation.message,
                    layer=None,
                )
            )
        else:
            findings.append(
                LintFinding(
                    path=violation.path,
                    rule=f"schema-{violation.code}",
                    severity=ERROR,
                    message=violation.message,
                    layer=provenance.get(violation.path),
                )
            )
    return findings


def _holds_reference(values: Mapping[str, Any], path: str) -> bool:
    node: Any = values
    for part in path.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return False
        node = node[part]
    return isinstance(node, str) and "${" in node


def _unused_override_findings(
    index: Mapping[str, ConfigLayer],
    chain: Sequence[str],
    schema: Mapping[str, FieldSpec],
) -> list[LintFinding]:
    if len(chain) < 2:
        return []
    override = chain[-1]
    known: set[str] = set()
    for name in chain[:-1]:
        for path in flatten(index[name].values):
            known.update(_prefixes(path))
    declared: set[str] = set()
    for path in schema:
        declared.update(_prefixes(path))
    findings = []
    for path in flatten(index[override].values):
        if path in known or path in declared:
            continue
        findings.append(
            LintFinding(
                path=path,
                rule=UNUSED_OVERRIDE,
                severity=WARNING,
                message=f"override key is not defined by any parent of {override!r} or by the schema",
                layer=override,
            )
        )
    return findings


def _prefixes(path: str) -> set[str]:
    parts = path.split(".")
    return {".".join(parts[: i + 1]) for i in range(len(parts))}
