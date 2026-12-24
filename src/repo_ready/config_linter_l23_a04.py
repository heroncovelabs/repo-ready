"""Lint a resolved multi-environment configuration against policy rules.

Pure standard library.  :func:`lint_config` takes a
:class:`~repo_ready.config_resolver_l23_a04.ResolvedConfig` and reports a
:class:`LintFinding` for every policy breach, each carrying the exact dotted
key path, the layer that set the value and a severity:

- ``plaintext_secret`` (error): a secret-like key (``password``, ``token``,
  ``api_key`` ...) holding a literal value instead of a ``${VAR}`` reference,
  or any value that looks like a credential (cloud access key, private key
  block, GitHub token) regardless of its key name;
- ``production_debug`` (error): a debug flag switched on when the target
  environment is production;
- ``missing_required`` (error): a key the schema marks as required is absent;
- ``invalid_value`` (error): a value failing its schema type, enum or range;
- ``unused_override`` (warning): a key set by an ``override`` layer that no
  earlier layer defines and the schema does not declare, so it overrides
  nothing (usually a typo).

Findings are sorted by path, then rule, then layer, so output is stable.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from repo_ready.config_resolver_l23_a04 import (
    FieldSpec,
    ResolvedConfig,
    iter_leaves,
    validate_schema,
)

__all__ = [
    "PRODUCTION_ENVIRONMENTS",
    "LintFinding",
    "lint_config",
]

#: Environment names treated as production.
PRODUCTION_ENVIRONMENTS: frozenset[str] = frozenset({"prod", "production", "live"})

_SECRET_KEY = re.compile(
    r"(password|passwd|secret|token|api[_-]?key|private[_-]?key|credential|access[_-]?key)",
    re.IGNORECASE,
)
_SECRET_VALUE = re.compile(
    r"(AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{36,})"
)
_REFERENCE = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}")
_DEBUG_KEY = re.compile(r"(^|_)debug($|_)", re.IGNORECASE)
_TRUTHY = frozenset({"1", "true", "yes", "on"})


@dataclass(frozen=True)
class LintFinding:
    """One policy breach at a dotted key path."""

    path: str
    rule: str
    severity: str
    #: Layer that set the value, or ``None`` when the key is absent.
    layer: str | None
    message: str

    def sort_key(self) -> tuple[str, str, str]:
        return (self.path, self.rule, self.layer or "")


def lint_config(
    config: ResolvedConfig,
    environment: str,
    schema: Mapping[str, FieldSpec] | None = None,
) -> list[LintFinding]:
    """Return the sorted policy findings for *config* resolved for *environment*."""
    schema = schema or {}
    findings: list[LintFinding] = []
    findings.extend(_secret_findings(config))
    if environment.lower() in PRODUCTION_ENVIRONMENTS:
        findings.extend(_debug_findings(config, environment))
    findings.extend(_schema_findings(config, schema))
    findings.extend(_unused_override_findings(config, schema))
    return sorted(findings, key=LintFinding.sort_key)


def _secret_findings(config: ResolvedConfig) -> Iterable[LintFinding]:
    for path, value in iter_leaves(config.raw):
        if not isinstance(value, str) or not value or _REFERENCE.fullmatch(value):
            continue
        key = path.rsplit(".", 1)[-1]
        if _SECRET_KEY.search(key):
            reason = "secret-like key holds a plaintext value; use a ${VAR} reference"
        elif _SECRET_VALUE.search(value):
            reason = "value looks like a plaintext credential"
        else:
            continue
        yield LintFinding(path, "plaintext_secret", "error", config.provenance.get(path), reason)


def _debug_findings(config: ResolvedConfig, environment: str) -> Iterable[LintFinding]:
    for path, value in iter_leaves(config.values):
        key = path.rsplit(".", 1)[-1]
        if _DEBUG_KEY.search(key) and _is_truthy(value):
            yield LintFinding(
                path,
                "production_debug",
                "error",
                config.provenance.get(path),
                f"debug flag is enabled in {environment}",
            )


def _is_truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in _TRUTHY
    return False


def _schema_findings(config: ResolvedConfig, schema: Mapping[str, FieldSpec]) -> Iterable[LintFinding]:
    for violation in validate_schema(config.values, schema):
        rule = "missing_required" if violation.rule == "required" else "invalid_value"
        yield LintFinding(
            violation.path, rule, "error", config.provenance.get(violation.path), violation.message
        )


def _unused_override_findings(
    config: ResolvedConfig, schema: Mapping[str, FieldSpec]
) -> Iterable[LintFinding]:
    known: set[str] = set(schema)
    for layer in config.chain:
        leaves = [path for path, _ in iter_leaves(layer.values)]
        if layer.kind == "override":
            for path in leaves:
                if not _is_known(path, known):
                    yield LintFinding(
                        path,
                        "unused_override",
                        "warning",
                        layer.name,
                        "override key is not defined by any earlier layer or the schema",
                    )
        known.update(leaves)


def _is_known(path: str, known: set[str]) -> bool:
    return any(
        path == other or path.startswith(f"{other}.") or other.startswith(f"{path}.")
        for other in known
    )
