"""Policy linter for resolved multi-environment configuration.

``lint_config(resolved, schema=None)`` takes a :class:`ResolvedConfig` from
:func:`repo_ready.config_resolver_l23_a04.resolve_config` and reports:

- ``secret-plaintext`` (high): a secret-named key (``password``, ``api_key``,
  ``token``, ``secret``, ...) holding a non-empty plaintext string that is not a
  placeholder such as ``${VAR}`` or ``<changeme>``;
- ``production-debug`` (high): a debug flag (key whose last segment is ``debug``)
  set to ``True`` in a production environment;
- ``missing-required`` (high): a ``required`` schema key absent from the config;
- ``unused-override`` (low): an override key that no inherited layer defines.

Findings are sorted by ``(path, rule, message)``.  Each carries the exact dotted
key path, the layer that set the value (``provenance``; ``None`` when absent),
the environment and a severity.  Malformed inputs raise :class:`ConfigError`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from repo_ready.config_resolver_l23_a04 import (
    ConfigError,
    FieldSpec,
    ResolvedConfig,
    flatten,
)

__all__ = ["LintFinding", "lint_config", "is_placeholder", "SEVERITIES"]

SEVERITIES = ("high", "medium", "low")
PRODUCTION_ENVIRONMENTS = frozenset({"production", "prod"})

_SECRET_FRAGMENTS = ("apikey", "accesskey", "passwd", "password", "privatekey", "secret", "token")
_PLACEHOLDER_MARKERS = ("change_me", "change-me", "changeme", "dummy", "example", "placeholder", "replace", "your")
_PLACEHOLDER_SHAPES = (
    re.compile(r"^<[^<>]*>$"),
    re.compile(r"^\$\{?[A-Za-z_][A-Za-z0-9_]*\}?$"),
    re.compile(r"^\{\{.*\}\}$"),
    re.compile(r"^(.)\1*$"),
)


@dataclass(frozen=True)
class LintFinding:
    """One policy violation.

    ``layer`` is the layer that set the value at ``path`` (``None`` when no layer
    did, e.g. for a missing required key).
    """

    path: str
    rule: str
    severity: str
    message: str
    layer: str | None
    environment: str


def is_placeholder(value: str) -> bool:
    """Return ``True`` for empty strings and obvious placeholder values."""
    lowered = value.strip().lower()
    if not lowered:
        return True
    if any(marker in lowered for marker in _PLACEHOLDER_MARKERS):
        return True
    return any(shape.match(lowered) for shape in _PLACEHOLDER_SHAPES)


def _is_secret_path(path: str) -> bool:
    last = path.rsplit(".", 1)[-1]
    compact = re.sub(r"[^a-z0-9]", "", last.lower())
    return any(fragment in compact for fragment in _SECRET_FRAGMENTS)


def _is_debug_path(path: str) -> bool:
    return path.rsplit(".", 1)[-1].lower() == "debug"


def lint_config(
    resolved: ResolvedConfig,
    schema: Mapping[str, FieldSpec] | None = None,
    production_environments: Iterable[str] = PRODUCTION_ENVIRONMENTS,
) -> list[LintFinding]:
    """Lint ``resolved`` and return deterministic, sorted findings.

    ``schema`` (optional) supplies the ``required`` keys checked for presence.
    Raises :class:`ConfigError` if ``resolved`` is not a :class:`ResolvedConfig`
    or ``schema`` is not a mapping.
    """
    if not isinstance(resolved, ResolvedConfig):
        raise ConfigError("resolved must be a ResolvedConfig")
    if schema is not None and not isinstance(schema, Mapping):
        raise ConfigError("schema must be a mapping of path to FieldSpec")
    production = frozenset(production_environments)
    environment = resolved.environment
    is_production = environment in production
    flat = flatten(resolved.values)
    findings: list[LintFinding] = []

    def add(path: str, rule: str, severity: str, message: str) -> None:
        findings.append(
            LintFinding(path, rule, severity, message, resolved.provenance.get(path), environment)
        )

    for path, value in flat.items():
        if _is_secret_path(path) and isinstance(value, str) and not is_placeholder(value):
            add(path, "secret-plaintext", "high", f"secret-named key {path!r} holds a plaintext value")
        if is_production and _is_debug_path(path) and value is True:
            add(path, "production-debug", "high", f"debug flag {path!r} is enabled in {environment!r}")

    if schema:
        for path in sorted(schema):
            spec = schema[path]
            if not isinstance(spec, FieldSpec):
                raise ConfigError(f"schema entry {path!r} must be a FieldSpec")
            if spec.required and path not in flat:
                add(path, "missing-required", "high", f"required key {path!r} is missing")

    for path in resolved.unmatched_overrides:
        add(path, "unused-override", "low", f"override {path!r} matches no inherited key")

    return sorted(findings, key=lambda f: (f.path, f.rule, f.message))
