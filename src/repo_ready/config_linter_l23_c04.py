"""Policy linter for configurations built by :mod:`config_resolver_l23_c04`.

:func:`lint_config` resolves an environment (failing closed on inheritance
cycles and unresolved variables) and applies these rules:

- ``secret-plaintext`` (error): a secret-like key (``password``, ``token``,
  ``api_key`` ...) holds a literal string instead of a ``${VAR}`` reference,
  or any value looks like a known credential format;
- ``production-debug`` (error): a debug flag is enabled while resolving a
  production environment;
- ``missing-required-key`` (error): a ``required`` schema field is absent;
- ``invalid-value`` (error): a present value violates its schema field;
- ``unused-override-key`` (warning): an override sets a leaf path that no
  inherited layer defines, which usually means a typo.

Each :class:`LintFinding` carries the exact dotted key path, the layer that
set the value (``None`` when no layer did) and a severity.  Findings are
returned sorted by path, rule, layer and message, so output is deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from repo_ready.config_resolver_l23_c04 import (
    Field,
    Layer,
    get_path,
    merge_layers,
    resolve_config,
    validate_schema,
)

__all__ = [
    "ERROR",
    "INVALID_VALUE",
    "LintFinding",
    "MISSING_REQUIRED_KEY",
    "PRODUCTION_DEBUG",
    "SECRET_PLAINTEXT",
    "UNUSED_OVERRIDE_KEY",
    "WARNING",
    "lint_config",
]

ERROR = "error"
WARNING = "warning"

SECRET_PLAINTEXT = "secret-plaintext"
PRODUCTION_DEBUG = "production-debug"
MISSING_REQUIRED_KEY = "missing-required-key"
INVALID_VALUE = "invalid-value"
UNUSED_OVERRIDE_KEY = "unused-override-key"

DEFAULT_PRODUCTION_ENVIRONMENTS = frozenset({"prod", "production"})

_SECRET_KEY = re.compile(
    r"(password|passwd|secret|token|api_?key|private_?key|access_?key|credential)",
    re.IGNORECASE,
)
_SECRET_VALUE = re.compile(r"AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----")
_REFERENCE = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}")
_DEBUG_KEY = re.compile(r"(^|_)debug($|_)", re.IGNORECASE)
_TRUTHY = frozenset({"1", "true", "yes", "on"})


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
    layers: Iterable[Layer],
    environment: str,
    *,
    override: Layer | None = None,
    variables: Mapping[str, str] | None = None,
    schema: Mapping[str, Field] | None = None,
    production_environments: Collection[str] = DEFAULT_PRODUCTION_ENVIRONMENTS,
) -> tuple[LintFinding, ...]:
    """Resolve ``environment`` and return its policy findings, sorted."""
    layers = tuple(layers)
    resolved = resolve_config(layers, environment, override=override, variables=variables)
    findings: list[LintFinding] = []

    for path, value in _leaves(resolved.raw):
        layer = resolved.provenance[path]
        if _is_plaintext_secret(path, value):
            findings.append(
                LintFinding(path, SECRET_PLAINTEXT, ERROR, layer, "secret-like value stored in plaintext")
            )
        if environment in production_environments and _is_enabled_debug(path, get_path(resolved.values, path)):
            findings.append(
                LintFinding(path, PRODUCTION_DEBUG, ERROR, layer, f"debug flag enabled in {environment!r}")
            )

    for violation in validate_schema(resolved.values, schema or {}):
        if violation.kind == "missing":
            findings.append(
                LintFinding(violation.path, MISSING_REQUIRED_KEY, ERROR, None, violation.message)
            )
        else:
            layer = resolved.provenance.get(violation.path)
            findings.append(LintFinding(violation.path, INVALID_VALUE, ERROR, layer, violation.message))

    if override is not None:
        by_name = {layer.name: layer for layer in layers}
        inherited = merge_layers(by_name[name] for name in resolved.chain[:-1])
        for path, _ in _leaves(override.values):
            if path not in inherited.provenance:
                findings.append(
                    LintFinding(
                        path,
                        UNUSED_OVERRIDE_KEY,
                        WARNING,
                        override.name,
                        "override key is not defined by any inherited layer",
                    )
                )

    return tuple(sorted(findings, key=LintFinding.sort_key))


def _leaves(values: Mapping[str, Any], prefix: str = "") -> Iterable[tuple[str, Any]]:
    for key, value in values.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, Mapping):
            yield from _leaves(value, path)
        else:
            yield path, value


def _is_plaintext_secret(path: str, value: Any) -> bool:
    if not isinstance(value, str) or not value:
        return False
    if _SECRET_VALUE.search(value):
        return True
    key = path.rsplit(".", 1)[-1]
    return bool(_SECRET_KEY.search(key)) and not _REFERENCE.search(value)


def _is_enabled_debug(path: str, value: Any) -> bool:
    key = path.rsplit(".", 1)[-1]
    if not _DEBUG_KEY.search(key):
        return False
    if isinstance(value, bool):
        return value
    return isinstance(value, str) and value.strip().lower() in _TRUTHY
