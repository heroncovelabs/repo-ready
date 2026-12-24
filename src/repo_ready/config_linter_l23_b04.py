"""Policy linter for configurations produced by ``config_resolver_l23_b04``.

``lint_config(resolved, schema=None)`` applies four rules and returns
:class:`LintFinding` objects sorted by ``(path, rule, message)``:

- ``secret-plaintext`` (error): a secret-named leaf (``password``, ``token``,
  ``api_key``, ...) holds a non-empty string written literally in a layer.
  Leaves whose value was injected from ``${NAME}`` are accepted.
- ``production-debug`` (error): a debug-named leaf is ``True`` in a production
  environment (``production`` or ``prod``).
- ``missing-required`` (error): a schema field marked ``required`` is absent
  from the resolved values.
- ``unused-override`` (warning): an override leaf that no inherited layer set.

Each finding carries the exact dotted path and the layer that set the value
(``""`` when the key is absent, ``"override"`` for overrides). Findings are
plain data; the linter never prints or mutates the configuration, and it never
echoes the secret value itself.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

from .config_resolver_l23_b04 import FieldSpec, ResolvedConfig, _lookup

__all__ = [
    "PRODUCTION_ENVIRONMENTS",
    "RULES",
    "SEVERITIES",
    "LintFinding",
    "lint_config",
]

PRODUCTION_ENVIRONMENTS = frozenset({"production", "prod"})
SEVERITIES = ("error", "warning")
RULES = ("missing-required", "production-debug", "secret-plaintext", "unused-override")

# Fragments of a compacted (lower-cased, alphanumeric-only) key name that mark it as secret.
_SECRET_NAME_FRAGMENTS = ("accesskey", "apikey", "passwd", "password", "privatekey", "secret", "token")


@dataclass(frozen=True)
class LintFinding:
    """One policy violation at dotted ``path``; ``layer`` is the provenance layer."""

    rule: str
    severity: str
    path: str
    layer: str
    message: str


def _leaves(mapping: Mapping[str, object], prefix: str = "") -> list[tuple[str, object]]:
    items: list[tuple[str, object]] = []
    for key, value in mapping.items():
        path = f"{prefix}{key}"
        if isinstance(value, Mapping):
            items.extend(_leaves(value, path + "."))
        else:
            items.append((path, value))
    return items


def _is_secret_name(name: str) -> bool:
    compact = re.sub(r"[^a-z0-9]", "", name.lower())
    return any(fragment in compact for fragment in _SECRET_NAME_FRAGMENTS)


def _is_debug_name(name: str) -> bool:
    return "debug" in name.lower()


def lint_config(resolved: ResolvedConfig, schema: Mapping[str, FieldSpec] | None = None) -> list[LintFinding]:
    """Lint ``resolved`` and return findings sorted by ``(path, rule, message)``.

    ``schema`` supplies the ``required`` fields for the ``missing-required`` rule;
    without it that rule is skipped. Raises ``TypeError`` for a wrong ``resolved``
    type and ``ValueError`` for a schema entry that is not a :class:`FieldSpec`.
    """
    if not isinstance(resolved, ResolvedConfig):
        raise TypeError("lint_config expects a ResolvedConfig")
    schema = {} if schema is None else schema
    if not isinstance(schema, Mapping):
        raise TypeError("schema must be a mapping or None")
    for path, spec in schema.items():
        if not isinstance(spec, FieldSpec):
            raise ValueError(f"schema entry {path!r} must be a FieldSpec")

    findings: list[LintFinding] = []
    is_production = resolved.environment in PRODUCTION_ENVIRONMENTS
    for path, value in _leaves(resolved.values):
        layer = resolved.provenance.get(path, "")
        leaf = path.rsplit(".", 1)[-1]
        injected = path in resolved.interpolated_keys
        if _is_secret_name(leaf) and isinstance(value, str) and value and not injected:
            findings.append(
                LintFinding("secret-plaintext", "error", path, layer, f"secret {path!r} is set to a plaintext value")
            )
        if is_production and _is_debug_name(leaf) and value is True:
            findings.append(
                LintFinding("production-debug", "error", path, layer, f"debug flag {path!r} is enabled in {resolved.environment}")
            )

    for path in sorted(schema):
        spec = schema[path]
        if spec.required and not _lookup(resolved.values, path)[0]:
            findings.append(LintFinding("missing-required", "error", path, "", f"required key {path!r} is missing"))

    for path in resolved.unmatched_override_keys:
        findings.append(
            LintFinding("unused-override", "warning", path, "override", f"override {path!r} matches no inherited key")
        )

    return sorted(findings, key=lambda f: (f.path, f.rule, f.message))
