"""Policy linter for layered multi-environment configuration.

``lint_config(layers, target, schema, variables)`` resolves ``target`` with
``config_resolver_l23_c04`` and reports:

- ``secret-plaintext`` (error): a leaf in any layer of the chain whose key name
  looks secret (``password``, ``api_key``, ``token``, ...) and holds a literal
  string instead of a ``${VAR}`` reference, or whose value has a well-known
  token shape (AWS access key id, private key block);
- ``production-debug`` (error): a debug flag that resolves to a truthy value
  when the chain includes a production layer (``prod`` or ``production``);
- ``missing-required`` (error): a required schema key absent after merging;
- ``schema-invalid`` (error): a present key that fails its schema type,
  choices or range;
- ``unused-override`` (warning): a key introduced by a non-root layer that no
  ancestor layer defines and the schema does not declare, so it overrides
  nothing (usually a typo).

Findings carry the exact dotted key path, the layer that set the value and a
severity, and are sorted by path, rule and layer. Unresolved ``${VAR}``
references raise ``UnresolvedVariableError`` rather than producing a report.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from repo_ready.config_resolver_l23_c04 import (
    FieldSpec,
    Layer,
    flatten,
    get_path,
    resolve_config,
    validate_config,
)

__all__ = ["ERROR", "WARNING", "LintFinding", "lint_config"]

ERROR = "error"
WARNING = "warning"

PRODUCTION_LAYERS = frozenset({"prod", "production"})

# Fragments of a compacted (lower-cased, alphanumeric-only) key name that mark it as secret.
_SECRET_NAME_FRAGMENTS = ("apikey", "passwd", "password", "privatekey", "secret", "token")
_SECRET_VALUE_SHAPES = (
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----"),
)
_REFERENCE = re.compile(r"^\$\{[A-Za-z_][A-Za-z0-9_]*\}$")
_TRUTHY_STRINGS = frozenset({"1", "on", "true", "yes"})


@dataclass(frozen=True)
class LintFinding:
    path: str
    rule: str
    severity: str
    # Layer that set the value; ``None`` when the key is missing everywhere.
    layer: str | None
    message: str

    def sort_key(self) -> tuple[str, str, str]:
        return (self.path, self.rule, self.layer or "")


def lint_config(
    layers: Mapping[str, Layer],
    target: str,
    schema: Mapping[str, FieldSpec] | None = None,
    variables: Mapping[str, str] | None = None,
) -> list[LintFinding]:
    schema = schema or {}
    resolved = resolve_config(layers, target, variables)
    findings: list[LintFinding] = []

    seen_paths: set[str] = set()
    for index, name in enumerate(resolved.chain):
        for path, value in flatten(layers[name].values):
            if _is_plaintext_secret(path, value):
                findings.append(
                    LintFinding(path, "secret-plaintext", ERROR, name, "secret-like value stored in plaintext")
                )
            if index > 0 and not _overlaps(path, seen_paths) and not _overlaps(path, schema):
                findings.append(
                    LintFinding(path, "unused-override", WARNING, name, "override key is not defined by any parent layer or the schema")
                )
        seen_paths.update(path for path, _ in flatten(layers[name].values))

    if PRODUCTION_LAYERS & {name.lower() for name in resolved.chain}:
        for path, value in flatten(resolved.values):
            if "debug" in path.rsplit(".", 1)[-1].lower() and _is_truthy(value):
                findings.append(
                    LintFinding(path, "production-debug", ERROR, resolved.provenance.get(path), "debug flag enabled in production")
                )

    for violation in validate_config(resolved.values, schema, resolved.provenance):
        found, _ = get_path(resolved.values, violation.path)
        rule = "schema-invalid" if found else "missing-required"
        findings.append(LintFinding(violation.path, rule, ERROR, violation.layer, violation.message))

    return sorted(findings, key=LintFinding.sort_key)


def _is_plaintext_secret(path: str, value: Any) -> bool:
    if not isinstance(value, str) or not value or _REFERENCE.match(value):
        return False
    if any(shape.search(value) for shape in _SECRET_VALUE_SHAPES):
        return True
    compact = re.sub(r"[^a-z0-9]", "", path.rsplit(".", 1)[-1].lower())
    return any(fragment in compact for fragment in _SECRET_NAME_FRAGMENTS)


def _is_truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in _TRUTHY_STRINGS
    return value is True or (isinstance(value, (int, float)) and value != 0)


def _overlaps(path: str, known: Iterable[str]) -> bool:
    """True if ``known`` holds ``path`` itself, one of its ancestors or one of its descendants."""
    return any(key == path or key.startswith(path + ".") or path.startswith(key + ".") for key in known)
