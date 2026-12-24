"""Policy linter for layered multi-environment configuration.

Pure standard library.  :func:`lint_config` resolves a target layer with
:func:`repo_ready.config_resolver_l23_b04.resolve` and reports a
:class:`LintFinding` per problem, each carrying the exact dotted key path, the
layer that set the value (``None`` when no layer did) and a severity:

- ``secret-plaintext`` (error): a secret-like key (password, token, api key,
  ...) holding a literal string, or any value shaped like a known credential.
  ``${VAR}`` placeholders and secret-manager references are accepted;
- ``production-debug`` (error): a truthy ``debug`` flag when the chain contains
  a production layer (see :data:`PRODUCTION_ENVIRONMENTS`);
- ``missing-required`` (error): a schema ``required`` key absent after merging;
- ``schema-invalid`` (error): a value failing its schema type, enum or range;
- ``unused-override`` (warning): a key set by a child layer that no ancestor
  layer defines and the schema does not declare, so it overrides nothing.

Findings are sorted by severity (errors first), then path, rule and layer.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from repo_ready.config_resolver_l23_b04 import Layer, SchemaField, flatten, resolve, validate

__all__ = ["PRODUCTION_ENVIRONMENTS", "LintFinding", "lint_config"]

#: Layer names (lowercased) that mark a chain as production.
PRODUCTION_ENVIRONMENTS = frozenset({"prod", "production"})

_SEVERITY_RANK = {"error": 0, "warning": 1}
_SECRET_KEY = re.compile(
    r"(password|passwd|secret|token|api[_-]?key|private[_-]?key|access[_-]?key|credential)",
    re.IGNORECASE,
)
_SECRET_VALUE = re.compile(
    r"(AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{36}|xox[abprs]-[A-Za-z0-9-]{10,})"
)
_REFERENCE = re.compile(r"^(\$\{[^}]+\}|vault:.+|secret://.+|env:.+|arn:aws:secretsmanager:.+)$")
_TRUTHY = frozenset({"true", "1", "yes", "on"})


@dataclass(frozen=True)
class LintFinding:
    """One policy finding at a dotted key path."""

    path: str
    rule: str
    severity: str
    layer: str | None
    message: str

    def sort_key(self) -> tuple[int, str, str, str]:
        return (_SEVERITY_RANK[self.severity], self.path, self.rule, self.layer or "")


def _is_truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in _TRUTHY
    return value is True or (isinstance(value, int) and value == 1)


def _secret_findings(leaves: Mapping[str, Any], provenance: Mapping[str, str]) -> list[LintFinding]:
    findings = []
    for path, value in leaves.items():
        if not isinstance(value, str) or not value or _REFERENCE.match(value):
            continue
        key = path.rsplit(".", 1)[-1]
        if _SECRET_KEY.search(key) or _SECRET_VALUE.search(value):
            findings.append(
                LintFinding(path, "secret-plaintext", "error", provenance.get(path), "secret-like value stored in plaintext")
            )
    return findings


def _debug_findings(leaves: Mapping[str, Any], provenance: Mapping[str, str]) -> list[LintFinding]:
    return [
        LintFinding(path, "production-debug", "error", provenance.get(path), "debug flag enabled in production")
        for path, value in leaves.items()
        if "debug" in path.rsplit(".", 1)[-1].lower() and _is_truthy(value)
    ]


def _is_covered(path: str, known: Iterable[str]) -> bool:
    return any(path == other or path.startswith(f"{other}.") or other.startswith(f"{path}.") for other in known)


def _unused_override_findings(
    layers: Mapping[str, Layer], chain: list[str], schema: Mapping[str, SchemaField]
) -> list[LintFinding]:
    findings = []
    known: set[str] = set()
    for index, name in enumerate(chain):
        paths = flatten(layers[name].values)
        if index > 0:
            findings.extend(
                LintFinding(path, "unused-override", "warning", name, "override key is not defined by any parent layer")
                for path in paths
                if not _is_covered(path, known) and not _is_covered(path, schema)
            )
        known.update(paths)
    return findings


def lint_config(
    layers: Mapping[str, Layer] | Iterable[Layer],
    target: str,
    schema: Mapping[str, SchemaField] | None = None,
) -> list[LintFinding]:
    """Resolve ``target`` and return its sorted policy findings."""
    if not isinstance(layers, Mapping):
        layers = {layer.name: layer for layer in layers}
    schema = schema or {}
    resolved = resolve(layers, target)
    leaves = flatten(resolved.values)

    findings = _secret_findings(leaves, resolved.provenance)
    if any(name.lower() in PRODUCTION_ENVIRONMENTS for name in resolved.chain):
        findings.extend(_debug_findings(leaves, resolved.provenance))
    for violation in validate(resolved.values, schema):
        if violation.code == "missing":
            findings.append(LintFinding(violation.path, "missing-required", "error", None, violation.message))
        else:
            layer = resolved.provenance.get(violation.path)
            findings.append(LintFinding(violation.path, "schema-invalid", "error", layer, violation.message))
    findings.extend(_unused_override_findings(layers, resolved.chain, schema))
    return sorted(findings, key=LintFinding.sort_key)
