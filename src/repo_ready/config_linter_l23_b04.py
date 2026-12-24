"""Policy linter for configurations resolved by ``config_resolver_l23_b04``.

``lint_config(resolved, schema=None, production=False)`` reports:

- ``secret-plaintext`` (error): a secret-named key (``password``, ``api_key``,
  ``token``, ...) holding a literal string rather than a ``${VAR}`` reference,
  or any value shaped like a well-known credential (AWS access key id, private
  key block);
- ``production-debug`` (error): a debug flag switched on in a production
  configuration;
- ``missing-required`` (error): a schema key marked required that no layer set;
- ``unused-override`` (warning): a key set by the override (top) layer of the
  chain that no ancestor layer defines and the schema does not declare.

Secret checks inspect the raw, pre-interpolation values so values injected
from variables are never flagged. Findings carry the exact dotted key path, the
layer that set the value and a severity, and are sorted by path, rule and layer.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

from repo_ready.config_resolver_l23_b04 import FieldSpec, ResolvedConfig, flatten

__all__ = ["Finding", "lint_config"]

_SECRET_NAME_FRAGMENTS = ("accesskey", "apikey", "credential", "passwd", "password", "privatekey", "secret", "token")
_SECRET_SHAPES = (
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----"),
)
_SINGLE_REFERENCE = re.compile(r"^\$\{[A-Za-z_][A-Za-z0-9_]*\}$")
_TRUTHY_STRINGS = frozenset({"1", "on", "true", "yes"})


@dataclass(frozen=True)
class Finding:
    rule: str
    severity: str
    path: str
    layer: str | None
    message: str


def lint_config(
    resolved: ResolvedConfig, schema: Mapping[str, FieldSpec] | None = None, *, production: bool = False
) -> list[Finding]:
    """Apply every policy rule to ``resolved`` and return sorted findings."""
    schema = schema or {}
    findings = [
        *_secret_findings(resolved),
        *_missing_required_findings(resolved, schema),
        *_unused_override_findings(resolved, schema),
    ]
    if production:
        findings.extend(_production_debug_findings(resolved))
    return sorted(findings, key=lambda f: (f.path, f.rule, f.layer or ""))


def _compact(segment: str) -> str:
    return re.sub(r"[^a-z0-9]", "", segment.lower())


def _secret_findings(resolved: ResolvedConfig) -> list[Finding]:
    findings = []
    for path, value in flatten(resolved.raw).items():
        if not isinstance(value, str) or not value:
            continue
        layer = resolved.provenance.get(path)
        if any(shape.search(value) for shape in _SECRET_SHAPES):
            reason = "value looks like a plaintext credential"
        elif any(f in _compact(path.rsplit(".", 1)[-1]) for f in _SECRET_NAME_FRAGMENTS) and not _SINGLE_REFERENCE.match(value):
            reason = "secret-named key holds a plaintext value; use a ${VAR} reference"
        else:
            continue
        findings.append(Finding("secret-plaintext", "error", path, layer, reason))
    return findings


def _production_debug_findings(resolved: ResolvedConfig) -> list[Finding]:
    findings = []
    for path, value in flatten(resolved.values).items():
        if "debug" not in _compact(path.rsplit(".", 1)[-1]):
            continue
        if value is True or (isinstance(value, str) and value.strip().lower() in _TRUTHY_STRINGS):
            findings.append(
                Finding(
                    "production-debug",
                    "error",
                    path,
                    resolved.provenance.get(path),
                    "debug flag is enabled in a production configuration",
                )
            )
    return findings


def _missing_required_findings(resolved: ResolvedConfig, schema: Mapping[str, FieldSpec]) -> list[Finding]:
    leaves = flatten(resolved.values)
    return [
        Finding("missing-required", "error", path, None, "required key is not set by any layer")
        for path, spec in schema.items()
        if spec.required and path not in leaves
    ]


def _unused_override_findings(resolved: ResolvedConfig, schema: Mapping[str, FieldSpec]) -> list[Finding]:
    if len(resolved.chain) < 2:
        return []
    *ancestors, override = resolved.chain
    known: set[str] = set(schema)
    for layer in ancestors:
        known.update(flatten(layer.values))
    findings = []
    for path in flatten(override.values):
        if path in known or any(path.startswith(k + ".") or k.startswith(path + ".") for k in known):
            continue
        findings.append(
            Finding(
                "unused-override",
                "warning",
                path,
                override.name,
                "override key does not override any inherited or declared key",
            )
        )
    return findings
