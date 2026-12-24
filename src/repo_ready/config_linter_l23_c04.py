"""Policy lint for configurations resolved by :mod:`config_resolver_l23_c04`.

Pure standard library.  :func:`lint_config` inspects a
:class:`~repo_ready.config_resolver_l23_c04.ResolvedConfig` and reports a
:class:`LintFinding` per policy breach:

- ``secret_plaintext`` (error): a secret-named key (``password``, ``token``,
  ``api_key`` ...) holding a literal string, or any value shaped like a known
  credential (AWS access key, private key block, GitHub token).  Values that
  are a single ``${VAR}`` reference are accepted, so the check reads the
  configuration before interpolation;
- ``production_debug`` (error): a debug flag (``debug``, ``debug_mode``,
  ``sql_debug`` ...) that is enabled when the chain contains a production
  environment layer;
- ``missing_required`` (error): a schema key marked ``required`` that no layer
  sets;
- ``unused_override`` (warning): a key set by an override layer that no
  earlier layer defines and the schema does not declare, which usually means a
  typo or a stale override.

Findings carry the exact dotted path, the layer that set the value (``None``
for missing keys) and are sorted by path, rule and layer.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from repo_ready.config_resolver_l23_c04 import FieldSpec, ResolvedConfig, flatten

__all__ = [
    "PRODUCTION_ENVIRONMENTS",
    "LintFinding",
    "lint_config",
]

#: Environment layer names treated as production.
PRODUCTION_ENVIRONMENTS: tuple[str, ...] = ("prod", "production")

_SECRET_KEY = re.compile(
    r"(^|_)(password|passwd|pwd|secret|token|api_?key|access_?key|private_?key|credentials?)($|_)"
)
_SECRET_VALUE = re.compile(
    r"AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{36}"
)
_REFERENCE_ONLY = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}")
_DEBUG_KEY = re.compile(r"(^|_)debug($|_)")
_TRUTHY = {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class LintFinding:
    """One policy breach at a dotted configuration path."""

    rule: str
    severity: str
    path: str
    layer: str | None
    message: str


def _leaf_name(path: str) -> str:
    return path.rsplit(".", 1)[-1].lower().replace("-", "_")


def _is_enabled(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value != 0
    return isinstance(value, str) and value.strip().lower() in _TRUTHY


def _secret_findings(resolved: ResolvedConfig) -> Iterable[LintFinding]:
    for path, value in flatten(resolved.raw_values).items():
        if not isinstance(value, str) or not value or _REFERENCE_ONLY.fullmatch(value):
            continue
        if _SECRET_KEY.search(_leaf_name(path)):
            reason = "secret-named key holds a plaintext value"
        elif _SECRET_VALUE.search(value):
            reason = "value looks like a plaintext credential"
        else:
            continue
        yield LintFinding("secret_plaintext", "error", path, resolved.provenance[path], reason)


def _debug_findings(resolved: ResolvedConfig, production: tuple[str, ...]) -> Iterable[LintFinding]:
    environments = [layer.name for layer in resolved.chain if layer.role == "environment"]
    if not any(name.lower() in production for name in environments):
        return
    for path, value in flatten(resolved.values).items():
        if _DEBUG_KEY.search(_leaf_name(path)) and _is_enabled(value):
            yield LintFinding(
                "production_debug", "error", path, resolved.provenance[path], "debug flag enabled in production"
            )


def _missing_findings(resolved: ResolvedConfig, schema: Mapping[str, FieldSpec]) -> Iterable[LintFinding]:
    leaves = flatten(resolved.values)
    for path, spec in schema.items():
        if spec.required and path not in leaves:
            yield LintFinding("missing_required", "error", path, None, "required key is not set by any layer")


def _unused_findings(resolved: ResolvedConfig, schema: Mapping[str, FieldSpec]) -> Iterable[LintFinding]:
    known = set(schema)
    for layer in resolved.chain:
        own = flatten(layer.values)
        if layer.role == "override":
            for path in own:
                if path not in known:
                    yield LintFinding(
                        "unused_override", "warning", path, layer.name, "override key matches no inherited or schema key"
                    )
        known.update(own)


def lint_config(
    resolved: ResolvedConfig,
    schema: Mapping[str, FieldSpec] | None = None,
    *,
    production_environments: Iterable[str] = PRODUCTION_ENVIRONMENTS,
) -> list[LintFinding]:
    """Return policy findings for ``resolved``, sorted by path, rule and layer."""
    schema = schema or {}
    production = tuple(name.lower() for name in production_environments)
    findings = [
        *_secret_findings(resolved),
        *_debug_findings(resolved, production),
        *_missing_findings(resolved, schema),
        *_unused_findings(resolved, schema),
    ]
    return sorted(findings, key=lambda f: (f.path, f.rule, f.layer or ""))
