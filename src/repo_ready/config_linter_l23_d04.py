"""Policy linter for resolved multi-environment configuration.

:func:`lint_config` inspects a :class:`~repo_ready.config_resolver_l23_d04.ResolvedConfig`
and returns deterministic, sorted :class:`LintFinding` objects.  Rules:

- ``secret-plaintext`` (error): a key whose name looks secret-like (``password``,
  ``secret``, ``token``, ``api_key``, ``private_key``) holds a non-empty plaintext
  string.  Values that are still ``${VAR}`` references are not flagged.  The
  finding never echoes the value.
- ``production-debug`` (error): the target environment is production and a
  ``debug`` leaf is enabled (``True``).
- ``missing-required`` (error): a schema field marked ``required`` is absent from
  the resolved values.
- ``unused-override`` (warning): an override key overlaps no value from a lower
  layer, so it changes nothing.

Each finding carries the exact dotted key path and the layer that set the value
(``None`` when no layer provides it, e.g. a missing key).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from repo_ready.config_resolver_l23_d04 import (
    FieldSpec,
    ResolvedConfig,
    flatten_leaves,
)

SEVERITY_ERROR = "error"
SEVERITY_WARNING = "warning"
SEVERITIES = (SEVERITY_ERROR, SEVERITY_WARNING)
PRODUCTION_ENVIRONMENTS = frozenset({"production", "prod"})

RULE_SECRET = "secret-plaintext"
RULE_PROD_DEBUG = "production-debug"
RULE_MISSING = "missing-required"
RULE_UNUSED_OVERRIDE = "unused-override"

_SECRET_KEY_RE = re.compile(r"(password|passwd|secret|token|api[_-]?key|private[_-]?key)", re.I)
_REFERENCE_RE = re.compile(r"^\$\{[A-Za-z_][A-Za-z0-9_]*\}$")
_SEVERITY_ORDER = {SEVERITY_ERROR: 0, SEVERITY_WARNING: 1}


@dataclass(frozen=True)
class LintFinding:
    """One policy violation.

    ``path`` is the exact dotted key path, ``layer`` the layer that set the value
    (``None`` if no layer did), ``severity`` is ``"error"`` or ``"warning"``.
    """

    rule: str
    severity: str
    path: str
    layer: str | None
    message: str


def lint_config(
    resolved: ResolvedConfig,
    *,
    environment: str,
    schema: Mapping[str, FieldSpec] | None = None,
) -> tuple[LintFinding, ...]:
    """Lint ``resolved`` for the deployment ``environment``.

    Raises :class:`ValueError` for an empty ``environment`` or a non-mapping
    schema entry.  Returns findings sorted by (severity, path, rule, layer).
    """
    if not isinstance(environment, str) or not environment.strip():
        raise ValueError("environment must be a non-empty string")
    if not isinstance(resolved, ResolvedConfig):
        raise TypeError("resolved must be a ResolvedConfig")

    is_production = environment.strip().lower() in PRODUCTION_ENVIRONMENTS
    findings: list[LintFinding] = []

    for path, value in flatten_leaves(resolved.values):
        layer = resolved.provenance.get(path)
        leaf = path.rsplit(".", 1)[-1]
        if (
            _SECRET_KEY_RE.search(leaf)
            and isinstance(value, str)
            and value.strip()
            and not _REFERENCE_RE.match(value.strip())
        ):
            findings.append(
                LintFinding(
                    RULE_SECRET,
                    SEVERITY_ERROR,
                    path,
                    layer,
                    "secret-like key holds a plaintext value; use a ${VAR} reference",
                )
            )
        if is_production and leaf.lower() == "debug" and value is True:
            findings.append(
                LintFinding(
                    RULE_PROD_DEBUG,
                    SEVERITY_ERROR,
                    path,
                    layer,
                    f"debug is enabled in production environment {environment!r}",
                )
            )

    if schema:
        for path in sorted(schema):
            spec = schema[path]
            if not isinstance(spec, FieldSpec):
                raise ValueError(f"schema entry {path!r} must be a FieldSpec")
            if spec.required and not _has_path(resolved.values, path):
                findings.append(
                    LintFinding(
                        RULE_MISSING,
                        SEVERITY_ERROR,
                        path,
                        None,
                        "required key is missing from all layers",
                    )
                )

    for path in resolved.unused_override_keys:
        findings.append(
            LintFinding(
                RULE_UNUSED_OVERRIDE,
                SEVERITY_WARNING,
                path,
                "override",
                "override key does not override any value from a lower layer",
            )
        )

    findings.sort(
        key=lambda f: (_SEVERITY_ORDER[f.severity], f.path, f.rule, f.layer or "")
    )
    return tuple(findings)


def _has_path(values: Mapping[str, Any], path: str) -> bool:
    node: Any = values
    for part in path.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return False
        node = node[part]
    return True
