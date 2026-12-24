"""Policy linter for resolved multi-environment configuration.

Input is a resolved configuration (``ResolvedConfig`` from
``config_resolver_l23_b04``) plus the schema used to validate it. Rules:

- ``secret.plaintext``: a key whose name looks secret-like (password, secret,
  token, api_key, private_key) holds a non-empty literal string instead of an
  interpolated ``${VAR}`` reference. Severity ERROR.
- ``env.debug_enabled``: the ``env`` value is ``production`` or ``prod`` and a
  key named ``debug`` (or ending in ``.debug``) is truthy. Severity ERROR.
- ``schema.missing_required``: a schema rule marked ``required`` has no value.
  Severity ERROR.
- ``override.unused``: a leaf key whose provenance is the override layer is
  not declared in the schema. Severity WARNING.

Findings are sorted by (key, rule, message) so output is deterministic. Each
finding carries the exact dotted key path, the layer that set the value, and
its severity.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .config_resolver_l23_b04 import ResolvedConfig

ERROR = "error"
WARNING = "warning"
SECRET_RULE = "secret.plaintext"
DEBUG_RULE = "env.debug_enabled"
REQUIRED_RULE = "schema.missing_required"
UNUSED_RULE = "override.unused"
_SECRET_MARKERS = ("password", "secret", "token", "api_key", "private_key")
_PRODUCTION_NAMES = ("production", "prod")
_SEVERITIES = (ERROR, WARNING)


@dataclass(frozen=True)
class LintFinding:
    rule: str
    severity: str
    key: str
    layer: str
    message: str

    def sort_key(self) -> tuple[str, str, str]:
        return (self.key, self.rule, self.message)


def _leaves(data: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in data.items():
        dotted = f"{prefix}{key}"
        if isinstance(value, Mapping) and value:
            out.update(_leaves(value, dotted + "."))
        else:
            out[dotted] = value
    return out


def _is_secret_key(key: str) -> bool:
    last = key.rsplit(".", 1)[-1].lower()
    return any(marker in last for marker in _SECRET_MARKERS)


def _is_truthy_debug(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return isinstance(value, int) and value != 0


def lint_config(
    resolved: ResolvedConfig,
    *,
    schema: Mapping[str, Mapping[str, Any]] | None = None,
    override_layer: str | None = None,
) -> tuple[LintFinding, ...]:
    """Lint ``resolved`` and return deterministic, sorted findings.

    ``schema`` maps dotted key paths to rules (``required`` is honoured).
    ``override_layer`` names the layer whose leaf keys must be declared in
    the schema. Raises ``TypeError`` for a non-``ResolvedConfig`` input.
    """
    if not isinstance(resolved, ResolvedConfig):
        raise TypeError("resolved must be a ResolvedConfig")
    schema = dict(schema or {})
    for path, rule in schema.items():
        if not isinstance(rule, Mapping):
            raise ValueError(f"schema rule for {path!r} must be a mapping")
    leaves = _leaves(resolved.values)
    provenance = resolved.provenance
    findings: list[LintFinding] = []

    for key, value in sorted(leaves.items()):
        layer = provenance.get(key, "")
        if _is_secret_key(key) and isinstance(value, str) and value and not _is_reference(value):
            findings.append(
                LintFinding(
                    SECRET_RULE,
                    ERROR,
                    key,
                    layer,
                    f"{key} looks secret but holds a plaintext value; use ${{VAR}}",
                )
            )
        is_debug = key == "debug" or key.endswith(".debug")
        if is_debug and _is_truthy_debug(value) and _environment_is_production(leaves):
            findings.append(
                LintFinding(
                    DEBUG_RULE,
                    ERROR,
                    key,
                    layer,
                    f"{key} is enabled in a production environment",
                )
            )

    for path, rule in sorted(schema.items()):
        if rule.get("required", False) and path not in leaves:
            findings.append(
                LintFinding(
                    REQUIRED_RULE,
                    ERROR,
                    path,
                    "",
                    f"{path} is required but missing",
                )
            )

    if override_layer is not None:
        for key in sorted(leaves):
            if provenance.get(key) == override_layer and key not in schema:
                findings.append(
                    LintFinding(
                        UNUSED_RULE,
                        WARNING,
                        key,
                        override_layer,
                        f"{key} is set by override layer {override_layer!r} but not declared",
                    )
                )

    return tuple(sorted(findings, key=LintFinding.sort_key))


def _is_reference(value: str) -> bool:
    return value.startswith("${") and value.endswith("}")


def _environment_is_production(leaves: Mapping[str, Any]) -> bool:
    env = leaves.get("env")
    return isinstance(env, str) and env.strip().lower() in _PRODUCTION_NAMES
