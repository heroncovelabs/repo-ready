"""Policy linter for resolved multi-environment configurations.

:func:`lint_config` inspects a :class:`~repo_ready.config_resolver_l23_b04.ResolvedConfig`
and returns a deterministic, sorted tuple of :class:`Finding` objects.  Rules:

- ``secret-plaintext`` (error): a leaf whose final key segment looks like a
  credential (password, secret, token, api key, private key) holds a non-empty
  literal value.  Values written as a full ``${NAME}`` reference are accepted.
- ``production-debug`` (error): the environment is production and a debug flag
  (leaf named ``debug``) is truthy.
- ``missing-required`` (error): a key listed in ``required_keys`` is absent.
- ``unused-override`` (warning): an override key does not replace any key that
  the inherited layers defined, so it is probably a typo or dead setting.

Each finding carries the exact dotted key path, the layer that set the value
(``None`` when the key is missing), its severity and a message.  Findings are
sorted by ``(path, rule, layer, message)``.  Malformed inputs raise
:class:`LintInputError`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from repo_ready.config_resolver_l23_b04 import ResolvedConfig, flatten_paths

RULE_SECRET = "secret-plaintext"
RULE_PRODUCTION_DEBUG = "production-debug"
RULE_MISSING_REQUIRED = "missing-required"
RULE_UNUSED_OVERRIDE = "unused-override"
RULES = (RULE_SECRET, RULE_PRODUCTION_DEBUG, RULE_MISSING_REQUIRED, RULE_UNUSED_OVERRIDE)

SEVERITY_ERROR = "error"
SEVERITY_WARNING = "warning"
SEVERITY_INFO = "info"
SEVERITIES = (SEVERITY_ERROR, SEVERITY_WARNING, SEVERITY_INFO)

PRODUCTION_ENVIRONMENTS = frozenset({"prod", "production"})

_SECRET_KEY_RE = re.compile(
    r"(password|passwd|secret|token|api[_-]?key|private[_-]?key)", re.IGNORECASE
)
_REFERENCE_RE = re.compile(r"^\$\{[A-Za-z_][A-Za-z0-9_]*\}$")


class LintInputError(ValueError):
    """Raised when the linter receives malformed arguments."""


@dataclass(frozen=True)
class Finding:
    """One lint result for the dotted key ``path``."""

    rule: str
    severity: str
    path: str
    layer: str | None
    message: str


def lint_config(
    resolved: ResolvedConfig,
    *,
    environment: str,
    required_keys: Iterable[str] = (),
) -> tuple[Finding, ...]:
    """Lint ``resolved`` for ``environment`` and return sorted findings."""
    if not isinstance(resolved, ResolvedConfig):
        raise LintInputError("resolved must be a ResolvedConfig")
    if not isinstance(environment, str) or not environment.strip():
        raise LintInputError("environment must be a non-empty string")
    required = list(required_keys)
    for key in required:
        if not isinstance(key, str) or not key or any(not seg for seg in key.split(".")):
            raise LintInputError(f"invalid required key {key!r}")

    env = environment.strip().lower()
    leaves = flatten_paths(resolved.values)
    raw_leaves = flatten_paths(resolved.raw_values)
    findings: list[Finding] = []

    for path in sorted(leaves):
        value = leaves[path]
        layer = resolved.layer_of(path)
        leaf = path.rsplit(".", 1)[-1]
        raw = raw_leaves.get(path, value)
        if _SECRET_KEY_RE.search(leaf) and _is_plaintext_secret(raw):
            findings.append(
                Finding(
                    RULE_SECRET,
                    SEVERITY_ERROR,
                    path,
                    layer,
                    "secret-like key holds a plaintext value; use a ${NAME} reference",
                )
            )
        if env in PRODUCTION_ENVIRONMENTS and leaf.lower() == "debug" and value is True:
            findings.append(
                Finding(
                    RULE_PRODUCTION_DEBUG,
                    SEVERITY_ERROR,
                    path,
                    layer,
                    f"debug flag is enabled in production ({env})",
                )
            )

    for key in sorted(set(required)):
        if key not in leaves and not _has_mapping(resolved.values, key):
            findings.append(
                Finding(
                    RULE_MISSING_REQUIRED,
                    SEVERITY_ERROR,
                    key,
                    None,
                    "required key is missing",
                )
            )

    for path in resolved.override_paths:
        if path not in resolved.inherited_paths:
            findings.append(
                Finding(
                    RULE_UNUSED_OVERRIDE,
                    SEVERITY_WARNING,
                    path,
                    resolved.layer_of(path),
                    "override key does not replace any inherited key",
                )
            )

    return tuple(sorted(findings, key=lambda f: (f.path, f.rule, f.layer or "", f.message)))


def _is_plaintext_secret(value: object) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    return _REFERENCE_RE.match(value.strip()) is None


def _has_mapping(values: object, key: str) -> bool:
    node: object = values
    for segment in key.split("."):
        if not isinstance(node, dict) or segment not in node:
            return False
        node = node[segment]
    return True
