"""Policy linter for resolved multi-environment configuration.

``lint(resolved, *, required=(), override_keys=(), production_environments=...)``
checks a :class:`~repo_ready.config_resolver_l23_d04.ResolvedConfig` and returns
a sorted tuple of :class:`Finding` objects. Rules:

- ``secret-plaintext`` (high): a key whose name looks secret (password, secret,
  token, api key, private key) holds a non-empty plaintext string that is not a
  ``${VAR}`` reference and not an obvious placeholder;
- ``production-debug`` (high): a ``debug`` flag is ``True`` in a production
  environment;
- ``missing-required`` (high): a required dotted key path is absent from the
  resolved values;
- ``unused-override`` (low): a key listed in ``override_keys`` is not present in
  the resolved values, so the override has no effect.

Each finding carries the exact dotted key path, the layer that last set the
key (``provenance``; ``None`` when the key is absent) and a severity. Findings
are sorted by ``(path, rule)``. Only the standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from .config_resolver_l23_d04 import ResolvedConfig, _lookup

__all__ = ["DEFAULT_PRODUCTION_ENVIRONMENTS", "Finding", "SEVERITIES", "lint"]

SEVERITIES = ("high", "medium", "low")
DEFAULT_PRODUCTION_ENVIRONMENTS = frozenset({"prod", "production"})

_SECRET_FRAGMENTS = ("accesskey", "apikey", "passwd", "password", "privatekey", "secret", "token")
_PLACEHOLDER_MARKERS = ("change_me", "change-me", "changeme", "dummy", "example", "placeholder", "redacted", "replace", "your")
_PLACEHOLDER_SHAPE = re.compile(r"^(.)\1*$")


@dataclass(frozen=True)
class Finding:
    """One lint result. ``provenance`` is the layer that set ``path``, or ``None``."""

    path: str
    rule: str
    severity: str
    message: str
    provenance: str | None


def _is_secret_key(path: str) -> bool:
    leaf = path.rsplit(".", 1)[-1]
    compact = re.sub(r"[^a-z0-9]", "", leaf.lower())
    return any(fragment in compact for fragment in _SECRET_FRAGMENTS)


def _is_placeholder(value: str) -> bool:
    lowered = value.strip().lower()
    if not lowered:
        return True
    if any(marker in lowered for marker in _PLACEHOLDER_MARKERS):
        return True
    return bool(_PLACEHOLDER_SHAPE.match(lowered)) or lowered in ("true", "false", "null", "none")


def _walk_leaves(node: Any, prefix: str = "") -> list[tuple[str, Any]]:
    leaves: list[tuple[str, Any]] = []
    if isinstance(node, dict):
        for key in sorted(node):
            path = f"{prefix}.{key}" if prefix else key
            leaves.extend(_walk_leaves(node[key], path))
    else:
        leaves.append((prefix, node))
    return leaves


def lint(
    resolved: ResolvedConfig,
    *,
    required: Iterable[str] = (),
    override_keys: Iterable[str] = (),
    production_environments: Iterable[str] = DEFAULT_PRODUCTION_ENVIRONMENTS,
) -> tuple[Finding, ...]:
    """Lint ``resolved`` and return findings sorted by ``(path, rule)``.

    ``required`` lists dotted paths that must exist; ``override_keys`` lists
    dotted paths that some layer is expected to override; ``production_environments``
    names the environments in which debug flags are forbidden.
    Raises :class:`TypeError` for a wrong ``resolved`` type and
    :class:`ValueError` for empty or malformed path entries.
    """
    if not isinstance(resolved, ResolvedConfig):
        raise TypeError("lint() expects a ResolvedConfig")
    required_paths = _paths(required, "required")
    override_paths = _paths(override_keys, "override_keys")
    production = {str(name) for name in production_environments}
    is_production = resolved.environment in production
    provenance = resolved.provenance

    findings: list[Finding] = []
    for path, value in _walk_leaves(resolved.values):
        origin = provenance.get(path)
        from_variable = path in resolved.references
        if (
            _is_secret_key(path)
            and not from_variable
            and isinstance(value, str)
            and value
            and not _is_placeholder(value)
        ):
            findings.append(Finding(path, "secret-plaintext", "high", "secret-like key holds a plaintext value", origin))
        if is_production and path.rsplit(".", 1)[-1].lower() == "debug" and value is True:
            findings.append(Finding(path, "production-debug", "high", "debug enabled in a production environment", origin))

    for path in sorted(required_paths):
        found, _ = _lookup(resolved.values, path)
        if not found:
            findings.append(Finding(path, "missing-required", "high", "required key is missing", None))

    for path in sorted(override_paths):
        found, _ = _lookup(resolved.values, path)
        if not found:
            findings.append(Finding(path, "unused-override", "low", "override key is not present in the resolved configuration", None))

    return tuple(sorted(findings, key=lambda f: (f.path, f.rule)))


def _paths(items: Iterable[str], label: str) -> set[str]:
    result: set[str] = set()
    for item in items:
        if not isinstance(item, str) or not item or any(not part for part in item.split(".")):
            raise ValueError(f"{label} entries must be non-empty dotted paths, got {item!r}")
        result.add(item)
    return result
