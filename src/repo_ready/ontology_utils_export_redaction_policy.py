"""Redact internal operational fields from tenant-scoped ontology exports.

``redact_ontology_export(export, tenant_id)`` takes a JSON-like ontology export
(nested mappings, lists, strings, numbers, booleans and ``None``) belonging to
a single tenant and returns a redacted deep copy together with an audit trail:

- keys naming internal operational fields (trace ids, worker hosts, retry
  counters, ...) or carrying an internal prefix (``_``, ``internal_``, ``ops_``)
  are removed at every depth;
- nested objects stamped with a different ``tenant_id`` are dropped so one
  tenant's export never leaks another tenant's artifacts;
- everything else -- the customer artifacts -- is preserved unchanged.

Key matching is case-insensitive and treats ``-`` like ``_``. Removed locations
are reported as JSON Pointers (RFC 6901) into the original export, sorted for
deterministic output. Invalid input raises ``TypeError`` or ``ValueError``.
Only the Python standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "DEFAULT_POLICY",
    "TENANT_KEY",
    "RedactionPolicy",
    "RedactionResult",
    "redact_ontology_export",
]

TENANT_KEY = "tenant_id"

_DEFAULT_INTERNAL_FIELDS = (
    "audit_log",
    "debug",
    "ingest_host",
    "lease_token",
    "partition",
    "queue",
    "request_id",
    "retry_count",
    "shard",
    "trace_id",
    "worker_id",
)
_DEFAULT_INTERNAL_PREFIXES = ("_", "internal_", "ops_")


def _normalize_key(key: str) -> str:
    return key.strip().lower().replace("-", "_")


def _normalized_names(names: Iterable[str], what: str) -> frozenset[str]:
    if isinstance(names, str):
        raise TypeError(f"{what} must be an iterable of strings, not a single string")
    normalized = set()
    for name in names:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{what} entries must be non-empty strings, got {name!r}")
        normalized.add(_normalize_key(name))
    return frozenset(normalized)


@dataclass(frozen=True)
class RedactionPolicy:
    """Which keys count as internal operational fields.

    ``customer_fields`` always survive, even when they match an internal field
    or prefix, so a customer artifact attribute is never stripped by accident.
    The tenant key is always preserved.
    """

    internal_fields: frozenset[str] = field(default_factory=lambda: frozenset(_DEFAULT_INTERNAL_FIELDS))
    internal_prefixes: tuple[str, ...] = _DEFAULT_INTERNAL_PREFIXES
    customer_fields: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "internal_fields", _normalized_names(self.internal_fields, "internal_fields"))
        object.__setattr__(self, "customer_fields", _normalized_names(self.customer_fields, "customer_fields"))
        prefixes = _normalized_names(self.internal_prefixes, "internal_prefixes")
        object.__setattr__(self, "internal_prefixes", tuple(sorted(prefixes)))

    def is_internal(self, key: str) -> bool:
        """Return whether ``key`` names an internal operational field."""
        normalized = _normalize_key(key)
        if normalized == TENANT_KEY or normalized in self.customer_fields:
            return False
        return normalized in self.internal_fields or normalized.startswith(self.internal_prefixes)


DEFAULT_POLICY = RedactionPolicy()


@dataclass(frozen=True)
class RedactionResult:
    """A redacted export plus sorted JSON Pointers of what was removed."""

    export: dict[str, Any]
    removed_fields: tuple[str, ...]
    dropped_foreign: tuple[str, ...]

    @property
    def changed(self) -> bool:
        return bool(self.removed_fields or self.dropped_foreign)


def _pointer(parts: tuple[str, ...]) -> str:
    return "".join("/" + part.replace("~", "~0").replace("/", "~1") for part in parts)


class _Redactor:
    def __init__(self, tenant_id: str, policy: RedactionPolicy) -> None:
        self.tenant_id = tenant_id
        self.policy = policy
        self.removed: list[str] = []
        self.foreign: list[str] = []
        self._active: set[int] = set()

    def value(self, value: Any, path: tuple[str, ...]) -> Any:
        if value is None or isinstance(value, (str, bool, int)):
            return value
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError(f"non-finite number at {_pointer(path) or '/'}")
            return value
        if isinstance(value, Mapping):
            return self._guarded(value, path, self.mapping)
        if isinstance(value, (list, tuple)):
            return self._guarded(value, path, self.sequence)
        raise TypeError(f"unsupported value of type {type(value).__name__} at {_pointer(path) or '/'}")

    def _guarded(self, value: Any, path: tuple[str, ...], handler: Callable[[Any, tuple[str, ...]], Any]) -> Any:
        marker = id(value)
        if marker in self._active:
            raise ValueError(f"circular reference at {_pointer(path)}")
        self._active.add(marker)
        try:
            return handler(value, path)
        finally:
            self._active.discard(marker)

    def mapping(self, value: Mapping[Any, Any], path: tuple[str, ...]) -> dict[str, Any]:
        redacted: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"non-string key {key!r} at {_pointer(path) or '/'}")
            child = path + (key,)
            if self.policy.is_internal(key):
                self.removed.append(_pointer(child))
                continue
            if isinstance(item, Mapping) and self._is_foreign(item, child):
                self.foreign.append(_pointer(child))
                continue
            redacted[key] = self.value(item, child)
        return redacted

    def sequence(self, value: list[Any] | tuple[Any, ...], path: tuple[str, ...]) -> list[Any]:
        kept: list[Any] = []
        for index, item in enumerate(value):
            child = path + (str(index),)
            if isinstance(item, Mapping) and self._is_foreign(item, child):
                self.foreign.append(_pointer(child))
                continue
            kept.append(self.value(item, child))
        return kept

    def _is_foreign(self, item: Mapping[Any, Any], path: tuple[str, ...]) -> bool:
        if TENANT_KEY not in item:
            return False
        owner = item[TENANT_KEY]
        if not isinstance(owner, str) or not owner:
            raise ValueError(f"{TENANT_KEY} at {_pointer(path)} must be a non-empty string")
        return owner != self.tenant_id


def redact_ontology_export(
    export: Mapping[str, Any],
    tenant_id: str,
    policy: RedactionPolicy = DEFAULT_POLICY,
) -> RedactionResult:
    """Strip internal operational fields and foreign-tenant objects from ``export``.

    The top-level export must be a mapping whose ``tenant_id`` equals
    ``tenant_id``. The input is never mutated.
    """
    if not isinstance(tenant_id, str) or not tenant_id.strip():
        raise ValueError("tenant_id must be a non-empty string")
    if not isinstance(policy, RedactionPolicy):
        raise TypeError("policy must be a RedactionPolicy")
    if not isinstance(export, Mapping):
        raise TypeError(f"export must be a mapping, not {type(export).__name__}")
    if export.get(TENANT_KEY) != tenant_id:
        raise ValueError(f"export {TENANT_KEY} {export.get(TENANT_KEY)!r} does not match {tenant_id!r}")

    redactor = _Redactor(tenant_id, policy)
    redacted = redactor.value(export, ())
    return RedactionResult(
        export=redacted,
        removed_fields=tuple(sorted(redactor.removed)),
        dropped_foreign=tuple(sorted(redactor.foreign)),
    )
