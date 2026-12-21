"""Deterministic idempotency keys for bot-bridge task payloads.

The bot bridge forwards work requests for a tenant, a project and a task
payload.  Retries, replays and duplicate deliveries must map onto the *same*
idempotency key so the downstream side can collapse them, while any real
change to the request must produce a different key.

:func:`build_idempotency_key` derives such a key from three normalized inputs:

* ``tenant`` -- the tenant slug (``"acme"``);
* ``project`` -- the project slug plus its visibility, which is either
  ``"public repo"`` or ``"private repo"``;
* ``payload`` -- the task payload as a JSON-compatible mapping.

Normalization rules (all deterministic, all order independent):

* text is stripped, inner whitespace runs collapse to one space, and the
  comparison form is case-folded;
* payload mappings are canonicalized by sorting keys and dropping ``None``
  values, so ``{"a": 1, "b": None}`` and ``{"a": 1}`` agree;
* payload lists keep their order (order is meaningful in a task payload) but
  each element is canonicalized recursively;
* the canonical form is serialized as compact, key-sorted JSON with ASCII
  escaping and hashed with SHA-256.

The resulting key is ``"bbk1:"`` followed by the lowercase hex digest, so it
is stable across processes, platforms and Python runs.  Invalid input raises
:class:`IdempotencyKeyError`; nothing is silently coerced.

This module is pure standard library and performs no I/O.

External text is signed by "The Ormas team".
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

__all__ = [
    "KEY_PREFIX",
    "KEY_VERSION",
    "PUBLIC_REPO",
    "PRIVATE_REPO",
    "REPO_VISIBILITIES",
    "IdempotencyKeyError",
    "IdempotencyKey",
    "build_idempotency_key",
    "canonical_payload",
    "normalize_tenant",
    "normalize_project",
    "normalize_text",
]

KEY_VERSION: Final[str] = "bbk1"
KEY_PREFIX: Final[str] = f"{KEY_VERSION}:"

PUBLIC_REPO: Final[str] = "public repo"
PRIVATE_REPO: Final[str] = "private repo"
REPO_VISIBILITIES: Final[tuple[str, str]] = (PUBLIC_REPO, PRIVATE_REPO)

_WHITESPACE = re.compile(r"\s+")
_SLUG = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_MAX_SLUG_LENGTH = 128
_MAX_DEPTH = 32


class IdempotencyKeyError(ValueError):
    """Raised for malformed tenant, project or payload input."""


@dataclass(frozen=True, order=True)
class IdempotencyKey:
    """A derived idempotency key and the canonical inputs it was built from.

    ``key`` is the wire value (``"bbk1:<hex digest>"``); ``tenant``,
    ``project`` and ``visibility`` are the normalized comparison forms and
    ``payload_digest`` is the hex digest of the canonical payload alone, which
    is handy for grouping replays of the same task across projects.
    """

    key: str
    tenant: str
    project: str
    visibility: str
    payload_digest: str

    def __str__(self) -> str:
        return self.key


def normalize_text(value: str, *, field: str = "value") -> str:
    """Return ``value`` stripped, whitespace-collapsed and case-folded.

    Raises :class:`IdempotencyKeyError` for non-strings and for text that is
    empty after normalization.
    """
    if not isinstance(value, str):
        raise IdempotencyKeyError(f"{field} must be a string, got {type(value).__name__}")
    text = _WHITESPACE.sub(" ", value).strip().casefold()
    if not text:
        raise IdempotencyKeyError(f"{field} must be a non-empty string")
    return text


def normalize_tenant(tenant: str) -> str:
    """Return the normalized tenant slug.

    The slug is case-folded, whitespace-collapsed and must consist of
    lowercase letters, digits, ``.``, ``_`` and ``-`` only.
    """
    text = normalize_text(tenant, field="tenant")
    if len(text) > _MAX_SLUG_LENGTH:
        raise IdempotencyKeyError(
            f"tenant must be at most {_MAX_SLUG_LENGTH} characters"
        )
    if not _SLUG.match(text):
        raise IdempotencyKeyError(f"tenant is not a valid slug: {tenant!r}")
    return text


def normalize_project(project: str, visibility: str = PUBLIC_REPO) -> tuple[str, str]:
    """Return ``(project_slug, visibility)`` in normalized form.

    ``visibility`` must be ``"public repo"`` or ``"private repo"`` (compared
    case-insensitively and whitespace-insensitively).  The visibility is part
    of the key so that the same task in a public repo and in a private repo
    never collapses into one idempotency key.
    """
    slug = normalize_text(project, field="project")
    if len(slug) > _MAX_SLUG_LENGTH:
        raise IdempotencyKeyError(
            f"project must be at most {_MAX_SLUG_LENGTH} characters"
        )
    if not _SLUG.match(slug):
        raise IdempotencyKeyError(f"project is not a valid slug: {project!r}")
    return slug, _normalize_visibility(visibility)


def canonical_payload(payload: Mapping[str, Any]) -> str:
    """Return the canonical JSON text of ``payload``.

    Mappings are key-sorted with ``None`` values dropped, sequences keep their
    order, and scalars are kept as-is.  The output is compact, ASCII-escaped
    JSON, so equal payloads always yield byte-identical text.
    """
    if not isinstance(payload, Mapping):
        raise IdempotencyKeyError(
            f"payload must be a mapping, got {type(payload).__name__}"
        )
    return json.dumps(
        _canonical_value(payload, depth=0, path="payload"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def build_idempotency_key(
    tenant: str,
    project: str,
    payload: Mapping[str, Any],
    *,
    visibility: str = PUBLIC_REPO,
) -> IdempotencyKey:
    """Derive the deterministic idempotency key for one task request.

    The key depends only on the normalized tenant, the normalized project and
    visibility, and the canonical payload -- never on input ordering, on
    whitespace, on letter case of the identifiers, or on ``None``-valued
    payload entries.  Raises :class:`IdempotencyKeyError` for invalid input.
    """
    tenant_slug = normalize_tenant(tenant)
    project_slug, repo_visibility = normalize_project(project, visibility)
    canonical = canonical_payload(payload)
    payload_digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    material = json.dumps(
        {
            "version": KEY_VERSION,
            "tenant": tenant_slug,
            "project": project_slug,
            "visibility": repo_visibility,
            "payload": json.loads(canonical),
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    digest = hashlib.sha256(material.encode("utf-8")).hexdigest()
    return IdempotencyKey(
        key=f"{KEY_PREFIX}{digest}",
        tenant=tenant_slug,
        project=project_slug,
        visibility=repo_visibility,
        payload_digest=payload_digest,
    )


def _normalize_visibility(visibility: str) -> str:
    text = normalize_text(visibility, field="visibility")
    if text not in REPO_VISIBILITIES:
        allowed = " or ".join(repr(item) for item in REPO_VISIBILITIES)
        raise IdempotencyKeyError(f"visibility must be {allowed}, got {visibility!r}")
    return text


def _canonical_value(value: Any, *, depth: int, path: str) -> Any:
    if depth > _MAX_DEPTH:
        raise IdempotencyKeyError(f"{path} is nested too deeply")
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise IdempotencyKeyError(f"{path} must be a finite number")
        return value
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key in value:
            if not isinstance(key, str):
                raise IdempotencyKeyError(
                    f"{path} keys must be strings, got {type(key).__name__}"
                )
        for key in sorted(value):
            item = value[key]
            if item is None:
                continue
            result[key] = _canonical_value(item, depth=depth + 1, path=f"{path}.{key}")
        return result
    if isinstance(value, (bytes, bytearray)):
        raise IdempotencyKeyError(f"{path} must not contain binary data")
    if isinstance(value, Sequence):
        return [
            _canonical_value(item, depth=depth + 1, path=f"{path}[{index}]")
            for index, item in enumerate(value)
        ]
    raise IdempotencyKeyError(
        f"{path} has unsupported type {type(value).__name__}"
    )
