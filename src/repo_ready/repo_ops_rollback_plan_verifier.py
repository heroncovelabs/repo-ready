"""Deterministic verifier for deployment release manifest rollback plans.

``verify_rollback_plan`` checks that a release manifest (a mapping, e.g. parsed
from JSON) for a public repo or private repo carries everything needed to roll
back safely:

- ``rollback_tag``: an immutable tag, i.e. a semantic version (optionally
  prefixed with ``v``), a 7-64 character hex commit id, or a ``sha256:``
  digest.  Floating names such as ``latest`` or ``main`` are rejected.
- ``health_probe_url``: an absolute ``http``/``https`` URL with a host and no
  embedded credentials or whitespace.
- ``owner_gate``: a mapping with a non-empty ``owner`` and ``required`` set to
  ``True``.

The result is a plain :class:`dict` (``ok``, ``errors``) so it can be
serialized directly to JSON.  Errors are sorted for deterministic output.
``verify_release_manifests`` applies the check to many manifests and reports a
Graded pass/fail summary.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import urlsplit

__all__ = ["verify_rollback_plan", "verify_release_manifests"]

_MUTABLE_TAGS = frozenset(
    {
        "latest",
        "head",
        "main",
        "master",
        "stable",
        "dev",
        "develop",
        "edge",
        "nightly",
        "current",
        "prod",
        "production",
        "staging",
        "release",
    }
)
_SEMVER_RE = re.compile(
    r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?$"
)
_COMMIT_RE = re.compile(r"^[0-9a-f]{7,64}$")
_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")


def _check_tag(value: Any) -> str | None:
    if value is None:
        return "rollback_tag is missing"
    if not isinstance(value, str):
        return "rollback_tag must be a string"
    tag = value.strip()
    if not tag:
        return "rollback_tag is empty"
    if tag != value:
        return "rollback_tag has surrounding whitespace"
    if tag.lower() in _MUTABLE_TAGS:
        return f"rollback_tag {tag!r} is mutable"
    if _SEMVER_RE.match(tag) or _COMMIT_RE.match(tag) or _DIGEST_RE.match(tag):
        return None
    return f"rollback_tag {tag!r} is not an immutable version, commit or digest"


def _check_url(value: Any) -> str | None:
    if value is None:
        return "health_probe_url is missing"
    if not isinstance(value, str):
        return "health_probe_url must be a string"
    if not value.strip():
        return "health_probe_url is empty"
    if any(ch.isspace() for ch in value):
        return "health_probe_url contains whitespace"
    try:
        parts = urlsplit(value)
        host = parts.hostname
        _ = parts.port  # validates the port
    except ValueError:
        return "health_probe_url is malformed"
    if parts.scheme not in ("http", "https"):
        return "health_probe_url must use http or https"
    if not host:
        return "health_probe_url has no host"
    if parts.username is not None or parts.password is not None:
        return "health_probe_url must not embed credentials"
    return None


def _check_gate(value: Any) -> str | None:
    if value is None:
        return "owner_gate is missing"
    if not isinstance(value, Mapping):
        return "owner_gate must be a mapping"
    owner = value.get("owner")
    if not isinstance(owner, str) or not owner.strip():
        return "owner_gate.owner must be a non-empty string"
    if value.get("required") is not True:
        return "owner_gate.required must be true"
    return None


def verify_rollback_plan(manifest: Any) -> dict[str, Any]:
    """Verify one release manifest; return ``{"ok": bool, "errors": [...]}``."""
    if not isinstance(manifest, Mapping):
        return {"ok": False, "errors": ["manifest must be a mapping"]}
    checks = (
        _check_tag(manifest.get("rollback_tag")),
        _check_url(manifest.get("health_probe_url")),
        _check_gate(manifest.get("owner_gate")),
    )
    errors = sorted(e for e in checks if e is not None)
    return {"ok": not errors, "errors": errors}


def verify_release_manifests(manifests: Sequence[Any]) -> dict[str, Any]:
    """Verify many manifests; return a Graded summary keyed by index."""
    if isinstance(manifests, (str, bytes)) or not isinstance(manifests, Sequence):
        raise TypeError("manifests must be a sequence of mappings")
    results = [verify_rollback_plan(m) for m in manifests]
    failed = [i for i, r in enumerate(results) if not r["ok"]]
    return {
        "graded": "pass" if not failed else "fail",
        "total": len(results),
        "failed_indexes": failed,
        "results": results,
    }
