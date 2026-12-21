"""Export accepted task receipts as a normalized, public-safe JSON summary.

:func:`export_receipt_bundle` takes a sequence of receipt mappings such as::

    {
        "receipt_id": "rcpt-1",
        "repo": "acme/api",
        "visibility": "public repo",
        "title": "Upgrade runtime",
        "grade": "Graded",
        "status": "accepted",
        "accepted_at": "2026-01-02T03:04:05Z",
        "changed_paths": ["src/app.py"],
        "checks": [{"name": "pytest", "status": "passed"}],
    }

and returns a JSON-friendly dict with ``schema_version``, ``receipts``,
``totals`` and a ``digest``.  Only receipts whose status is ``accepted`` are
exported.  Only the documented keys are read, so any other key (private
accounting or upstream metadata) never reaches the output, and free text is
scrubbed of vendor names and of values that mention private accounting terms.
Receipts are sorted by ``(receipt_id, repo)`` so the same input always yields
byte-identical output.  Invalid input raises :class:`ReceiptBundleError`.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from .modernization_certificate_builder import REDACTED, VENDOR_NAMES

__all__ = [
    "SCHEMA_VERSION",
    "ReceiptBundleError",
    "export_receipt_bundle",
    "export_receipt_bundle_json",
]

SCHEMA_VERSION = "1"
_ACCEPTED = "accepted"
_VISIBILITY = {
    "public": "public repo",
    "public repo": "public repo",
    "private": "private repo",
    "private repo": "private repo",
}

_VENDOR_RE = re.compile(
    r"(?<![0-9a-z])(?:"
    + "|".join(re.escape(n) for n in sorted(VENDOR_NAMES, key=len, reverse=True))
    + r")(?![0-9a-z])",
    re.IGNORECASE,
)
_PRIVATE_RE = re.compile("reserve|margin|provider", re.IGNORECASE)
_CHECK_STATUSES = {"passed", "failed", "skipped"}


class ReceiptBundleError(ValueError):
    """Raised when receipts cannot be exported."""


def _text(value: Any) -> str:
    if value is None or isinstance(value, (Mapping, list, tuple, set, bytes)):
        return ""
    return " ".join(str(value).split())


def _scrub(value: Any) -> str:
    text = _text(value)
    if _PRIVATE_RE.search(text):
        return REDACTED
    return _VENDOR_RE.sub(REDACTED, text)


def _paths(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, Sequence):
        raise ReceiptBundleError("changed_paths must be a path or a sequence of paths")
    return sorted({_text(p) for p in value if _text(p)})


def _checks(value: Any) -> list[dict[str, str]]:
    if value is None:
        return []
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ReceiptBundleError("checks must be a sequence of mappings")
    out = []
    for check in value:
        if not isinstance(check, Mapping):
            raise ReceiptBundleError("each check must be a mapping")
        name = _scrub(check.get("name"))
        if not name:
            raise ReceiptBundleError("each check needs a name")
        status = _text(check.get("status")).lower()
        out.append({"name": name, "status": status if status in _CHECK_STATUSES else "failed"})
    return sorted(out, key=lambda c: (c["name"], c["status"]))


def _normalize(index: int, receipt: Any) -> dict[str, Any] | None:
    if not isinstance(receipt, Mapping):
        raise ReceiptBundleError(f"receipt {index} must be a mapping")
    if _text(receipt.get("status")).lower() != _ACCEPTED:
        return None
    receipt_id = _text(receipt.get("receipt_id"))
    if not receipt_id:
        raise ReceiptBundleError(f"receipt {index} is missing receipt_id")
    checks = _checks(receipt.get("checks"))
    passed = sum(1 for c in checks if c["status"] == "passed")
    return {
        "receipt_id": _scrub(receipt_id),
        "repo": _scrub(receipt.get("repo")),
        "visibility": _VISIBILITY.get(_text(receipt.get("visibility")).lower(), ""),
        "title": _scrub(receipt.get("title")),
        "grade": "Graded" if _text(receipt.get("grade")).lower() == "graded" else "",
        "status": _ACCEPTED,
        "accepted_at": _text(receipt.get("accepted_at")),
        "changed_paths": _paths(receipt.get("changed_paths")),
        "checks": checks,
        "checks_passed": passed,
        "checks_failed": len(checks) - passed,
    }


def export_receipt_bundle(receipts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Return the normalized summary of the accepted ``receipts``."""
    if isinstance(receipts, (str, bytes)) or not isinstance(receipts, Sequence):
        raise ReceiptBundleError("receipts must be a sequence of mappings")
    items = [r for r in (_normalize(i, x) for i, x in enumerate(receipts)) if r is not None]
    items.sort(key=lambda r: (r["receipt_id"], r["repo"]))
    ids = [r["receipt_id"] for r in items]
    if len(set(ids)) != len(ids):
        raise ReceiptBundleError("duplicate receipt_id in accepted receipts")
    totals = {
        "receipts": len(items),
        "graded": sum(1 for r in items if r["grade"] == "Graded"),
        "public_repo": sum(1 for r in items if r["visibility"] == "public repo"),
        "private_repo": sum(1 for r in items if r["visibility"] == "private repo"),
        "checks_passed": sum(r["checks_passed"] for r in items),
        "checks_failed": sum(r["checks_failed"] for r in items),
    }
    body = {"schema_version": SCHEMA_VERSION, "receipts": items, "totals": totals}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return {**body, "digest": hashlib.sha256(canonical.encode("utf-8")).hexdigest()}


def export_receipt_bundle_json(receipts: Sequence[Mapping[str, Any]]) -> str:
    """Return :func:`export_receipt_bundle` as canonical indented JSON."""
    return json.dumps(export_receipt_bundle(receipts), indent=2, sort_keys=True) + "\n"
