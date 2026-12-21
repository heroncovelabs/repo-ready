"""Verify receipt digests and contract digest bindings across delivered tasks.

A delivery receipt is a JSON object describing one delivered task.  It must
carry at least:

- ``task_id``: non-empty string naming the task;
- ``contract_digest``: digest of the contract the task was delivered against;
- ``receipt_digest``: digest of the receipt itself.

Digests are written as ``sha256:`` followed by 64 lowercase hex characters and
are computed over canonical JSON (sorted keys, compact separators, UTF-8, no
NaN or infinity).  ``receipt_digest`` covers every receipt field except
``receipt_digest`` itself, so changing any other field invalidates it.

``verify_receipts`` checks each receipt against the known contracts and
returns a ``VerificationReport`` listing every problem found.  The same inputs
always produce an identical report: issues are ordered by receipt index, then
by check order.  Problems with individual receipts become issues; only a
malformed top-level argument or an unencodable contract raises
``ReceiptVerifierError``.  Issue details name fields and tasks but never echo
receipt or contract contents, so reports are safe to share from a private repo
into a public repo.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

DIGEST_PREFIX = "sha256:"
REQUIRED_FIELDS = ("task_id", "contract_digest", "receipt_digest")

MALFORMED_RECEIPT = "malformed_receipt"
MISSING_FIELD = "missing_field"
INVALID_FIELD = "invalid_field"
INVALID_DIGEST = "invalid_digest"
UNENCODABLE_RECEIPT = "unencodable_receipt"
RECEIPT_DIGEST_MISMATCH = "receipt_digest_mismatch"
UNKNOWN_TASK = "unknown_task"
CONTRACT_DIGEST_MISMATCH = "contract_digest_mismatch"
DUPLICATE_TASK = "duplicate_task"

_DIGEST_RE = re.compile(r"sha256:[0-9a-f]{64}")


class ReceiptVerifierError(ValueError):
    """Raised when the verifier's top-level inputs cannot be used at all."""


@dataclass(frozen=True)
class ReceiptIssue:
    """One problem found with the receipt at ``index``."""

    index: int
    task_id: str | None
    code: str
    detail: str


@dataclass(frozen=True)
class VerificationReport:
    """Outcome of verifying a batch of receipts.

    ``verified`` lists, in input order, the task ids whose receipts passed
    every check; ``issues`` lists every failed check.
    """

    checked: int
    verified: tuple[str, ...]
    issues: tuple[ReceiptIssue, ...]

    @property
    def ok(self) -> bool:
        """True when every receipt passed every check."""
        return not self.issues

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready summary of the report."""
        return {
            "checked": self.checked,
            "verified": list(self.verified),
            "ok": self.ok,
            "issues": [
                {
                    "index": issue.index,
                    "task_id": issue.task_id,
                    "code": issue.code,
                    "detail": issue.detail,
                }
                for issue in self.issues
            ],
        }


def canonical_json(value: Any) -> bytes:
    """Encode ``value`` as canonical JSON bytes.

    Raises ``ReceiptVerifierError`` for values JSON cannot represent exactly,
    including NaN, infinity, and non-string mapping keys.
    """
    _reject_non_string_keys(value)
    try:
        text = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ReceiptVerifierError("value is not canonical JSON") from exc
    return text.encode("utf-8")


def compute_digest(value: Any) -> str:
    """Return the ``sha256:`` digest of ``value``'s canonical JSON."""
    return DIGEST_PREFIX + hashlib.sha256(canonical_json(value)).hexdigest()


def is_valid_digest(value: object) -> bool:
    """True when ``value`` is a well-formed ``sha256:<64 lowercase hex>`` string."""
    return isinstance(value, str) and _DIGEST_RE.fullmatch(value) is not None


def contract_digest(contract: Mapping[str, Any]) -> str:
    """Return the digest a receipt must carry to bind to ``contract``."""
    if not isinstance(contract, Mapping):
        raise ReceiptVerifierError("contract must be a mapping")
    return compute_digest(dict(contract))


def receipt_digest(receipt: Mapping[str, Any]) -> str:
    """Return the digest of ``receipt`` excluding its ``receipt_digest`` field."""
    if not isinstance(receipt, Mapping):
        raise ReceiptVerifierError("receipt must be a mapping")
    body = {key: value for key, value in receipt.items() if key != "receipt_digest"}
    return compute_digest(body)


def seal_receipt(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of ``receipt`` with a freshly computed ``receipt_digest``."""
    sealed = dict(receipt)
    sealed["receipt_digest"] = receipt_digest(receipt)
    return sealed


def verify_receipts(
    receipts: Sequence[Mapping[str, Any]],
    contracts: Mapping[str, Mapping[str, Any]],
) -> VerificationReport:
    """Verify every receipt's own digest and its binding to its task's contract.

    ``contracts`` maps task ids to contract objects.  Each receipt is checked
    for required fields, well-formed digests, a matching ``receipt_digest``,
    a known task, a ``contract_digest`` equal to that task's contract digest,
    and that no earlier receipt already covered the same task.
    """
    if isinstance(receipts, (str, bytes)) or not isinstance(receipts, Sequence):
        raise ReceiptVerifierError("receipts must be a sequence of mappings")
    if not isinstance(contracts, Mapping):
        raise ReceiptVerifierError("contracts must be a mapping of task ids")
    expected: dict[str, str] = {}
    for task_id, contract in contracts.items():
        if not isinstance(task_id, str) or not task_id:
            raise ReceiptVerifierError("contract task ids must be non-empty strings")
        expected[task_id] = contract_digest(contract)

    issues: list[ReceiptIssue] = []
    verified: list[str] = []
    seen: set[str] = set()
    for index, receipt in enumerate(receipts):
        found = _check_receipt(index, receipt, expected, seen)
        issues.extend(found)
        task_id = receipt.get("task_id") if isinstance(receipt, Mapping) else None
        if isinstance(task_id, str) and task_id:
            seen.add(task_id)
            if not found:
                verified.append(task_id)
    return VerificationReport(
        checked=len(receipts), verified=tuple(verified), issues=tuple(issues)
    )


def _check_receipt(
    index: int,
    receipt: object,
    expected: Mapping[str, str],
    seen: set[str],
) -> list[ReceiptIssue]:
    if not isinstance(receipt, Mapping):
        issue = ReceiptIssue(index, None, MALFORMED_RECEIPT, "receipt is not a mapping")
        return [issue]

    raw_task_id = receipt.get("task_id")
    task_id = raw_task_id if isinstance(raw_task_id, str) and raw_task_id else None
    issues: list[ReceiptIssue] = []

    def report(code: str, detail: str) -> None:
        issues.append(ReceiptIssue(index, task_id, code, detail))

    for field in REQUIRED_FIELDS:
        if field not in receipt:
            report(MISSING_FIELD, f"missing required field '{field}'")
    if "task_id" in receipt and task_id is None:
        report(INVALID_FIELD, "'task_id' must be a non-empty string")
    for field in ("contract_digest", "receipt_digest"):
        if field in receipt and not is_valid_digest(receipt[field]):
            report(INVALID_DIGEST, f"'{field}' is not a sha256 digest")
    if issues:
        return issues

    try:
        actual = receipt_digest(receipt)
    except ReceiptVerifierError:
        report(UNENCODABLE_RECEIPT, "receipt is not canonical JSON")
        return issues
    if not hmac.compare_digest(actual, receipt["receipt_digest"]):
        report(RECEIPT_DIGEST_MISMATCH, "'receipt_digest' does not match receipt body")

    bound = expected.get(task_id)
    if bound is None:
        report(UNKNOWN_TASK, f"no contract for task '{task_id}'")
    elif not hmac.compare_digest(bound, receipt["contract_digest"]):
        report(
            CONTRACT_DIGEST_MISMATCH,
            f"'contract_digest' does not bind to task '{task_id}'",
        )

    if task_id in seen:
        report(DUPLICATE_TASK, f"task '{task_id}' already has a receipt")
    return issues


def _reject_non_string_keys(value: Any) -> None:
    # json.dumps silently coerces int/float/bool/None keys to strings, which
    # would let distinct objects share a digest.
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ReceiptVerifierError("mapping keys must be strings")
            _reject_non_string_keys(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _reject_non_string_keys(item)
