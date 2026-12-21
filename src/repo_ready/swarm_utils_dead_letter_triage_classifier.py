"""Deterministic triage classifier for dead-lettered queue items.

:func:`classify_item` assigns a :class:`DeadLetterItem` one category:

- ``scope_rejection``: the work was refused as unauthorised or out of scope;
- ``contract_mismatch``: the payload or protocol does not match the contract;
- ``timeout``: a deadline, lease or wait was exceeded;
- ``transient_transport``: the connection or an intermediary failed;
- ``unclassified``: no recognised signal, so a person should look at it.

Signals are read in order of trust: ``error_code``, then ``status_code``, then
the free-text ``reason``.  The first of these with a recognised signal decides
the category, and later ones are ignored.  When one ``reason`` matches several
categories, the first one in the list above wins, so that work which would be
refused again is never marked for retry.  Only ``timeout`` and
``transient_transport`` are retryable.

The classifier never reads repositories or the network, so items from a public
repo and a private repo are treated alike.  Results never echo ``reason`` text
beyond the fixed phrase that matched.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

SCOPE_REJECTION = "scope_rejection"
CONTRACT_MISMATCH = "contract_mismatch"
TIMEOUT = "timeout"
TRANSIENT_TRANSPORT = "transient_transport"
UNCLASSIFIED = "unclassified"

# Ordered by precedence.
CATEGORIES: tuple[str, ...] = (
    SCOPE_REJECTION,
    CONTRACT_MISMATCH,
    TIMEOUT,
    TRANSIENT_TRANSPORT,
    UNCLASSIFIED,
)
RETRYABLE_CATEGORIES = frozenset({TIMEOUT, TRANSIENT_TRANSPORT})

SIGNATURE = "The Ormas team"

# Keys are compared after lower-casing and mapping "-", "." and spaces to "_".
ERROR_CODES: Mapping[str, str] = {
    "forbidden": SCOPE_REJECTION,
    "insufficient_scope": SCOPE_REJECTION,
    "out_of_scope": SCOPE_REJECTION,
    "permission_denied": SCOPE_REJECTION,
    "scope_rejected": SCOPE_REJECTION,
    "scope_rejection": SCOPE_REJECTION,
    "scope_violation": SCOPE_REJECTION,
    "unauthorized": SCOPE_REJECTION,
    "contract_mismatch": CONTRACT_MISMATCH,
    "invalid_payload": CONTRACT_MISMATCH,
    "protocol_mismatch": CONTRACT_MISMATCH,
    "schema_mismatch": CONTRACT_MISMATCH,
    "unsupported_version": CONTRACT_MISMATCH,
    "deadline_exceeded": TIMEOUT,
    "etimedout": TIMEOUT,
    "lease_expired": TIMEOUT,
    "timed_out": TIMEOUT,
    "timeout": TIMEOUT,
    "connection_refused": TRANSIENT_TRANSPORT,
    "connection_reset": TRANSIENT_TRANSPORT,
    "econnrefused": TRANSIENT_TRANSPORT,
    "econnreset": TRANSIENT_TRANSPORT,
    "network_error": TRANSIENT_TRANSPORT,
    "rate_limited": TRANSIENT_TRANSPORT,
    "service_unavailable": TRANSIENT_TRANSPORT,
    "transport_error": TRANSIENT_TRANSPORT,
}

# Ambiguous statuses such as 409 and 500 are deliberately absent.
STATUS_CODES: Mapping[int, str] = {
    401: SCOPE_REJECTION,
    403: SCOPE_REJECTION,
    400: CONTRACT_MISMATCH,
    415: CONTRACT_MISMATCH,
    422: CONTRACT_MISMATCH,
    408: TIMEOUT,
    504: TIMEOUT,
    429: TRANSIENT_TRANSPORT,
    502: TRANSIENT_TRANSPORT,
    503: TRANSIENT_TRANSPORT,
}

# Ordered by precedence.
REASON_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        SCOPE_REJECTION,
        re.compile(
            r"\bscope (?:rejected|rejection|denied|violation)\b|\binsufficient[ _]scope\b"
            r"|\bout of scope\b|\boutside (?:the )?(?:allowed|permitted) (?:paths?|scope)\b"
            r"|\bimmutable path\b|\bpermission denied\b|\bforbidden\b|\bunauthorized\b",
            re.IGNORECASE,
        ),
    ),
    (
        CONTRACT_MISMATCH,
        re.compile(
            r"\b(?:contract|schema|protocol) (?:mismatch|violation)\b"
            r"|\bschema validation failed\b|\bmissing required (?:field|key)\b"
            r"|\b(?:unknown|unexpected) field\b|\binvalid payload\b"
            r"|\bunsupported (?:contract|schema|protocol) version\b|\bJSONDecodeError\b",
            re.IGNORECASE,
        ),
    ),
    (
        TIMEOUT,
        # "timeout=30" is a setting being logged, not a timeout that happened.
        re.compile(
            r"\btimed out\b|\bTimeoutError\b|\btimeout\b(?!\s*[=:])"
            r"|\bdeadline exceeded\b|\blease expired\b|\bETIMEDOUT\b",
            re.IGNORECASE,
        ),
    ),
    (
        TRANSIENT_TRANSPORT,
        re.compile(
            r"\bconnection (?:refused|reset|aborted|closed)\b"
            r"|\bConnection(?:Refused|Reset|Aborted)Error\b|\bBrokenPipeError\b"
            r"|\bbroken pipe\b|\bECONNRESET\b|\bECONNREFUSED\b"
            r"|\bnetwork (?:is )?unreachable\b|\bname resolution\b"
            r"|\bbad gateway\b|\bservice unavailable\b",
            re.IGNORECASE,
        ),
    ),
)

_CODE_SEPARATOR_RE = re.compile(r"[\s.-]+")


class DeadLetterError(ValueError):
    """Raised for malformed dead-letter items or batches."""


@dataclass(frozen=True)
class DeadLetterItem:
    """One dead-lettered queue item.

    ``item_id`` is a non-empty printable string.  ``error_code`` and ``reason``
    are strings, possibly empty.  ``status_code`` is ``None`` or an integer from
    100 to 599.  Invalid values raise :class:`DeadLetterError`.
    """

    item_id: str
    reason: str = ""
    error_code: str = ""
    status_code: int | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.item_id, str)
            or not self.item_id.strip()
            or not self.item_id.isprintable()
        ):
            raise DeadLetterError("item_id must be a non-empty printable string")
        for name in ("reason", "error_code"):
            if not isinstance(getattr(self, name), str):
                raise DeadLetterError(f"item {self.item_id!r}: {name} must be a string")
        status = self.status_code
        if status is not None and (
            isinstance(status, bool)
            or not isinstance(status, int)
            or not 100 <= status <= 599
        ):
            raise DeadLetterError(
                f"item {self.item_id!r}: status_code must be None or 100-599"
            )

    @classmethod
    def from_mapping(cls, data: Mapping[str, object]) -> DeadLetterItem:
        """Build an item from a decoded queue record.

        ``item_id`` is required.  Missing or ``None`` optional fields take their
        defaults, and unrelated keys are ignored.
        """
        if not isinstance(data, Mapping):
            raise DeadLetterError(f"expected a mapping, got {type(data).__name__}")
        if "item_id" not in data:
            raise DeadLetterError("record is missing item_id")
        optional = ("reason", "error_code", "status_code")
        fields = {name: data[name] for name in optional if data.get(name) is not None}
        return cls(item_id=data["item_id"], **fields)  # type: ignore[arg-type]


@dataclass(frozen=True)
class Triage:
    """Outcome for one item.

    ``evidence`` names the signal that decided the category, for example
    ``status_code:403``; it is empty for ``unclassified``.
    """

    item_id: str
    category: str
    evidence: str = ""

    @property
    def retryable(self) -> bool:
        """Whether re-queuing the item unchanged may succeed."""
        return self.category in RETRYABLE_CATEGORIES

    def to_dict(self) -> dict[str, object]:
        return {
            "category": self.category,
            "evidence": self.evidence,
            "item_id": self.item_id,
            "retryable": self.retryable,
        }


@dataclass(frozen=True)
class TriageReport:
    """Outcomes for a batch, ordered by ``item_id``."""

    results: tuple[Triage, ...]

    @property
    def counts(self) -> dict[str, int]:
        """Number of items per category, including categories with none."""
        counts = dict.fromkeys(CATEGORIES, 0)
        for result in self.results:
            counts[result.category] += 1
        return counts

    def to_json(self) -> str:
        """Return the report as one canonical JSON document."""
        return json.dumps(
            {
                "counts": self.counts,
                "results": [result.to_dict() for result in self.results],
                "signature": SIGNATURE,
            },
            sort_keys=True,
            separators=(",", ":"),
        )

    def to_markdown(self) -> str:
        """Return the report as a signed Markdown table."""
        lines = [
            "# Dead-letter triage",
            "",
            "| Item | Category | Retryable | Evidence |",
            "| --- | --- | --- | --- |",
        ]
        for result in self.results:
            item_id = result.item_id.replace("\\", "\\\\").replace("|", "\\|")
            retry = "yes" if result.retryable else "no"
            lines.append(
                f"| {item_id} | {result.category} | {retry} | {result.evidence or '-'} |"
            )
        lines.extend(["", SIGNATURE])
        return "\n".join(lines) + "\n"


def classify_item(item: DeadLetterItem) -> Triage:
    """Classify one item; see the module docstring for the rules."""
    if not isinstance(item, DeadLetterItem):
        raise DeadLetterError(f"expected DeadLetterItem, got {type(item).__name__}")

    code = _CODE_SEPARATOR_RE.sub("_", item.error_code.strip().lower())
    if code in ERROR_CODES:
        return Triage(item.item_id, ERROR_CODES[code], f"error_code:{code}")

    if item.status_code in STATUS_CODES:
        category = STATUS_CODES[item.status_code]
        return Triage(item.item_id, category, f"status_code:{item.status_code}")

    # Collapse whitespace so that wrapped lines still match multi-word phrases.
    reason = " ".join(item.reason.split())
    for category, pattern in REASON_PATTERNS:
        match = pattern.search(reason)
        if match:
            return Triage(item.item_id, category, f"reason:{match.group(0).lower()}")
    return Triage(item.item_id, UNCLASSIFIED)


def classify_items(items: Iterable[DeadLetterItem]) -> TriageReport:
    """Classify a batch; an empty batch is valid, duplicate ids are not."""
    by_id: dict[str, Triage] = {}
    for item in items:
        result = classify_item(item)
        if result.item_id in by_id:
            raise DeadLetterError(f"duplicate item id: {result.item_id!r}")
        by_id[result.item_id] = result
    return TriageReport(tuple(by_id[item_id] for item_id in sorted(by_id)))
