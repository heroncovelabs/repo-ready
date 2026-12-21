"""Lint ledger idempotency keys for namespaced, deterministic formats.

:func:`lintIdempotencyKeys` takes the ledger writes of a public repo or
private repo, each a mapping with:

- ``operation`` (required, non-empty ``str``): the write the key guards, such
  as ``ledger.credit``;
- ``key`` (required, ``str``): the idempotency key sent with the write;
- ``retryable`` (optional ``bool``, default ``True``): whether the write may
  be retried with the same key.

A well-formed key is ``<namespace>:<segment>[:<segment>...]`` where the
namespace is lowercase dotted words (``ledger.payout``) and every segment is
a non-empty run of ``A-Z a-z 0-9 . _ -``. Findings for the same write are
reported in this order:

- ``empty_key`` (error): the key is empty or only whitespace; no other rule
  is checked;
- ``key_too_long`` (error): the key is longer than ``max_length`` characters;
- ``invalid_characters`` (error): the key holds characters outside
  ``A-Z a-z 0-9 . _ - :``;
- ``missing_namespace`` (error): the key has no ``:`` separated namespace;
- ``invalid_namespace`` (error): the namespace is not lowercase dotted words;
- ``empty_segment`` (error): a segment after the namespace is empty;
- ``random_uuid`` (error, retryable writes only): the key embeds a random or
  time-based UUID (any version other than the name-based versions 3 and 5),
  which changes on each retry and defeats deduplication;
- ``timestamp_component`` (warning, retryable writes only): a segment is a
  Unix epoch timestamp (10 or 13 digits) or an ISO-8601 date-time, which
  usually changes on retry;
- ``key_collision`` (error): an earlier write with a different operation
  already used the same key, so one write would be dropped as a duplicate.

Only the Python standard library is used and findings are sorted by write
index and rule order, so results are fully deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass

__all__ = ["DEFAULT_MAX_LENGTH", "RULES", "IdempotencyKeyFinding", "lintIdempotencyKeys"]

ERROR = "error"
WARNING = "warning"

DEFAULT_MAX_LENGTH = 128

# Rule identifiers in the order findings on the same write are reported.
RULES = (
    "empty_key",
    "key_too_long",
    "invalid_characters",
    "missing_namespace",
    "invalid_namespace",
    "empty_segment",
    "random_uuid",
    "timestamp_component",
    "key_collision",
)

_RULE_ORDER = {rule: index for index, rule in enumerate(RULES)}

_DETERMINISTIC_UUID_VERSIONS = frozenset({"3", "5"})

_INVALID_CHARACTER = re.compile(r"[^A-Za-z0-9._:-]")
_NAMESPACE = re.compile(r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*")
_UUID = re.compile(
    r"(?<![0-9a-f])[0-9a-f]{8}-[0-9a-f]{4}-([0-9a-f])[0-9a-f]{3}-[0-9a-f]{4}-[0-9a-f]{12}(?![0-9a-f])",
    re.IGNORECASE,
)
_EPOCH = re.compile(r"\d{10}|\d{13}")
_ISO_DATETIME = re.compile(r"\d{4}-\d{2}-\d{2}[Tt]\d{2}")


@dataclass(frozen=True)
class IdempotencyKeyFinding:
    """One key problem: ``index`` is the 0-based position of the write in the input."""

    index: int
    operation: str
    key: str
    rule: str
    severity: str
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


def _validate_write(index: int, write: object) -> tuple[str, str, bool]:
    if not isinstance(write, Mapping):
        raise TypeError(f"write {index} must be a mapping")
    operation = write.get("operation")
    key = write.get("key")
    retryable = write.get("retryable", True)
    if not isinstance(operation, str) or not operation.strip():
        raise ValueError(f"write {index} must have a non-empty str operation")
    if not isinstance(key, str):
        raise TypeError(f"write {index} key must be a str")
    if not isinstance(retryable, bool):
        raise TypeError(f"write {index} retryable must be a bool")
    return operation.strip(), key, retryable


def _format_problems(key: str, max_length: int) -> list[tuple[str, str, str]]:
    """Return ``(rule, severity, message)`` for every format rule ``key`` breaks."""
    if not key.strip():
        return [("empty_key", ERROR, "idempotency key is empty")]
    problems = []
    if len(key) > max_length:
        problems.append(("key_too_long", ERROR, f"key is {len(key)} characters, over the limit of {max_length}"))
    bad = sorted(set(_INVALID_CHARACTER.findall(key)))
    if bad:
        problems.append(("invalid_characters", ERROR, f"key holds invalid characters {''.join(bad)!r}"))
    namespace, separator, rest = key.partition(":")
    if not separator or not namespace:
        problems.append(("missing_namespace", ERROR, "key has no '<namespace>:' prefix"))
        return problems
    if not _NAMESPACE.fullmatch(namespace):
        problems.append(("invalid_namespace", ERROR, f"namespace {namespace!r} is not lowercase dotted words"))
    if any(not segment for segment in rest.split(":")):
        problems.append(("empty_segment", ERROR, "key has an empty segment after the namespace"))
    return problems


def _retry_problems(key: str) -> list[tuple[str, str, str]]:
    """Return ``(rule, severity, message)`` for parts of ``key`` that change on retry."""
    problems = []
    for match in _UUID.finditer(key):
        version = match.group(1)
        if version not in _DETERMINISTIC_UUID_VERSIONS:
            problems.append(
                ("random_uuid", ERROR, f"retryable key embeds version {version} UUID {match.group(0)!r}")
            )
            break
    for segment in key.split(":")[1:]:
        if _EPOCH.fullmatch(segment) or _ISO_DATETIME.match(segment):
            problems.append(("timestamp_component", WARNING, f"retryable key embeds timestamp {segment!r}"))
            break
    return problems


def lintIdempotencyKeys(
    writes: Iterable[Mapping[str, object]], *, max_length: int = DEFAULT_MAX_LENGTH
) -> list[IdempotencyKeyFinding]:
    """Lint the idempotency keys of ``writes``.

    Findings are sorted by write index and ``RULES`` order; an empty list
    means every key is namespaced and deterministic.

    Raises:
        TypeError: When ``writes`` is not an iterable of mappings, a key is
            not a ``str``, ``retryable`` is not a ``bool`` or ``max_length``
            is not an ``int``.
        ValueError: When an operation is missing or blank, or ``max_length``
            is not positive.
    """
    if isinstance(writes, (str, bytes, Mapping)) or not isinstance(writes, Iterable):
        raise TypeError("writes must be an iterable of mappings")
    if isinstance(max_length, bool) or not isinstance(max_length, int):
        raise TypeError("max_length must be an int")
    if max_length < 1:
        raise ValueError("max_length must be positive")
    findings = []
    first_use: dict[str, tuple[int, str]] = {}
    for index, write in enumerate(writes):
        operation, key, retryable = _validate_write(index, write)
        problems = _format_problems(key, max_length)
        if key.strip():
            if retryable:
                problems.extend(_retry_problems(key))
            earlier = first_use.setdefault(key, (index, operation))
            if earlier[1] != operation:
                problems.append(
                    (
                        "key_collision",
                        ERROR,
                        f"key already used by write {earlier[0]} for operation {earlier[1]!r}",
                    )
                )
        findings.extend(
            IdempotencyKeyFinding(index, operation, key, rule, severity, message)
            for rule, severity, message in problems
        )
    return sorted(findings, key=lambda f: (f.index, _RULE_ORDER[f.rule]))
