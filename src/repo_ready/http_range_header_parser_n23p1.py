"""Parse HTTP byte ``Range`` headers into concrete inclusive slices.

``parse_range_header`` resolves ``bytes=a-b``, ``bytes=a-`` and ``bytes=-n``
(alone or comma-separated) against a total entity length, following RFC 9110
section 14:

* the unit name is case-insensitive; only ``bytes`` is supported;
* a last position past the end is clamped to the final byte, and a suffix
  longer than the entity selects the whole entity;
* a range starting at or past the end, and a zero-length suffix, are
  unsatisfiable and dropped; if no range remains,
  :class:`UnsatisfiableRangeError` is raised (answer ``416``);
* any syntax error, including a last position below the first, invalidates the
  whole header with :class:`MalformedRangeError` (ignore the header).

An empty entity has no addressable bytes, so every well-formed range against it
is unsatisfiable.  Slices keep the order of the request and are neither merged
nor de-duplicated; ``max_ranges`` bounds how many a header may ask for.  Only
the standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "DEFAULT_MAX_RANGES",
    "ByteRange",
    "MalformedRangeError",
    "RangeError",
    "UnsatisfiableRangeError",
    "parse_range_header",
]

DEFAULT_MAX_RANGES = 100

_OWS = " \t"
_SPEC_RE = re.compile(r"([0-9]*)-([0-9]*)")


class RangeError(ValueError):
    """Base class for ``Range`` header errors."""


class MalformedRangeError(RangeError):
    """The header is not a usable byte range set and should be ignored."""


class UnsatisfiableRangeError(RangeError):
    """The header is well formed but selects no byte of the entity."""

    def __init__(self, total_length: int) -> None:
        super().__init__(f"no satisfiable range for entity of length {total_length}")
        self.total_length = total_length
        #: ``Content-Range`` value to send with the ``416`` response.
        self.content_range = f"bytes */{total_length}"


@dataclass(frozen=True)
class ByteRange:
    """An inclusive slice ``start..end`` of the entity."""

    start: int
    end: int

    @property
    def length(self) -> int:
        """Number of bytes in the slice."""
        return self.end - self.start + 1

    def content_range(self, total_length: int) -> str:
        """Return the ``Content-Range`` value for a ``206`` response."""
        return f"bytes {self.start}-{self.end}/{total_length}"


def parse_range_header(
    header: str, total_length: int, *, max_ranges: int = DEFAULT_MAX_RANGES
) -> list[ByteRange]:
    """Resolve ``header`` against an entity of ``total_length`` bytes.

    Returns a non-empty list of satisfiable slices in request order.  Raises
    :class:`MalformedRangeError` for bad syntax, an unsupported unit or more
    than ``max_ranges`` ranges, :class:`UnsatisfiableRangeError` when nothing
    can be served, and plain ``ValueError`` for invalid arguments.
    """
    if not isinstance(header, str):
        raise ValueError("header must be a string")
    _require_int(total_length, "total_length", 0)
    _require_int(max_ranges, "max_ranges", 1)

    unit, separator, range_set = header.strip(_OWS).partition("=")
    if not separator or unit.lower() != "bytes":
        raise MalformedRangeError("header must start with 'bytes='")

    specs = [spec for part in range_set.split(",") if (spec := part.strip(_OWS))]
    if not specs:
        raise MalformedRangeError("header names no range")
    if len(specs) > max_ranges:
        raise MalformedRangeError(f"header names more than {max_ranges} ranges")

    # Resolve every spec before judging satisfiability: one bad spec voids all.
    resolved = [_resolve(spec, total_length) for spec in specs]
    ranges = [item for item in resolved if item is not None]
    if not ranges:
        raise UnsatisfiableRangeError(total_length)
    return ranges


def _resolve(spec: str, total_length: int) -> ByteRange | None:
    """Resolve one range spec; ``None`` means unsatisfiable."""
    match = _SPEC_RE.fullmatch(spec)
    if match is None or spec == "-":
        raise MalformedRangeError(f"invalid range spec: {spec[:40]!r}")
    first, last = match.groups()

    if not first:
        count = _bounded_int(last, total_length)
        if count == 0 or total_length == 0:
            return None
        return ByteRange(total_length - count, total_length - 1)

    if last and _magnitude(last) < _magnitude(first):
        raise MalformedRangeError("last position is below first position")
    start = _bounded_int(first, total_length)
    if start >= total_length:
        return None
    end = total_length - 1
    if last:
        end = min(_bounded_int(last, total_length), end)
    return ByteRange(start, end)


def _magnitude(digits: str) -> tuple[int, str]:
    """Sort key ordering digit strings numerically without converting them."""
    significant = digits.lstrip("0")
    return len(significant), significant


def _bounded_int(digits: str, limit: int) -> int:
    """Return ``min(int(digits), limit)``, safe for arbitrarily long input."""
    if _magnitude(digits) >= _magnitude(str(limit)):
        return limit
    return int(digits.lstrip("0") or "0")


def _require_int(value: int, name: str, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
