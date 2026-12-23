"""Parse HTTP ``Range: bytes=...`` header values into concrete slices.

Pure standard library, following RFC 9110 section 14. ``parse_range_header``
takes the header value and the total entity length and returns inclusive
``ByteRange`` slices for the three range forms:

- ``bytes=a-b``: offsets ``a`` through ``b``; ``b`` is clamped to the last byte.
- ``bytes=a-``: offset ``a`` through the last byte.
- ``bytes=-n``: the final ``n`` bytes, or the whole entity if ``n`` exceeds it.

Several comma-separated ranges may be given. Slices keep the header's order and
are not merged, even if they overlap. Unsatisfiable ranges are skipped as long
as at least one other range is satisfiable. The number of ranges is not capped.

Errors are split so a server can respond correctly:

- ``MalformedRangeError``: bad syntax or a unit other than ``bytes``. A server
  should ignore the header.
- ``UnsatisfiableRangeError``: valid syntax, but no range overlaps the entity.
  A server should answer ``416 Range Not Satisfiable``. Every range against an
  empty entity is unsatisfiable, since no inclusive slice can describe it.
"""

from __future__ import annotations

import re
from typing import NamedTuple

__all__ = [
    "ByteRange",
    "MalformedRangeError",
    "RangeHeaderError",
    "UnsatisfiableRangeError",
    "parse_range_header",
]

# ``[0-9]`` rather than ``\d``: only ASCII digits are valid in HTTP.
_RANGE_SPEC_RE = re.compile(r"([0-9]*)-([0-9]*)")
_OWS = " \t"


class RangeHeaderError(ValueError):
    """Base class for Range header failures."""


class MalformedRangeError(RangeHeaderError):
    """The header is not a syntactically valid bytes range."""


class UnsatisfiableRangeError(RangeHeaderError):
    """No requested range overlaps the entity."""


class ByteRange(NamedTuple):
    """An inclusive byte slice: ``start`` and ``end`` are both part of it."""

    start: int
    end: int

    @property
    def length(self) -> int:
        """Number of bytes in the slice."""
        return self.end - self.start + 1


def _bounded_int(digits: str, limit: int) -> int:
    """Convert ASCII digits to an int, saturating at ``limit``.

    Oversized values are never passed to ``int``, which rejects very long
    strings with a plain ``ValueError``.
    """
    significant = digits.lstrip("0") or "0"
    if len(significant) > len(str(limit)):
        return limit
    return min(int(significant), limit)


def _is_reversed(first: str, last: str) -> bool:
    """Return True if the number ``last`` is smaller than the number ``first``."""
    first, last = first.lstrip("0"), last.lstrip("0")
    return (len(last), last) < (len(first), first)


def _resolve(spec: str, total_length: int) -> ByteRange | None:
    """Resolve one range spec; ``None`` means it is unsatisfiable."""
    match = _RANGE_SPEC_RE.fullmatch(spec)
    if match is None:
        raise MalformedRangeError(f"invalid range spec: {spec!r}")
    first, last = match.groups()

    if not first:
        if not last:
            raise MalformedRangeError(f"invalid range spec: {spec!r}")
        suffix = _bounded_int(last, total_length)
        if suffix == 0:
            return None
        return ByteRange(total_length - suffix, total_length - 1)

    if last and _is_reversed(first, last):
        raise MalformedRangeError(f"range ends before it starts: {spec!r}")
    start = _bounded_int(first, total_length)
    if start >= total_length:
        return None
    end = total_length - 1
    if last:
        end = _bounded_int(last, end)
    return ByteRange(start, end)


def parse_range_header(header: str, total_length: int) -> list[ByteRange]:
    """Parse a Range header value against an entity of ``total_length`` bytes.

    ``header`` is the value only, such as ``"bytes=0-499"``. Returns a non-empty
    list of ``ByteRange``. Raises ``MalformedRangeError`` or
    ``UnsatisfiableRangeError`` as described in the module docstring,
    ``TypeError`` for wrong argument types and ``ValueError`` for a negative
    ``total_length``.
    """
    if not isinstance(header, str):
        raise TypeError("header must be a str")
    if not isinstance(total_length, int) or isinstance(total_length, bool):
        raise TypeError("total_length must be an int")
    if total_length < 0:
        raise ValueError("total_length must not be negative")

    unit, separator, range_set = header.strip(_OWS).partition("=")
    if not separator or unit.lower() != "bytes":
        raise MalformedRangeError(f"not a bytes range: {header!r}")

    # HTTP list syntax allows empty elements, but at least one spec is required.
    specs = [part.strip(_OWS) for part in range_set.split(",")]
    specs = [spec for spec in specs if spec]
    if not specs:
        raise MalformedRangeError(f"no ranges given: {header!r}")

    # Resolve every spec first so a malformed one rejects the whole header.
    resolved = [_resolve(spec, total_length) for spec in specs]
    ranges = [item for item in resolved if item is not None]
    if not ranges:
        raise UnsatisfiableRangeError(
            f"no satisfiable range for length {total_length}: {header!r}"
        )
    return ranges
