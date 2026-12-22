"""Parse HTTP ``Range`` headers into concrete inclusive byte slices.

The parser understands the single-range forms defined by RFC 9110 section
14.1.2 for the ``bytes`` unit:

* ``bytes=a-b`` -- closed range, both offsets inclusive;
* ``bytes=a-``  -- open range, from ``a`` to the end of the entity;
* ``bytes=-n``  -- suffix range, the last ``n`` bytes of the entity.

:func:`parse_range_header` resolves a header against a total entity length and
returns a :class:`ByteRange` with concrete, inclusive ``start``/``end``
offsets.  Every malformed or unsatisfiable input raises
:class:`RangeHeaderError` (a :class:`ValueError`), so callers can map failures
onto ``416 Range Not Satisfiable`` or ``400 Bad Request`` deterministically.

The parser is deliberately strict and deterministic:

* the unit must be ``bytes`` (case-insensitive) followed by ``=``;
* surrounding whitespace around the header, the unit and each range spec is
  ignored, but whitespace inside a spec (``bytes=1 - 2``) is rejected;
* only a single range is supported; a comma-separated list raises
  :class:`RangeHeaderError` (multi-range responses are not implemented);
* digits only -- signs, ``+``, underscores and non-ASCII digits are rejected;
* a range whose first offset is beyond the entity, or a suffix of ``0``
  bytes, is unsatisfiable and raises :class:`RangeHeaderError`.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "ByteRange",
    "RangeHeaderError",
    "parse_range_header",
    "parse_range_header_or_none",
]

_UNIT = "bytes"
_DIGITS = frozenset("0123456789")


class RangeHeaderError(ValueError):
    """Raised for malformed, unsupported or unsatisfiable range headers."""


@dataclass(frozen=True, order=True)
class ByteRange:
    """A concrete inclusive byte range ``start..end`` of an entity.

    ``start`` and ``end`` are zero-based offsets and both are inclusive, so
    the number of bytes covered is ``end - start + 1``.
    """

    start: int
    end: int

    def __post_init__(self) -> None:
        if not isinstance(self.start, int) or isinstance(self.start, bool):
            raise RangeHeaderError("start must be an int")
        if not isinstance(self.end, int) or isinstance(self.end, bool):
            raise RangeHeaderError("end must be an int")
        if self.start < 0:
            raise RangeHeaderError("start must be non-negative")
        if self.end < self.start:
            raise RangeHeaderError("end must not be smaller than start")

    @property
    def length(self) -> int:
        """Number of bytes covered by the range."""
        return self.end - self.start + 1

    def as_header(self) -> str:
        """Return the canonical ``bytes=start-end`` header for this range."""
        return f"{_UNIT}={self.start}-{self.end}"

    def as_tuple(self) -> tuple[int, int]:
        """Return ``(start, end)`` for convenient unpacking."""
        return (self.start, self.end)


def parse_range_header(header: str, total_length: int) -> ByteRange:
    """Resolve ``header`` against ``total_length`` into an inclusive range.

    Raises :class:`RangeHeaderError` when the header is not a string, the
    entity length is not a non-negative integer, the header is malformed or
    unsupported, or the requested range cannot be satisfied.
    """
    if not isinstance(header, str):
        raise RangeHeaderError(
            f"header must be a string, got {type(header).__name__}"
        )
    if not isinstance(total_length, int) or isinstance(total_length, bool):
        raise RangeHeaderError(
            f"total_length must be an int, got {type(total_length).__name__}"
        )
    if total_length < 0:
        raise RangeHeaderError("total_length must be non-negative")

    text = header.strip()
    if not text:
        raise RangeHeaderError("header must be a non-empty string")

    unit, separator, spec = text.partition("=")
    if not separator:
        raise RangeHeaderError(f"missing '=' in range header: {header!r}")
    if unit.strip().lower() != _UNIT:
        raise RangeHeaderError(f"unsupported range unit: {unit.strip()!r}")

    spec = spec.strip()
    if not spec:
        raise RangeHeaderError(f"empty range spec in header: {header!r}")
    if "," in spec:
        raise RangeHeaderError("multiple ranges are not supported")

    first, dash, last = spec.partition("-")
    if not dash:
        raise RangeHeaderError(f"range spec must contain '-': {spec!r}")

    if not first:
        # Suffix range: bytes=-n -> the last n bytes.
        suffix = _parse_offset(last, spec)
        if suffix == 0:
            raise RangeHeaderError("suffix length of 0 is unsatisfiable")
        if total_length == 0:
            raise RangeHeaderError("cannot satisfy a range on an empty entity")
        start = max(total_length - suffix, 0)
        return ByteRange(start, total_length - 1)

    start = _parse_offset(first, spec)
    if not last:
        # Open range: bytes=a- -> from a to the end of the entity.
        if start >= total_length:
            raise RangeHeaderError(
                f"start offset {start} is beyond entity length {total_length}"
            )
        return ByteRange(start, total_length - 1)

    end = _parse_offset(last, spec)
    if end < start:
        raise RangeHeaderError(
            f"last-byte-pos {end} is smaller than first-byte-pos {start}"
        )
    if start >= total_length:
        raise RangeHeaderError(
            f"start offset {start} is beyond entity length {total_length}"
        )
    return ByteRange(start, min(end, total_length - 1))


def parse_range_header_or_none(header: str, total_length: int) -> ByteRange | None:
    """Like :func:`parse_range_header` but return ``None`` for bad input."""
    try:
        return parse_range_header(header, total_length)
    except RangeHeaderError:
        return None


def _parse_offset(text: str, spec: str) -> int:
    """Parse a non-empty run of ASCII digits, rejecting everything else."""
    if not text:
        raise RangeHeaderError(f"missing offset in range spec: {spec!r}")
    if not set(text) <= _DIGITS:
        raise RangeHeaderError(f"offset must be ASCII digits: {text!r}")
    return int(text)
