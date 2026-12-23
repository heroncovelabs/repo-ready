"""Parse HTTP byte ``Range`` headers into concrete inclusive slices.

Supports the three byte-range forms defined by RFC 9110 section 14.1.2:

* ``bytes=a-b`` -- bytes ``a`` through ``b`` inclusive (``b`` is clamped to
  the last byte of the entity);
* ``bytes=a-``  -- bytes ``a`` through the end of the entity;
* ``bytes=-n``  -- the final ``n`` bytes of the entity.

Multiple ranges may be separated by commas. Ranges are returned in request
order without merging so the output is a deterministic function of the input.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "ByteRange",
    "InvalidRangeHeaderError",
    "RangeHeaderError",
    "RangeNotSatisfiableError",
    "parse_range_header",
]

_DIGITS = re.compile(r"[0-9]+")
_UNIT = "bytes"


class RangeHeaderError(ValueError):
    """Base class for all Range header parsing failures."""


class InvalidRangeHeaderError(RangeHeaderError):
    """The header is syntactically malformed or uses an unsupported unit."""


class RangeNotSatisfiableError(RangeHeaderError):
    """No requested range overlaps the entity (HTTP 416)."""


@dataclass(frozen=True)
class ByteRange:
    """An inclusive byte slice ``[start, end]`` of an entity."""

    start: int
    end: int

    @property
    def length(self) -> int:
        """Number of bytes covered by the slice."""
        return self.end - self.start + 1


def _parse_int(text: str, header: str) -> int:
    if not _DIGITS.fullmatch(text):
        raise InvalidRangeHeaderError(f"invalid byte position {text!r} in {header!r}")
    return int(text)


def _resolve_spec(spec: str, total_length: int, header: str) -> ByteRange | None:
    """Resolve one range spec, returning ``None`` when it is unsatisfiable."""
    first, sep, last = spec.partition("-")
    if not sep:
        raise InvalidRangeHeaderError(f"range spec {spec!r} is missing '-' in {header!r}")

    if not first:
        suffix = _parse_int(last, header)
        if suffix == 0 or total_length == 0:
            return None
        return ByteRange(max(0, total_length - suffix), total_length - 1)

    start = _parse_int(first, header)
    if last:
        end = _parse_int(last, header)
        if end < start:
            raise InvalidRangeHeaderError(
                f"range spec {spec!r} has last position before first in {header!r}"
            )
    else:
        end = total_length - 1

    if start >= total_length:
        return None
    return ByteRange(start, min(end, total_length - 1))


def parse_range_header(header: str, total_length: int) -> list[ByteRange]:
    """Parse ``header`` against an entity of ``total_length`` bytes.

    Unsatisfiable individual ranges are dropped; if none remain,
    :class:`RangeNotSatisfiableError` is raised. Malformed input raises
    :class:`InvalidRangeHeaderError`. Non-string headers or a non-integer /
    negative ``total_length`` raise :class:`TypeError` / :class:`ValueError`.
    """
    if not isinstance(header, str):
        raise TypeError(f"header must be str, got {type(header).__name__}")
    if isinstance(total_length, bool) or not isinstance(total_length, int):
        raise TypeError(f"total_length must be int, got {type(total_length).__name__}")
    if total_length < 0:
        raise ValueError(f"total_length must be non-negative, got {total_length}")

    unit, sep, range_set = header.strip().partition("=")
    if not sep:
        raise InvalidRangeHeaderError(f"missing '=' in Range header {header!r}")
    if unit.lower() != _UNIT:
        raise InvalidRangeHeaderError(f"unsupported range unit {unit!r} in {header!r}")

    # RFC 9110 list syntax: optional whitespace around commas, empty elements ignored.
    specs = [part.strip() for part in range_set.split(",")]
    specs = [spec for spec in specs if spec]
    if not specs:
        raise InvalidRangeHeaderError(f"no byte ranges in Range header {header!r}")

    resolved = [_resolve_spec(spec, total_length, header) for spec in specs]
    satisfiable = [byte_range for byte_range in resolved if byte_range is not None]
    if not satisfiable:
        raise RangeNotSatisfiableError(
            f"no satisfiable range in {header!r} for length {total_length}"
        )
    return satisfiable
