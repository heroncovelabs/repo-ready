"""Parse HTTP byte Range headers into concrete inclusive slices."""

from __future__ import annotations

from typing import List, Tuple

__all__ = [
    "RangeParseError",
    "UnsatisfiableRangeError",
    "parse_range_header",
]


class RangeParseError(ValueError):
    """The Range header or total length is malformed."""


class UnsatisfiableRangeError(RangeParseError):
    """The header is well formed but no range overlaps the entity (HTTP 416)."""


def _parse_int(text: str, spec: str) -> int:
    if not (text.isascii() and text.isdigit()):
        raise RangeParseError(f"invalid range spec: {spec!r}")
    return int(text)


def parse_range_header(header: str, total_length: int) -> List[Tuple[int, int]]:
    """Return inclusive ``(first, last)`` slices for a ``bytes=`` Range header.

    Supports ``a-b``, ``a-`` and ``-n`` comma separated specs. Ends are clamped
    to the entity; specs starting beyond it are dropped. Raises
    ``RangeParseError`` for malformed input and ``UnsatisfiableRangeError`` if
    no spec is satisfiable. Output order follows the header.
    """
    if isinstance(total_length, bool) or not isinstance(total_length, int):
        raise RangeParseError("total_length must be an int")
    if total_length < 0:
        raise RangeParseError("total_length must be non-negative")
    if not isinstance(header, str):
        raise RangeParseError("header must be a string")

    unit, sep, rest = header.strip().partition("=")
    if not sep or unit.strip().lower() != "bytes":
        raise RangeParseError(f"unsupported or missing range unit: {header!r}")

    result: List[Tuple[int, int]] = []
    for raw in rest.split(","):
        spec = raw.strip(" \t")
        if not spec:
            raise RangeParseError("empty range spec")
        first_s, dash, last_s = spec.partition("-")
        if not dash or "-" in last_s:
            raise RangeParseError(f"invalid range spec: {spec!r}")
        if not first_s:
            # suffix range: last n bytes
            n = _parse_int(last_s, spec)
            if n == 0 or total_length == 0:
                continue
            result.append((max(total_length - n, 0), total_length - 1))
            continue
        first = _parse_int(first_s, spec)
        if last_s:
            last = _parse_int(last_s, spec)
            if last < first:
                raise RangeParseError(f"last position before first: {spec!r}")
        else:
            last = total_length - 1
        if first >= total_length:
            continue
        result.append((first, min(last, total_length - 1)))

    if not result:
        raise UnsatisfiableRangeError(
            f"no satisfiable range for length {total_length}: {header!r}"
        )
    return result
