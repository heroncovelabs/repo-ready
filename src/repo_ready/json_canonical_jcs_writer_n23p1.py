"""Serialize JSON-compatible values as canonical UTF-8 JSON (RFC 8785 / JCS).

The output follows the JSON Canonicalization Scheme:

* No insignificant whitespace.
* Object members are sorted by their names compared as sequences of UTF-16
  code units.
* Strings escape only ``"``, ``\\`` and control characters below U+0020;
  ``\\b``, ``\\t``, ``\\n``, ``\\f`` and ``\\r`` use their short forms and the
  other control characters use lowercase ``\\u00xx``.  Every other character,
  including non-ASCII text, is written literally.
* Numbers are formatted like ECMAScript ``Number.prototype.toString``:
  shortest round-trip digits, ``-0`` becomes ``0``, and exponent notation is
  used for magnitudes below ``1e-6`` or at least ``1e21``.

Accepted input types are ``None``, ``bool``, ``int``, ``float``, ``str``,
:class:`~collections.abc.Mapping` with ``str`` keys, ``list`` and ``tuple``.
Anything else is rejected with :class:`CanonicalJSONError`, as are ``NaN``
and infinities, integers that an IEEE 754 double cannot represent exactly,
strings holding lone surrogates and circular references.

Only the Python standard library is used; output is fully deterministic.
"""

import math
from collections.abc import Callable, Mapping
from typing import Any

__all__ = ["CanonicalJSONError", "canonicalize", "canonicalize_str"]

_SHORT_ESCAPES = {
    '"': '\\"',
    "\\": "\\\\",
    "\b": "\\b",
    "\t": "\\t",
    "\n": "\\n",
    "\f": "\\f",
    "\r": "\\r",
}


class CanonicalJSONError(ValueError):
    """Raised when a value cannot be serialized as canonical JSON."""


def canonicalize(value: Any) -> bytes:
    """Return the canonical JSON encoding of ``value`` as UTF-8 bytes."""
    return canonicalize_str(value).encode("utf-8")


def canonicalize_str(value: Any) -> str:
    """Return the canonical JSON encoding of ``value`` as text."""
    parts: list[str] = []
    _write(value, parts, set(), "$")
    return "".join(parts)


def _write(value: Any, parts: list[str], active: set[int], path: str) -> None:
    if value is None:
        parts.append("null")
    elif value is True:
        parts.append("true")
    elif value is False:
        parts.append("false")
    elif isinstance(value, int):
        parts.append(_format_int(value, path))
    elif isinstance(value, float):
        parts.append(_format_float(value, path))
    elif isinstance(value, str):
        parts.append(_format_string(value, path))
    elif isinstance(value, Mapping):
        _write_container(value, parts, active, path, _write_object)
    elif isinstance(value, (list, tuple)):
        _write_container(value, parts, active, path, _write_array)
    else:
        raise CanonicalJSONError(
            f"{path}: unsupported type {type(value).__name__!r}"
        )


def _write_container(
    value: Any,
    parts: list[str],
    active: set[int],
    path: str,
    writer: Callable[[Any, list[str], set[int], str], None],
) -> None:
    marker = id(value)
    if marker in active:
        raise CanonicalJSONError(f"{path}: circular reference detected")
    active.add(marker)
    writer(value, parts, active, path)
    active.remove(marker)


def _write_object(
    value: Mapping[Any, Any], parts: list[str], active: set[int], path: str
) -> None:
    for key in value:
        if not isinstance(key, str):
            raise CanonicalJSONError(
                f"{path}: object key {key!r} is not a string"
            )
        _check_surrogates(key, f"{path}: object key {key!r}")
    parts.append("{")
    for index, key in enumerate(sorted(value, key=_utf16_sort_key)):
        if index:
            parts.append(",")
        parts.append(_format_string(key, path))
        parts.append(":")
        _write(value[key], parts, active, f"{path}[{key!r}]")
    parts.append("}")


def _write_array(
    value: list[Any] | tuple[Any, ...],
    parts: list[str],
    active: set[int],
    path: str,
) -> None:
    parts.append("[")
    for index, item in enumerate(value):
        if index:
            parts.append(",")
        _write(item, parts, active, f"{path}[{index}]")
    parts.append("]")


def _utf16_sort_key(key: str) -> bytes:
    # Big-endian byte order compares exactly like UTF-16 code units.
    return key.encode("utf-16-be")


def _check_surrogates(text: str, where: str) -> None:
    for char in text:
        if "\ud800" <= char <= "\udfff":
            raise CanonicalJSONError(
                f"{where}: lone surrogate U+{ord(char):04X} is not valid UTF-8"
            )


def _format_string(text: str, path: str) -> str:
    _check_surrogates(text, path)
    out = ['"']
    for char in text:
        escaped = _SHORT_ESCAPES.get(char)
        if escaped is not None:
            out.append(escaped)
        elif char < " ":
            out.append(f"\\u{ord(char):04x}")
        else:
            out.append(char)
    out.append('"')
    return "".join(out)


def _format_int(value: int, path: str) -> str:
    try:
        as_float = float(value)
    except OverflowError:
        as_float = math.inf
    if as_float != value:
        raise CanonicalJSONError(
            f"{path}: integer {value} is not exactly representable as an "
            "IEEE 754 double"
        )
    return _format_float(as_float, path)


def _format_float(value: float, path: str) -> str:
    if not math.isfinite(value):
        raise CanonicalJSONError(f"{path}: {value!r} is not allowed in JSON")
    if value == 0:
        return "0"
    sign = "-" if value < 0 else ""
    digits, point = _shortest_digits(abs(value))
    count = len(digits)
    if count <= point <= 21:
        body = digits + "0" * (point - count)
    elif 0 < point <= 21:
        body = digits[:point] + "." + digits[point:]
    elif -6 < point <= 0:
        body = "0." + "0" * -point + digits
    else:
        exponent = point - 1
        exp_sign = "+" if exponent >= 0 else "-"
        mantissa = digits if count == 1 else digits[0] + "." + digits[1:]
        body = f"{mantissa}e{exp_sign}{abs(exponent)}"
    return sign + body


def _shortest_digits(value: float) -> tuple[str, int]:
    """Return ``(digits, point)`` with ``value == 0.digits * 10**point``.

    ``digits`` is the shortest round-trip digit string produced by
    :func:`repr`, without leading or trailing zeros.
    """
    mantissa, _, exponent = repr(value).partition("e")
    whole, _, fraction = mantissa.partition(".")
    raw = whole + fraction
    stripped = raw.lstrip("0")
    point = len(whole) + int(exponent or 0) - (len(raw) - len(stripped))
    return stripped.rstrip("0"), point
