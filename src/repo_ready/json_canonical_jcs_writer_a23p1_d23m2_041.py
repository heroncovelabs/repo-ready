"""Serialize JSON-compatible values as canonical JSON (RFC 8785, JCS).

The output is deterministic: equal inputs always produce byte-identical
UTF-8 text, independent of dict insertion order.

Rules
-----
* Objects are ``dict`` instances with ``str`` keys.  Members are sorted by
  the UTF-16 code units of their names, as RFC 8785 requires.
* Arrays are ``list`` or ``tuple`` instances.
* Strings are emitted with the minimal JSON escaping: ``\\"``, ``\\\\``,
  ``\\b``, ``\\f``, ``\\n``, ``\\r``, ``\\t`` and lowercase ``\\u00xx`` for
  the remaining control characters.  Everything else, including non-ASCII
  text, is written literally.  Strings holding lone surrogates cannot be
  encoded as UTF-8 and are rejected.
* Numbers follow the ECMAScript ``Number.prototype.toString`` format, so
  ``1.0`` becomes ``1``, ``-0.0`` becomes ``0`` and ``1e21`` becomes
  ``1e+21``.  ``NaN`` and infinities are rejected.  Integers outside the
  IEEE 754 safe range (``|n| > 2**53 - 1``) are rejected because they cannot
  be represented exactly as a JSON number by JCS consumers.
* ``True``, ``False`` and ``None`` become ``true``, ``false`` and ``null``.
* No insignificant whitespace is emitted.

Unsupported types raise :class:`TypeError`; unsupported values (non-finite
floats, unsafe integers, lone surrogates, circular references) raise
:class:`ValueError`.

Only the Python standard library is used.
"""

import math
from collections.abc import Callable
from decimal import Decimal
from typing import Any

__all__ = ["MAX_SAFE_INTEGER", "canonicalize", "canonicalize_text"]

MAX_SAFE_INTEGER = 2**53 - 1

_ESCAPES = {
    '"': '\\"',
    "\\": "\\\\",
    "\b": "\\b",
    "\f": "\\f",
    "\n": "\\n",
    "\r": "\\r",
    "\t": "\\t",
}


def canonicalize(value: Any) -> bytes:
    """Return the canonical JSON encoding of ``value`` as UTF-8 bytes."""
    return canonicalize_text(value).encode("utf-8")


def canonicalize_text(value: Any) -> str:
    """Return the canonical JSON encoding of ``value`` as a string."""
    parts: list[str] = []
    _write(value, parts, set())
    return "".join(parts)


def _write(value: Any, parts: list[str], active: set[int]) -> None:
    if value is None:
        parts.append("null")
    elif value is True:
        parts.append("true")
    elif value is False:
        parts.append("false")
    elif isinstance(value, str):
        parts.append(_format_string(value))
    elif isinstance(value, int):
        parts.append(_format_int(value))
    elif isinstance(value, float):
        parts.append(_format_float(value))
    elif isinstance(value, dict):
        _write_container(value, parts, active, _write_object)
    elif isinstance(value, (list, tuple)):
        _write_container(value, parts, active, _write_array)
    else:
        raise TypeError(f"unsupported type for canonical JSON: {type(value).__name__}")


def _write_container(
    value: Any,
    parts: list[str],
    active: set[int],
    writer: Callable[[Any, list[str], set[int]], None],
) -> None:
    marker = id(value)
    if marker in active:
        raise ValueError("circular reference detected")
    active.add(marker)
    writer(value, parts, active)
    active.remove(marker)


def _write_object(value: dict[Any, Any], parts: list[str], active: set[int]) -> None:
    for key in value:
        if not isinstance(key, str):
            raise TypeError(f"object keys must be str, not {type(key).__name__}")
    parts.append("{")
    for index, key in enumerate(sorted(value, key=_utf16_sort_key)):
        if index:
            parts.append(",")
        parts.append(_format_string(key))
        parts.append(":")
        _write(value[key], parts, active)
    parts.append("}")


def _write_array(value: list[Any] | tuple[Any, ...], parts: list[str], active: set[int]) -> None:
    parts.append("[")
    for index, item in enumerate(value):
        if index:
            parts.append(",")
        _write(item, parts, active)
    parts.append("]")


def _utf16_sort_key(key: str) -> bytes:
    # Big-endian UTF-16 bytes compare in the same order as UTF-16 code units.
    return key.encode("utf-16-be", "surrogatepass")


def _format_string(text: str) -> str:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"string contains a lone surrogate: {text!r}") from exc
    out = ['"']
    for char in text:
        escaped = _ESCAPES.get(char)
        if escaped is not None:
            out.append(escaped)
        elif char < " ":
            out.append(f"\\u{ord(char):04x}")
        else:
            out.append(char)
    out.append('"')
    return "".join(out)


def _format_int(number: int) -> str:
    if abs(number) > MAX_SAFE_INTEGER:
        raise ValueError(f"integer {number} is outside the IEEE 754 safe range")
    return str(int(number))


def _format_float(number: float) -> str:
    """Format a finite float like ECMAScript ``Number.prototype.toString``."""
    if not math.isfinite(number):
        raise ValueError(f"non-finite number is not valid JSON: {number!r}")
    if number == 0:
        return "0"
    sign = "-" if number < 0 else ""
    # repr() yields the shortest digit string that round-trips.
    _, digit_tuple, exponent = Decimal(repr(abs(number))).as_tuple()
    digits = "".join(map(str, digit_tuple)).rstrip("0")
    k = len(digits)
    # Finite decimals always carry an int exponent; value == 0.digits * 10**n.
    n = int(exponent) + len(digit_tuple)
    if k <= n <= 21:
        body = digits + "0" * (n - k)
    elif 0 < n <= 21:
        body = digits[:n] + "." + digits[n:]
    elif -6 < n <= 0:
        body = "0." + "0" * -n + digits
    else:
        mantissa = digits if k == 1 else digits[0] + "." + digits[1:]
        e = n - 1
        body = f"{mantissa}e{'+' if e >= 0 else '-'}{abs(e)}"
    return sign + body
