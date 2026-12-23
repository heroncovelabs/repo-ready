"""Serialize JSON-compatible values into canonical UTF-8 JSON (RFC 8785 style).

The output follows the JSON Canonicalization Scheme (JCS):

* No insignificant whitespace.
* Object members are sorted by their names compared as sequences of UTF-16
  code units.
* Strings escape only ``"``, ``\\`` and control characters below U+0020;
  ``\\b``, ``\\t``, ``\\n``, ``\\f`` and ``\\r`` use their short forms and the
  rest use lowercase ``\\u00xx``.  All other characters are written verbatim.
* Numbers use the ECMAScript ``Number.prototype.toString`` format, so ``1.0``
  becomes ``1``, ``-0.0`` becomes ``0`` and ``1e21`` becomes ``1e+21``.

Accepted inputs are ``None``, ``bool``, ``int``, ``float``, ``str``, ``list``,
``tuple`` and ``dict`` with ``str`` keys.  Invalid input is rejected
explicitly rather than coerced:

* ``TypeError`` for unsupported types and non-string object keys.
* ``ValueError`` for ``NaN`` and infinities, integers whose magnitude exceeds
  ``2**53`` (they cannot be represented exactly as IEEE 754 doubles), strings
  containing lone surrogates, and reference cycles.

Every error message names the offending location as a JSONPath-like string
such as ``$.items[2]``.  Only the Python standard library is used.
"""

import math
from typing import Any, Union

__all__ = ["MAX_SAFE_INTEGER", "canonical_dumps", "canonicalize"]

MAX_SAFE_INTEGER = 2**53

JSONValue = Union[None, bool, int, float, str, list, tuple, dict]

_SHORT_ESCAPES = {
    '"': '\\"',
    "\\": "\\\\",
    "\b": "\\b",
    "\t": "\\t",
    "\n": "\\n",
    "\f": "\\f",
    "\r": "\\r",
}


def canonicalize(value: JSONValue) -> bytes:
    """Return the canonical JSON encoding of ``value`` as UTF-8 bytes."""
    return canonical_dumps(value).encode("utf-8")


def canonical_dumps(value: JSONValue) -> str:
    """Return the canonical JSON encoding of ``value`` as a ``str``."""
    parts: list[str] = []
    _write(value, "$", parts, set())
    return "".join(parts)


def _write(value: Any, path: str, parts: list[str], active: set[int]) -> None:
    if value is None:
        parts.append("null")
    elif value is True:
        parts.append("true")
    elif value is False:
        parts.append("false")
    elif isinstance(value, str):
        parts.append(_format_string(value, path))
    elif isinstance(value, int):
        parts.append(_format_int(value, path))
    elif isinstance(value, float):
        parts.append(_format_float(value, path))
    elif isinstance(value, (list, tuple)):
        _enter(value, path, active)
        parts.append("[")
        for index, item in enumerate(value):
            if index:
                parts.append(",")
            _write(item, f"{path}[{index}]", parts, active)
        parts.append("]")
        active.discard(id(value))
    elif isinstance(value, dict):
        _enter(value, path, active)
        for key in value:
            if not isinstance(key, str):
                raise TypeError(
                    f"object key at {path} must be str, got {type(key).__name__}"
                )
            _check_surrogates(key, f"{path} (key {key!r})")
        parts.append("{")
        for index, key in enumerate(sorted(value, key=_utf16_sort_key)):
            if index:
                parts.append(",")
            parts.append(_format_string(key, path))
            parts.append(":")
            _write(value[key], f"{path}[{key!r}]", parts, active)
        parts.append("}")
        active.discard(id(value))
    else:
        raise TypeError(
            f"value at {path} of type {type(value).__name__} is not JSON-compatible"
        )


def _enter(container: Any, path: str, active: set[int]) -> None:
    marker = id(container)
    if marker in active:
        raise ValueError(f"reference cycle detected at {path}")
    active.add(marker)


def _utf16_sort_key(key: str) -> bytes:
    # Big-endian UTF-16 bytes compare exactly like UTF-16 code unit sequences.
    return key.encode("utf-16-be")


def _check_surrogates(text: str, path: str) -> None:
    for char in text:
        if "\ud800" <= char <= "\udfff":
            raise ValueError(
                f"string at {path} contains lone surrogate U+{ord(char):04X}"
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


def _format_int(number: int, path: str) -> str:
    if abs(number) > MAX_SAFE_INTEGER:
        raise ValueError(
            f"integer at {path} exceeds the exactly representable range "
            f"of +/-{MAX_SAFE_INTEGER}"
        )
    return str(int(number))


def _format_float(number: float, path: str) -> str:
    if math.isnan(number) or math.isinf(number):
        raise ValueError(f"non-finite number {number!r} at {path} is not allowed")
    if number == 0:
        return "0"
    sign = "-" if number < 0 else ""
    digits, point = _shortest_digits(abs(number))
    # The value equals 0.<digits> * 10**point (ECMAScript's k digits and n).
    count = len(digits)
    if count <= point <= 21:
        body = digits + "0" * (point - count)
    elif 0 < point <= 21:
        body = f"{digits[:point]}.{digits[point:]}"
    elif -6 < point <= 0:
        body = "0." + "0" * -point + digits
    else:
        exponent = point - 1
        exp_sign = "+" if exponent >= 0 else "-"
        mantissa = digits if count == 1 else f"{digits[0]}.{digits[1:]}"
        body = f"{mantissa}e{exp_sign}{abs(exponent)}"
    return sign + body


def _shortest_digits(number: float) -> tuple[str, int]:
    """Split a positive finite float into significant digits and point position.

    ``repr`` yields the shortest decimal string that round-trips, which is the
    digit sequence ECMAScript requires.
    """
    mantissa, _, exponent = repr(number).partition("e")
    whole, _, fraction = mantissa.partition(".")
    all_digits = whole + fraction
    stripped = all_digits.lstrip("0")
    leading_zeros = len(all_digits) - len(stripped)
    point = len(whole) + int(exponent or 0) - leading_zeros
    return stripped.rstrip("0"), point
