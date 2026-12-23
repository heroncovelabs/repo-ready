"""Serialize JSON-compatible values into canonical JSON (RFC 8785 style).

The writer produces one deterministic text for any given value, following the
JSON Canonicalization Scheme (JCS):

* No insignificant whitespace.
* Object members are sorted by the UTF-16 code units of their names, as
  RFC 8785 requires (this differs from code point order only for characters
  outside the Basic Multilingual Plane).
* Strings escape only ``"``, ``\\`` and control characters below U+0020;
  ``\\b``, ``\\t``, ``\\n``, ``\\f`` and ``\\r`` use their short forms and the
  rest use lowercase ``\\u00xx``.  Everything else is emitted as UTF-8.
* Numbers use the ECMAScript ``Number.prototype.toString`` format, so ``1.0``
  becomes ``1``, ``-0.0`` becomes ``0`` and ``1e21`` becomes ``1e+21``.

Accepted inputs are ``None``, ``bool``, ``int``, ``float``, ``str``, ``list``,
``tuple`` and ``dict`` with ``str`` keys.  Anything else raises
:class:`CanonicalJSONError`, as do ``NaN`` and infinities, integers outside the
exactly representable IEEE 754 double range (``abs(n) > 2**53``), strings with
unpaired surrogates, and circular references.

Only the Python standard library is used.
"""

from decimal import Decimal
from typing import Any, List, Set

__all__ = [
    "MAX_SAFE_INTEGER",
    "CanonicalJSONError",
    "canonicalize",
    "canonicalize_bytes",
    "format_number",
    "quote_string",
]

MAX_SAFE_INTEGER = 2**53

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
    """Raised when a value cannot be represented as canonical JSON."""


def quote_string(text: str) -> str:
    """Return ``text`` as a canonical JSON string literal."""
    if not isinstance(text, str):
        raise CanonicalJSONError(f"expected str, got {type(text).__name__}")
    parts: List[str] = ['"']
    for char in text:
        code = ord(char)
        if char in _SHORT_ESCAPES:
            parts.append(_SHORT_ESCAPES[char])
        elif code < 0x20:
            parts.append(f"\\u{code:04x}")
        elif 0xD800 <= code <= 0xDFFF:
            raise CanonicalJSONError(f"unpaired surrogate U+{code:04X} in string")
        else:
            parts.append(char)
    parts.append('"')
    return "".join(parts)


def format_number(value: float) -> str:
    """Return ``value`` formatted like ECMAScript ``Number.prototype.toString``.

    ``bool`` is rejected, as are non-finite floats and integers whose magnitude
    exceeds :data:`MAX_SAFE_INTEGER`.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CanonicalJSONError(f"expected int or float, got {type(value).__name__}")
    if isinstance(value, int):
        if abs(value) > MAX_SAFE_INTEGER:
            raise CanonicalJSONError(
                f"integer {value} is outside the exact double range of +/-2**53"
            )
        return str(value)
    if value != value or value in (float("inf"), float("-inf")):
        raise CanonicalJSONError(f"non-finite number {value!r} is not allowed")
    if value == 0:
        return "0"

    sign = "-" if value < 0 else ""
    # repr() yields the shortest digit string that round-trips, as ECMAScript does.
    _, digit_tuple, exponent = Decimal(repr(abs(value))).as_tuple()
    digits = "".join(map(str, digit_tuple)).rstrip("0")
    exponent += len(digit_tuple) - len(digits)
    k = len(digits)
    n = k + exponent  # value == 0.<digits> * 10**n

    if k <= n <= 21:
        body = digits + "0" * (n - k)
    elif 0 < n <= 21:
        body = f"{digits[:n]}.{digits[n:]}"
    elif -6 < n <= 0:
        body = "0." + "0" * -n + digits
    else:
        power = n - 1
        mantissa = digits if k == 1 else f"{digits[0]}.{digits[1:]}"
        body = f"{mantissa}e{'+' if power > 0 else '-'}{abs(power)}"
    return sign + body


def _sort_key(name: str) -> bytes:
    return name.encode("utf-16-be", "surrogatepass")


def _write(value: Any, out: List[str], active: Set[int]) -> None:
    if value is None:
        out.append("null")
    elif value is True:
        out.append("true")
    elif value is False:
        out.append("false")
    elif isinstance(value, (int, float)):
        out.append(format_number(value))
    elif isinstance(value, str):
        out.append(quote_string(value))
    elif isinstance(value, (list, tuple, dict)):
        marker = id(value)
        if marker in active:
            raise CanonicalJSONError("circular reference detected")
        active.add(marker)
        if isinstance(value, dict):
            for key in value:
                if not isinstance(key, str):
                    raise CanonicalJSONError(
                        f"object keys must be str, got {type(key).__name__}"
                    )
            out.append("{")
            for index, key in enumerate(sorted(value, key=_sort_key)):
                if index:
                    out.append(",")
                out.append(quote_string(key))
                out.append(":")
                _write(value[key], out, active)
            out.append("}")
        else:
            out.append("[")
            for index, item in enumerate(value):
                if index:
                    out.append(",")
                _write(item, out, active)
            out.append("]")
        active.discard(marker)
    else:
        raise CanonicalJSONError(
            f"unsupported type {type(value).__name__} for canonical JSON"
        )


def canonicalize(value: Any) -> str:
    """Return the canonical JSON text for ``value``."""
    out: List[str] = []
    _write(value, out, set())
    return "".join(out)


def canonicalize_bytes(value: Any) -> bytes:
    """Return the canonical JSON text for ``value`` encoded as UTF-8."""
    return canonicalize(value).encode("utf-8")
