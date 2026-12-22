"""Serialize JSON-compatible values to canonical JSON (RFC 8785 style).

Output is compact UTF-8 with object keys sorted by UTF-16 code units,
ES6-style number formatting, and minimal string escaping.  NaN and the
infinities, non-string keys, unsupported types, lone surrogates, integers
outside the IEEE-754 safe range and circular references raise
:class:`CanonicalJsonError`.
"""

from __future__ import annotations

import math
from decimal import Decimal
from typing import Any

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


class CanonicalJsonError(ValueError):
    """Raised when a value cannot be canonically serialized."""


def format_number(value: int | float) -> str:
    """Format a finite int or float using ES6 Number-to-string rules."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CanonicalJsonError(f"not a number: {type(value).__name__}")
    if isinstance(value, int):
        if abs(value) > MAX_SAFE_INTEGER:
            raise CanonicalJsonError(f"integer outside safe range: {value}")
        return str(value)
    if math.isnan(value) or math.isinf(value):
        raise CanonicalJsonError(f"non-finite number: {value!r}")
    if value == 0:
        return "0"
    sign = "-" if value < 0 else ""
    _, digit_tuple, exp = Decimal(repr(abs(value))).as_tuple()
    digits = "".join(map(str, digit_tuple)).rstrip("0")
    n = len(digit_tuple) + int(exp)  # type: ignore[arg-type]
    digits = digits.lstrip("0") or "0"
    k = len(digits)
    if k <= n <= 21:
        body = digits + "0" * (n - k)
    elif 0 < n <= 21:
        body = digits[:n] + "." + digits[n:]
    elif -6 < n <= 0:
        body = "0." + "0" * (-n) + digits
    else:
        e = n - 1
        exp_text = ("+" if e >= 0 else "-") + str(abs(e))
        mantissa = digits if k == 1 else digits[0] + "." + digits[1:]
        body = mantissa + "e" + exp_text
    return sign + body


def _quote(text: str) -> str:
    out = ['"']
    for ch in text:
        if ch in _ESCAPES:
            out.append(_ESCAPES[ch])
        elif ch < " ":
            out.append(f"\\u{ord(ch):04x}")
        elif "\ud800" <= ch <= "\udfff":
            raise CanonicalJsonError("string contains a lone surrogate")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def _write(value: Any, active: set[int]) -> str:
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, str):
        return _quote(value)
    if isinstance(value, (int, float)):
        return format_number(value)
    if isinstance(value, (list, tuple, dict)):
        ident = id(value)
        if ident in active:
            raise CanonicalJsonError("circular reference detected")
        active.add(ident)
        try:
            if isinstance(value, dict):
                for key in value:
                    if not isinstance(key, str):
                        raise CanonicalJsonError(
                            f"object key must be str, got {type(key).__name__}"
                        )
                items = []
                for key in sorted(value, key=_utf16_key):
                    items.append(_quote(key) + ":" + _write(value[key], active))
                return "{" + ",".join(items) + "}"
            return "[" + ",".join(_write(v, active) for v in value) + "]"
        finally:
            active.discard(ident)
    raise CanonicalJsonError(f"unsupported type: {type(value).__name__}")


def _utf16_key(key: str) -> bytes:
    try:
        return key.encode("utf-16-be")
    except UnicodeEncodeError as exc:
        raise CanonicalJsonError("string contains a lone surrogate") from exc


def canonical_dumps(value: Any) -> str:
    """Return the canonical JSON text for ``value``."""
    return _write(value, set())


def canonical_dumps_bytes(value: Any) -> bytes:
    """Return the canonical JSON encoded as UTF-8 bytes."""
    return canonical_dumps(value).encode("utf-8")
