"""Deterministic canonical JSON writer (JCS style, RFC 8785 rules).

:func:`canonical_dumps` turns a JSON-compatible value into a single text with
no insignificant whitespace, so equal data always yields identical output:

* object members are sorted by their UTF-16 code units;
* strings escape only ``"``, ``\\``, and control characters below U+0020
  (``\\b``, ``\\f``, ``\\n``, ``\\r``, ``\\t`` or ``\\u00xx``); everything else
  is written literally;
* ``True``/``False``/``None`` become ``true``/``false``/``null``;
* integers are written as plain decimal digits;
* finite floats use the ECMAScript ``Number.prototype.toString`` form, built
  from the shortest round-trip digits; ``-0.0`` is written as ``0``.

Invalid input is rejected instead of being coerced:

* ``NaN``, ``Infinity`` and ``-Infinity`` raise :class:`CanonicalJSONError`;
* strings holding lone surrogates, non-string object keys, circular
  references and nesting deeper than ``max_depth`` raise
  :class:`CanonicalJSONError`;
* values outside the JSON data model (for example ``set`` or ``bytes``) raise
  :class:`TypeError`.

Supported containers are ``dict`` (string keys only), ``list`` and ``tuple``.
Subclasses of ``str``, ``int``, ``float``, ``list``, ``tuple`` and ``dict`` are
accepted.
"""

from __future__ import annotations

import math
from decimal import Decimal
from typing import Any

__all__ = ["CanonicalJSONError", "canonical_dumps", "canonical_dumps_bytes"]

DEFAULT_MAX_DEPTH = 512

_ESCAPES = {
    '"': '\\"',
    "\\": "\\\\",
    "\b": "\\b",
    "\f": "\\f",
    "\n": "\\n",
    "\r": "\\r",
    "\t": "\\t",
}


class CanonicalJSONError(ValueError):
    """Raised when a value is well-typed but cannot be written canonically."""


def canonical_dumps(value: Any, *, max_depth: int = DEFAULT_MAX_DEPTH) -> str:
    """Return the canonical JSON text for ``value``.

    ``max_depth`` limits how deeply containers may nest; a container at depth
    ``max_depth + 1`` raises :class:`CanonicalJSONError`.
    """
    if isinstance(max_depth, bool) or not isinstance(max_depth, int):
        raise TypeError("max_depth must be an int")
    if max_depth < 0:
        raise ValueError("max_depth must be non-negative")
    parts: list[str] = []
    _write(value, 0, max_depth, set(), parts)
    return "".join(parts)


def canonical_dumps_bytes(value: Any, *, max_depth: int = DEFAULT_MAX_DEPTH) -> bytes:
    """Return the canonical JSON for ``value`` encoded as UTF-8 bytes."""
    return canonical_dumps(value, max_depth=max_depth).encode("utf-8")


def _write(
    value: Any,
    depth: int,
    max_depth: int,
    active: set[int],
    parts: list[str],
) -> None:
    if value is None:
        parts.append("null")
    elif isinstance(value, bool):
        parts.append("true" if value else "false")
    elif isinstance(value, str):
        parts.append(_string(value))
    elif isinstance(value, int):
        parts.append(str(int(value)))
    elif isinstance(value, float):
        parts.append(_number(value))
    elif isinstance(value, (list, tuple, dict)):
        _write_container(value, depth, max_depth, active, parts)
    else:
        raise TypeError(f"unsupported type for canonical JSON: {type(value).__name__}")


def _write_container(
    value: list[Any] | tuple[Any, ...] | dict[Any, Any],
    depth: int,
    max_depth: int,
    active: set[int],
    parts: list[str],
) -> None:
    if depth + 1 > max_depth:
        raise CanonicalJSONError(f"nesting depth exceeds max_depth={max_depth}")
    marker = id(value)
    if marker in active:
        raise CanonicalJSONError("circular reference cannot be serialised")
    active.add(marker)
    try:
        if isinstance(value, dict):
            for key in value:
                if not isinstance(key, str):
                    raise TypeError(
                        f"object keys must be str, not {type(key).__name__}"
                    )
                _check_text(key)
            parts.append("{")
            keys = sorted(value, key=_utf16_sort_key)
            for index, key in enumerate(keys):
                if index:
                    parts.append(",")
                parts.append(_string(key))
                parts.append(":")
                _write(value[key], depth + 1, max_depth, active, parts)
            parts.append("}")
        else:
            parts.append("[")
            for index, item in enumerate(value):
                if index:
                    parts.append(",")
                _write(item, depth + 1, max_depth, active, parts)
            parts.append("]")
    finally:
        active.discard(marker)


def _check_text(text: str) -> None:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise CanonicalJSONError(
            "string contains a lone surrogate and is not valid Unicode"
        ) from exc


def _utf16_sort_key(text: str) -> bytes:
    # Big-endian UTF-16 bytes compare in code-unit order, as RFC 8785 requires.
    return text.encode("utf-16-be")


def _string(text: str) -> str:
    _check_text(text)
    out = ['"']
    for char in text:
        escaped = _ESCAPES.get(char)
        if escaped is not None:
            out.append(escaped)
        elif ord(char) < 0x20:
            out.append(f"\\u{ord(char):04x}")
        else:
            out.append(char)
    out.append('"')
    return "".join(out)


def _number(value: float) -> str:
    if math.isnan(value) or math.isinf(value):
        raise CanonicalJSONError(f"non-finite number {value!r} is not allowed")
    if value == 0:
        return "0"
    sign = "-" if value < 0 else ""
    _, digit_tuple, exponent = Decimal(repr(abs(value))).as_tuple()
    all_digits = "".join(str(d) for d in digit_tuple)
    # ``point`` is the position of the decimal point relative to the digits.
    point = len(all_digits) + int(exponent)
    digits = all_digits.rstrip("0")
    count = len(digits)
    if count <= point <= 21:
        body = digits + "0" * (point - count)
    elif 0 < point <= 21:
        body = digits[:point] + "." + digits[point:]
    elif -6 < point <= 0:
        body = "0." + "0" * (-point) + digits
    else:
        exp = point - 1
        mantissa = digits[0] + ("." + digits[1:] if count > 1 else "")
        body = f"{mantissa}e{'+' if exp >= 0 else '-'}{abs(exp)}"
    return sign + body
