"""Classify and coerce plain YAML scalar tokens using the YAML 1.2 core schema.

A plain scalar token is classified into exactly one of five kinds, tested in
this order (the first match wins):

* ``null``    -- ``null``, ``Null``, ``NULL``, ``~`` or the empty token;
* ``bool``    -- ``true``/``True``/``TRUE`` or ``false``/``False``/``FALSE``;
* ``int``     -- decimal ``[-+]?[0-9]+``, octal ``0o[0-7]+`` or hexadecimal
  ``0x[0-9a-fA-F]+`` (the prefixed forms take no sign);
* ``decimal`` -- core-schema floats, including ``.inf``/``.nan`` spellings,
  returned as :class:`decimal.Decimal` so no precision is lost;
* ``string``  -- anything else, returned unchanged.

Tokens are matched verbatim: no whitespace is stripped, and matching is exact
ASCII, so ``" true"`` or ``"1_000"`` are strings.  Tokens are single-line by
definition, so embedded line breaks are rejected.  Coercion is deterministic
and pure: the same token always yields the same result.
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Union

__all__ = [
    "InvalidScalarError",
    "ScalarKind",
    "ScalarValue",
    "TypedScalar",
    "classify_scalar",
    "coerce_scalar",
]


class ScalarKind(enum.Enum):
    """The YAML 1.2 core-schema kind of a plain scalar token."""

    NULL = "null"
    BOOL = "bool"
    INT = "int"
    DECIMAL = "decimal"
    STRING = "string"


ScalarValue = Union[None, bool, int, Decimal, str]


class InvalidScalarError(ValueError):
    """Raised when a token cannot be a single-line plain scalar."""


@dataclass(frozen=True)
class TypedScalar:
    """A coerced scalar: the :class:`ScalarKind` and the Python value."""

    kind: ScalarKind
    value: ScalarValue


_NULL_TOKENS = frozenset({"", "~", "null", "Null", "NULL"})
_TRUE_TOKENS = frozenset({"true", "True", "TRUE"})
_FALSE_TOKENS = frozenset({"false", "False", "FALSE"})

_DECIMAL_INT_RE = re.compile(r"[-+]?[0-9]+")
_OCTAL_INT_RE = re.compile(r"0o([0-7]+)")
_HEX_INT_RE = re.compile(r"0x([0-9a-fA-F]+)")
_FLOAT_RE = re.compile(r"[-+]?(?:\.[0-9]+|[0-9]+(?:\.[0-9]*)?)(?:[eE][-+]?[0-9]+)?")
_INFINITY_RE = re.compile(r"([-+]?)\.(?:inf|Inf|INF)")
_NAN_RE = re.compile(r"\.(?:nan|NaN|NAN)")

_LINE_BREAKS = ("\n", "\r", "\x85", "\u2028", "\u2029")


def _check_token(token: object) -> str:
    """Return ``token`` if it is a single-line ``str``; raise otherwise."""
    if not isinstance(token, str):
        raise TypeError(f"scalar token must be str, not {type(token).__name__}")
    if any(brk in token for brk in _LINE_BREAKS):
        raise InvalidScalarError("scalar token must not contain line breaks")
    return token


def _parse_int(token: str) -> int:
    """Parse a core-schema int token; oversized digit runs are rejected."""
    octal = _OCTAL_INT_RE.fullmatch(token)
    if octal is not None:
        return int(octal.group(1), 8)
    hexadecimal = _HEX_INT_RE.fullmatch(token)
    if hexadecimal is not None:
        return int(hexadecimal.group(1), 16)
    try:
        return int(token, 10)
    except ValueError as exc:  # exceeds the interpreter's int digit limit
        raise InvalidScalarError(f"integer token is too large: {exc}") from None


def _is_int(token: str) -> bool:
    return (
        _DECIMAL_INT_RE.fullmatch(token) is not None
        or _OCTAL_INT_RE.fullmatch(token) is not None
        or _HEX_INT_RE.fullmatch(token) is not None
    )


def _is_decimal(token: str) -> bool:
    return (
        _FLOAT_RE.fullmatch(token) is not None
        or _INFINITY_RE.fullmatch(token) is not None
        or _NAN_RE.fullmatch(token) is not None
    )


def _parse_decimal(token: str) -> Decimal:
    infinity = _INFINITY_RE.fullmatch(token)
    if infinity is not None:
        return Decimal("-Infinity") if infinity.group(1) == "-" else Decimal("Infinity")
    if _NAN_RE.fullmatch(token) is not None:
        return Decimal("NaN")
    return Decimal(token)


def classify_scalar(token: str) -> ScalarKind:
    """Return the YAML 1.2 core-schema kind of a plain scalar ``token``.

    Raises :class:`TypeError` if ``token`` is not a ``str`` and
    :class:`InvalidScalarError` if it contains a line break.
    """
    text = _check_token(token)
    if text in _NULL_TOKENS:
        return ScalarKind.NULL
    if text in _TRUE_TOKENS or text in _FALSE_TOKENS:
        return ScalarKind.BOOL
    if _is_int(text):
        return ScalarKind.INT
    if _is_decimal(text):
        return ScalarKind.DECIMAL
    return ScalarKind.STRING


def coerce_scalar(token: str) -> TypedScalar:
    """Classify ``token`` and return it as a :class:`TypedScalar`.

    Null tokens yield ``None``, booleans ``True``/``False``, integers an
    :class:`int`, floats a :class:`~decimal.Decimal` and everything else the
    original string.  Raises :class:`TypeError` for non-``str`` input and
    :class:`InvalidScalarError` for line breaks or integers too large to parse.
    """
    text = _check_token(token)
    kind = classify_scalar(text)
    value: ScalarValue
    if kind is ScalarKind.NULL:
        value = None
    elif kind is ScalarKind.BOOL:
        value = text in _TRUE_TOKENS
    elif kind is ScalarKind.INT:
        value = _parse_int(text)
    elif kind is ScalarKind.DECIMAL:
        value = _parse_decimal(text)
    else:
        value = text
    return TypedScalar(kind=kind, value=value)
