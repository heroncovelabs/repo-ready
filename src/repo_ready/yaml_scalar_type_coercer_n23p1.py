"""Strict YAML 1.2 core-schema classification of plain scalar tokens.

Only the core schema's regular expressions are honoured, so a token resolves
to exactly one of five types:

* ``null``    -- ``null``, ``Null``, ``NULL``, ``~`` or the empty plain scalar.
* ``bool``    -- ``true``/``True``/``TRUE`` and ``false``/``False``/``FALSE``.
* ``int``     -- decimal ``[-+]?[0-9]+``, octal ``0o[0-7]+`` or hexadecimal
  ``0x[0-9a-fA-F]+``.  Leading zeros are decimal, not octal (``0755`` is 755).
* ``decimal`` -- core-schema floats (``1.5``, ``.5``, ``1.``, ``1e3``,
  ``-1.2E-3``) and ``.inf``/``.nan`` spellings, returned as :class:`~decimal.Decimal`
  so no precision is lost.
* ``str``     -- anything else, returned unchanged.

Surrounding spaces and tabs are trimmed first, as YAML does for plain scalars.
Tokens spanning several lines are rejected because a plain scalar is a single
line.  All functions are deterministic and use only the standard library.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum

__all__ = [
    "ScalarCoercionError",
    "ScalarType",
    "ClassifiedScalar",
    "classify_scalar",
    "coerce_scalar",
    "coerce_scalar_as",
]


class ScalarType(Enum):
    """The YAML 1.2 core-schema types a plain scalar can resolve to."""

    NULL = "null"
    BOOL = "bool"
    INT = "int"
    DECIMAL = "decimal"
    STR = "str"


class ScalarCoercionError(ValueError):
    """Raised for non-string, multi-line or type-mismatched scalar input."""


@dataclass(frozen=True)
class ClassifiedScalar:
    """A plain scalar token together with its resolved type and value."""

    type: ScalarType
    value: None | bool | int | Decimal | str


ScalarValue = None | bool | int | Decimal | str

_TRIM_CHARS = " \t"

_NULL_TOKENS = frozenset({"", "~", "null", "Null", "NULL"})
_BOOL_TOKENS = {
    "true": True,
    "True": True,
    "TRUE": True,
    "false": False,
    "False": False,
    "FALSE": False,
}

_INT_DECIMAL_RE = re.compile(r"[-+]?[0-9]+")
_INT_OCTAL_RE = re.compile(r"0o[0-7]+")
_INT_HEX_RE = re.compile(r"0x[0-9a-fA-F]+")
_FLOAT_RE = re.compile(
    r"[-+]?(?:\.[0-9]+|[0-9]+(?:\.[0-9]*)?)(?:[eE][-+]?[0-9]+)?"
)
_INF_RE = re.compile(r"[-+]?\.(?:inf|Inf|INF)")
_NAN_RE = re.compile(r"\.(?:nan|NaN|NAN)")


def _normalise(token: object) -> str:
    if not isinstance(token, str):
        raise ScalarCoercionError(
            f"scalar token must be str, not {type(token).__name__}"
        )
    if "\n" in token or "\r" in token:
        raise ScalarCoercionError("plain scalar tokens must be single-line")
    return token.strip(_TRIM_CHARS)


def _parse_int(text: str) -> int | None:
    if _INT_DECIMAL_RE.fullmatch(text):
        return int(text, 10)
    if _INT_OCTAL_RE.fullmatch(text):
        return int(text[2:], 8)
    if _INT_HEX_RE.fullmatch(text):
        return int(text[2:], 16)
    return None


def _parse_decimal(text: str) -> Decimal | None:
    if _INF_RE.fullmatch(text):
        return Decimal("-Infinity") if text.startswith("-") else Decimal("Infinity")
    if _NAN_RE.fullmatch(text):
        return Decimal("NaN")
    if _FLOAT_RE.fullmatch(text):
        return Decimal(text)
    return None


def classify_scalar(token: str) -> ClassifiedScalar:
    """Resolve one plain scalar token to its YAML 1.2 core-schema type and value.

    Raises :class:`ScalarCoercionError` if ``token`` is not a single-line
    ``str``.  Every other string classifies, falling back to ``str``.
    """
    text = _normalise(token)

    if text in _NULL_TOKENS:
        return ClassifiedScalar(ScalarType.NULL, None)
    if text in _BOOL_TOKENS:
        return ClassifiedScalar(ScalarType.BOOL, _BOOL_TOKENS[text])

    integer = _parse_int(text)
    if integer is not None:
        return ClassifiedScalar(ScalarType.INT, integer)

    decimal = _parse_decimal(text)
    if decimal is not None:
        return ClassifiedScalar(ScalarType.DECIMAL, decimal)

    return ClassifiedScalar(ScalarType.STR, text)


def coerce_scalar(token: str) -> ScalarValue:
    """Return the core-schema value of ``token``: None, bool, int, Decimal or str."""
    return classify_scalar(token).value


def coerce_scalar_as(token: str, target: ScalarType) -> ScalarValue:
    """Return ``token`` as ``target``, failing if its resolved type differs.

    The match is on the resolved type, so ``"123"`` is an ``int`` and is
    rejected for ``ScalarType.STR``; only tokens that resolve to a string
    return the trimmed text.  Any mismatch raises :class:`ScalarCoercionError`.
    """
    if not isinstance(target, ScalarType):
        raise ScalarCoercionError(
            f"target must be a ScalarType, not {type(target).__name__}"
        )
    classified = classify_scalar(token)
    if classified.type is not target:
        raise ScalarCoercionError(
            f"token {token!r} is {classified.type.value}, not {target.value}"
        )
    return classified.value
