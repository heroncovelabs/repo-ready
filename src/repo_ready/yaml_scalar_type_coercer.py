"""Classify and coerce plain YAML scalars using the strict YAML 1.2 core schema."""

from __future__ import annotations

import re
from decimal import Decimal
from enum import Enum
from typing import Union

Scalar = Union[None, bool, int, Decimal, str]

_NULL = frozenset({"", "~", "null", "Null", "NULL"})
_TRUE = frozenset({"true", "True", "TRUE"})
_FALSE = frozenset({"false", "False", "FALSE"})
_INT_DEC = re.compile(r"[-+]?[0-9]+")
_INT_OCT = re.compile(r"0o[0-7]+")
_INT_HEX = re.compile(r"0x[0-9a-fA-F]+")
_FLOAT = re.compile(r"[-+]?(?:\.[0-9]+|[0-9]+(?:\.[0-9]*)?)(?:[eE][-+]?[0-9]+)?")
_INF = re.compile(r"[-+]?\.(?:inf|Inf|INF)")
_NAN = frozenset({".nan", ".NaN", ".NAN"})


class ScalarTypeError(ValueError):
    """Raised when the input is not a string token."""


class ScalarKind(str, Enum):
    NULL = "null"
    BOOL = "bool"
    INT = "int"
    DECIMAL = "decimal"
    STRING = "string"


def _require_str(token: object) -> str:
    if not isinstance(token, str):
        raise ScalarTypeError(f"token must be str, got {type(token).__name__}")
    return token


def classify_scalar(token: str) -> ScalarKind:
    """Return the core-schema kind of a plain scalar token (no stripping)."""
    t = _require_str(token)
    if t in _NULL:
        return ScalarKind.NULL
    if t in _TRUE or t in _FALSE:
        return ScalarKind.BOOL
    if _INT_DEC.fullmatch(t) or _INT_OCT.fullmatch(t) or _INT_HEX.fullmatch(t):
        return ScalarKind.INT
    if _FLOAT.fullmatch(t) or _INF.fullmatch(t) or t in _NAN:
        return ScalarKind.DECIMAL
    return ScalarKind.STRING


def coerce_scalar(token: str) -> Scalar:
    """Convert a plain scalar token to None, bool, int, Decimal or str."""
    t = _require_str(token)
    kind = classify_scalar(t)
    if kind is ScalarKind.NULL:
        return None
    if kind is ScalarKind.BOOL:
        return t in _TRUE
    if kind is ScalarKind.INT:
        if _INT_OCT.fullmatch(t):
            return int(t[2:], 8)
        if _INT_HEX.fullmatch(t):
            return int(t[2:], 16)
        return int(t, 10)
    if kind is ScalarKind.DECIMAL:
        if t in _NAN:
            return Decimal("NaN")
        if _INF.fullmatch(t):
            return Decimal("-Infinity" if t.startswith("-") else "Infinity")
        return Decimal(t)
    return t


def coerce_scalars(tokens: list[str]) -> list[Scalar]:
    """Coerce each token in order; any non-str item raises ScalarTypeError."""
    return [coerce_scalar(t) for t in tokens]
