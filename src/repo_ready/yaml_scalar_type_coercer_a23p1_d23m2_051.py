"""Classify and coerce plain YAML scalar tokens using the YAML 1.2 core schema.

Resolution rules (YAML 1.2 core schema, section 10.3.2):

* null:    ``""`` (empty plain scalar), ``~``, ``null``, ``Null``, ``NULL``
* bool:    ``true``/``True``/``TRUE``, ``false``/``False``/``FALSE``
* int:     ``[-+]?[0-9]+``, ``0o[0-7]+``, ``0x[0-9a-fA-F]+``
* decimal: ``[-+]?(\\.[0-9]+|[0-9]+(\\.[0-9]*)?)([eE][-+]?[0-9]+)?``,
           ``[-+]?\\.(inf|Inf|INF)``, ``\\.(nan|NaN|NAN)``
* string:  anything else

Tokens are matched exactly: no whitespace stripping and no case folding
beyond the spellings listed above. Floating-point tokens are returned as
``decimal.Decimal`` so no precision is lost.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from typing import Any

__all__ = ["ScalarKind", "CoercedScalar", "classify_scalar", "coerce_scalar"]


class ScalarKind(str, Enum):
    """The core-schema type a plain scalar resolves to."""

    NULL = "null"
    BOOL = "bool"
    INT = "int"
    DECIMAL = "decimal"
    STRING = "string"


@dataclass(frozen=True)
class CoercedScalar:
    """Result of coercing one plain scalar token.

    Attributes:
        kind: The resolved core-schema type.
        value: The Python value: ``None``, ``bool``, ``int``, ``Decimal`` or ``str``.
        raw: The original token, unchanged.
    """

    kind: ScalarKind
    value: Any
    raw: str


_NULL_TOKENS = frozenset({"", "~", "null", "Null", "NULL"})
_TRUE_TOKENS = frozenset({"true", "True", "TRUE"})
_FALSE_TOKENS = frozenset({"false", "False", "FALSE"})

_INT_DEC = re.compile(r"[-+]?[0-9]+")
_INT_OCT = re.compile(r"0o[0-7]+")
_INT_HEX = re.compile(r"0x[0-9a-fA-F]+")
_FLOAT_NUM = re.compile(r"[-+]?(\.[0-9]+|[0-9]+(\.[0-9]*)?)([eE][-+]?[0-9]+)?")
_FLOAT_INF = re.compile(r"([-+]?)\.(inf|Inf|INF)")
_FLOAT_NAN = re.compile(r"\.(nan|NaN|NAN)")


def _check_token(token: object) -> str:
    if not isinstance(token, str):
        raise TypeError(f"scalar token must be str, not {type(token).__name__}")
    return token


def _resolve(token: str) -> CoercedScalar:
    if token in _NULL_TOKENS:
        return CoercedScalar(ScalarKind.NULL, None, token)
    if token in _TRUE_TOKENS:
        return CoercedScalar(ScalarKind.BOOL, True, token)
    if token in _FALSE_TOKENS:
        return CoercedScalar(ScalarKind.BOOL, False, token)
    if _INT_DEC.fullmatch(token):
        return CoercedScalar(ScalarKind.INT, int(token, 10), token)
    if _INT_OCT.fullmatch(token):
        return CoercedScalar(ScalarKind.INT, int(token[2:], 8), token)
    if _INT_HEX.fullmatch(token):
        return CoercedScalar(ScalarKind.INT, int(token[2:], 16), token)
    inf = _FLOAT_INF.fullmatch(token)
    if inf:
        sign = "-" if inf.group(1) == "-" else ""
        return CoercedScalar(ScalarKind.DECIMAL, Decimal(sign + "Infinity"), token)
    if _FLOAT_NAN.fullmatch(token):
        return CoercedScalar(ScalarKind.DECIMAL, Decimal("NaN"), token)
    if _FLOAT_NUM.fullmatch(token):
        return CoercedScalar(ScalarKind.DECIMAL, Decimal(token), token)
    return CoercedScalar(ScalarKind.STRING, token, token)


def coerce_scalar(token: str) -> CoercedScalar:
    """Resolve a plain scalar token to its core-schema kind and value.

    Args:
        token: The plain scalar text. The empty string is a valid token and
            resolves to null.

    Returns:
        A ``CoercedScalar`` with the kind, the typed value and the raw token.

    Raises:
        TypeError: If ``token`` is not a ``str``.
    """
    return _resolve(_check_token(token))


def classify_scalar(token: str) -> ScalarKind:
    """Return only the core-schema kind of a plain scalar token.

    Args:
        token: The plain scalar text.

    Returns:
        The ``ScalarKind`` for the token.

    Raises:
        TypeError: If ``token`` is not a ``str``.
    """
    return _resolve(_check_token(token)).kind
