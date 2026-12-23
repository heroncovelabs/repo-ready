"""Classify and coerce plain scalar tokens using the YAML 1.2 core schema.

A plain scalar token is a single line of text as it appears in a YAML document
(for example ``42``, ``0x1F``, ``.inf`` or ``yes``).  :func:`classify` reports
which core-schema type the token resolves to and :func:`coerce` returns the
corresponding Python value:

* ``null``: ``""``, ``~``, ``null``, ``Null`` or ``NULL`` -> ``None``
* ``bool``: ``true``/``True``/``TRUE`` or ``false``/``False``/``FALSE``
* ``int``: ``[-+]?[0-9]+``, ``0o[0-7]+`` or ``0x[0-9a-fA-F]+`` -> ``int``
* ``decimal``: decimal floats such as ``1.5``, ``-0.0``, ``.5``, ``6.02e23``,
  plus ``.inf``/``.nan`` spellings -> :class:`decimal.Decimal`, kept exact
* ``string``: anything else, returned unchanged

Resolution is strict: no locale-dependent parsing, no underscores, no
surrounding whitespace, no YAML 1.1 words such as ``yes``/``on``.  Tokens are
taken literally, so leading or trailing spaces make a token a string.  Inputs
are validated explicitly: non-``str`` values raise :class:`TypeError` and
tokens spanning more than one line raise :class:`ValueError`.
"""

from __future__ import annotations

import re
from decimal import Decimal
from enum import Enum

__all__ = ["ScalarType", "ScalarValue", "classify", "coerce"]


class ScalarType(Enum):
    """The core-schema type a plain scalar token resolves to."""

    NULL = "null"
    BOOL = "bool"
    INT = "int"
    DECIMAL = "decimal"
    STRING = "string"


ScalarValue = None | bool | int | Decimal | str

_NULL_TOKENS = frozenset({"", "~", "null", "Null", "NULL"})
_BOOL_TOKENS = {
    "true": True,
    "True": True,
    "TRUE": True,
    "false": False,
    "False": False,
    "FALSE": False,
}
_INF_TOKENS = frozenset({".inf", ".Inf", ".INF", "+.inf", "+.Inf", "+.INF"})
_NEG_INF_TOKENS = frozenset({"-.inf", "-.Inf", "-.INF"})
_NAN_TOKENS = frozenset({".nan", ".NaN", ".NAN"})

_DEC_INT_RE = re.compile(r"[-+]?[0-9]+")
_OCT_INT_RE = re.compile(r"0o[0-7]+")
_HEX_INT_RE = re.compile(r"0x[0-9a-fA-F]+")
_DECIMAL_RE = re.compile(
    r"[-+]?(?:\.[0-9]+|[0-9]+(?:\.[0-9]*)?)(?:[eE][-+]?[0-9]+)?"
)


def _validate(token: object) -> str:
    """Return ``token`` if it is a single-line ``str``; otherwise raise."""
    if not isinstance(token, str):
        raise TypeError(
            f"scalar token must be str, not {type(token).__name__}"
        )
    if "\n" in token or "\r" in token:
        raise ValueError("scalar token must be a single line")
    return token


def _parse_int(token: str) -> int | None:
    """Return the integer value of ``token`` under the core schema, or None."""
    if _DEC_INT_RE.fullmatch(token):
        return int(token, 10)
    if _OCT_INT_RE.fullmatch(token):
        return int(token[2:], 8)
    if _HEX_INT_RE.fullmatch(token):
        return int(token[2:], 16)
    return None


def _parse(token: str) -> tuple[ScalarType, ScalarValue]:
    """Resolve a validated token to its core-schema type and value."""
    if token in _NULL_TOKENS:
        return ScalarType.NULL, None
    if token in _BOOL_TOKENS:
        return ScalarType.BOOL, _BOOL_TOKENS[token]

    integer = _parse_int(token)
    if integer is not None:
        return ScalarType.INT, integer

    if token in _INF_TOKENS:
        return ScalarType.DECIMAL, Decimal("Infinity")
    if token in _NEG_INF_TOKENS:
        return ScalarType.DECIMAL, Decimal("-Infinity")
    if token in _NAN_TOKENS:
        return ScalarType.DECIMAL, Decimal("NaN")
    if _DECIMAL_RE.fullmatch(token):
        # Decimal(str) is exact and independent of the thread's context.
        return ScalarType.DECIMAL, Decimal(token)

    return ScalarType.STRING, token


def classify(token: str) -> ScalarType:
    """Return the YAML 1.2 core-schema type of a plain scalar ``token``.

    Raises:
        TypeError: if ``token`` is not a ``str``.
        ValueError: if ``token`` spans more than one line.
    """
    return _parse(_validate(token))[0]


def coerce(token: str) -> ScalarValue:
    """Return the Python value of a plain scalar ``token``.

    The result is ``None``, a ``bool``, an ``int``, a :class:`~decimal.Decimal`
    or the original ``str``.  Calling it twice with the same token returns an
    equal value.

    Raises:
        TypeError: if ``token`` is not a ``str``.
        ValueError: if ``token`` spans more than one line.
    """
    return _parse(_validate(token))[1]
