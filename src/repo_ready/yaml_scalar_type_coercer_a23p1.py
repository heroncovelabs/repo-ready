"""Classify and coerce YAML plain scalars with the YAML 1.2 core schema.

A token is the exact text of a *plain* (unquoted, untagged) scalar, after the
YAML parser has removed indentation, comments and line folding.  Nothing is
stripped here, so a token with surrounding whitespace is a string.

Resolution (YAML 1.2.2, section 10.3.2), matched against the whole token:

===========  ==============================================================
kind         accepted forms
===========  ==============================================================
``null``     empty, ``~``, ``null``, ``Null``, ``NULL``
``bool``     ``true``, ``True``, ``TRUE``, ``false``, ``False``, ``FALSE``
``int``      ``[-+]?[0-9]+``, ``0o[0-7]+``, ``0x[0-9a-fA-F]+``
``decimal``  ``[-+]?(\\.[0-9]+|[0-9]+(\\.[0-9]*)?)([eE][-+]?[0-9]+)?``,
             ``[-+]?.inf`` and ``.nan`` (in lower, title or upper case;
             ``.NaN`` for title case)
``string``   everything else
===========  ==============================================================

YAML 1.1 spellings such as ``yes``, ``on``, ``1_000``, ``0b1`` or ``1:30``
are strings, and a leading zero does not mean octal (``010`` is ten).  Core
schema floats are returned as :class:`decimal.Decimal`, so no binary rounding
takes place.

Only the Python standard library is used; results are fully deterministic.
"""

import re
from decimal import Decimal, InvalidOperation, localcontext

__all__ = ["classify_scalar", "coerce_scalar"]

_NULLS = frozenset({"", "~", "null", "Null", "NULL"})
_TRUES = frozenset({"true", "True", "TRUE"})
_FALSES = frozenset({"false", "False", "FALSE"})

# ``[0-9]`` rather than ``\d``: non-ASCII digits are not YAML numbers.
_DECIMAL_INT = re.compile(r"[-+]?[0-9]+")
_OCTAL_INT = re.compile(r"0o[0-7]+")
_HEX_INT = re.compile(r"0x[0-9a-fA-F]+")
_FINITE = re.compile(r"[-+]?(?:\.[0-9]+|[0-9]+(?:\.[0-9]*)?)(?:[eE][-+]?[0-9]+)?")
_INFINITY = re.compile(r"[-+]?\.(?:inf|Inf|INF)")
_NAN = re.compile(r"\.(?:nan|NaN|NAN)")


def classify_scalar(token: str) -> str:
    """Return the core schema kind of the plain scalar ``token``.

    The result is ``"null"``, ``"bool"``, ``"int"``, ``"decimal"`` or
    ``"string"``.  Only the syntax is examined, so a number too large for
    :func:`coerce_scalar` to convert is still classified as a number.

    Raises ``TypeError`` when ``token`` is not a ``str``.
    """
    if not isinstance(token, str):
        raise TypeError(f"token must be a str, got {type(token).__name__}")
    if token in _NULLS:
        return "null"
    if token in _TRUES or token in _FALSES:
        return "bool"
    if any(pattern.fullmatch(token) for pattern in (_DECIMAL_INT, _OCTAL_INT, _HEX_INT)):
        return "int"
    if any(pattern.fullmatch(token) for pattern in (_FINITE, _INFINITY, _NAN)):
        return "decimal"
    return "string"


def coerce_scalar(token: str) -> None | bool | int | Decimal | str:
    """Return the Python value of the plain scalar ``token``.

    Strings are returned unchanged.  The sign of negative zero and the written
    precision of a decimal (``1.50``) are preserved.

    Raises ``TypeError`` when ``token`` is not a ``str``, and ``ValueError``
    when a number cannot be converted: a base 10 integer longer than the
    interpreter's limit (:func:`sys.get_int_max_str_digits`), or an exponent
    outside the range of :class:`~decimal.Decimal`.  Such a token is never
    silently turned into a string, infinity or NaN.
    """
    kind = classify_scalar(token)
    if kind == "null":
        return None
    if kind == "bool":
        return token in _TRUES
    if kind == "int":
        if token.startswith("0o"):
            return int(token[2:], 8)
        if token.startswith("0x"):
            return int(token[2:], 16)
        return int(token, 10)
    if kind == "decimal":
        if _NAN.fullmatch(token):
            return Decimal("NaN")
        if _INFINITY.fullmatch(token):
            return Decimal("-Infinity" if token.startswith("-") else "Infinity")
        # The caller's decimal context must not turn a failure into NaN.
        with localcontext() as context:
            context.traps[InvalidOperation] = True
            try:
                return Decimal(token)
            except InvalidOperation:
                raise ValueError("decimal exponent out of range") from None
    return token
