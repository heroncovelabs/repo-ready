"""Validate spend ceilings attached to automated task dispatches.

Every automated dispatch, whether for a public repo or a private repo job and
whether or not it is Graded, carries a spend ceiling.  The ceiling travels as
a JSON number, and many JSON consumers decode numbers as IEEE-754 doubles, so
a ceiling is only accepted when it is:

* a finite, strictly positive decimal (no ``NaN``, ``Infinity`` or sign
  tricks such as ``+1``);
* expressed with at most ``max_places`` fractional digits once trailing zeros
  are removed;
* small enough that its count of minor units (``amount * 10**max_places``)
  stays within :data:`MAX_SAFE_JSON_INTEGER`; and
* exactly recoverable after a round trip through a double, so every consumer
  reads back the very same amount.

:func:`validate_spend_ceiling` checks a single value and
:func:`load_spend_ceiling` checks the ceiling field of a JSON dispatch
document.  Both raise :class:`SpendCeilingError` for any invalid input.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from decimal import Decimal
from typing import NoReturn, Union

MAX_SAFE_JSON_INTEGER = 2**53 - 1
DEFAULT_MAX_PLACES = 2
MAX_SUPPORTED_PLACES = 8
DEFAULT_KEY = "spend_ceiling"

_MAX_SAFE_DIGITS = len(str(MAX_SAFE_JSON_INTEGER))
_JSON_NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")

CeilingInput = Union[str, int, float, Decimal]


class SpendCeilingError(ValueError):
    """Raised when a spend ceiling or dispatch document is invalid."""


@dataclass(frozen=True)
class SpendCeiling:
    """A validated spend ceiling.

    ``amount`` is canonical: trailing fractional zeros are removed, so equal
    ceilings compare and serialize identically.  ``minor_units`` is the
    amount scaled by ``10**places``.
    """

    amount: Decimal
    minor_units: int
    places: int

    def to_json(self) -> str:
        """Return the ceiling as a plain JSON number without an exponent."""
        return format(self.amount, "f")


def validate_spend_ceiling(
    value: CeilingInput,
    *,
    max_places: int = DEFAULT_MAX_PLACES,
    maximum: CeilingInput | None = None,
) -> SpendCeiling:
    """Validate ``value`` and return it as a :class:`SpendCeiling`.

    Strings must follow the JSON number grammar exactly (no whitespace,
    leading ``+`` or leading zeros).  Floats are read through their shortest
    ``repr``.  Booleans and any other types are rejected.  When ``maximum``
    is given it is validated the same way and ``value`` must not exceed it.
    """
    places = _check_places(max_places)
    ceiling = _validate(value, places, "spend ceiling")
    if maximum is not None:
        limit = _validate(maximum, places, "maximum")
        if ceiling.amount > limit.amount:
            raise SpendCeilingError(
                f"spend ceiling {ceiling.to_json()} exceeds maximum {limit.to_json()}"
            )
    return ceiling


def load_spend_ceiling(
    document: str,
    *,
    key: str = DEFAULT_KEY,
    max_places: int = DEFAULT_MAX_PLACES,
    maximum: CeilingInput | None = None,
) -> SpendCeiling:
    """Parse a JSON dispatch object and validate its ``key`` field.

    Fractional numbers are decoded as exact decimals so no precision is lost
    before validation.  ``NaN``/``Infinity`` literals, duplicate keys,
    non-object documents and a missing or non-numeric field are rejected.
    """
    if not isinstance(document, str):
        raise SpendCeilingError(
            f"dispatch document must be a string, got {type(document).__name__}"
        )
    try:
        payload = json.loads(
            document,
            parse_float=Decimal,
            parse_constant=_reject_constant,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except SpendCeilingError:
        raise
    except (ValueError, ArithmeticError) as exc:
        raise SpendCeilingError(f"dispatch document is not valid JSON: {exc}") from None
    if not isinstance(payload, dict):
        raise SpendCeilingError("dispatch document must be a JSON object")
    if key not in payload:
        raise SpendCeilingError(f"dispatch document has no {key!r} field")
    value = payload[key]
    if isinstance(value, bool) or not isinstance(value, (int, Decimal)):
        raise SpendCeilingError(f"{key!r} must be a JSON number")
    return validate_spend_ceiling(value, max_places=max_places, maximum=maximum)


def _check_places(max_places: int) -> int:
    if isinstance(max_places, bool) or not isinstance(max_places, int):
        raise SpendCeilingError("max_places must be an integer")
    if not 0 <= max_places <= MAX_SUPPORTED_PLACES:
        raise SpendCeilingError(
            f"max_places must be between 0 and {MAX_SUPPORTED_PLACES}, got {max_places}"
        )
    return max_places


def _to_decimal(value: CeilingInput, label: str) -> Decimal:
    if isinstance(value, bool):
        raise SpendCeilingError(f"{label} must be a number, got bool")
    if isinstance(value, Decimal):
        return value
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, float):
        return Decimal(repr(value))
    if isinstance(value, str):
        if not _JSON_NUMBER.fullmatch(value):
            raise SpendCeilingError(f"{label} is not a JSON number: {value!r}")
        try:
            return Decimal(value)
        except ArithmeticError:
            raise SpendCeilingError(f"{label} is out of range: {value!r}") from None
    raise SpendCeilingError(
        f"{label} must be a str, int, float or Decimal, got {type(value).__name__}"
    )


def _validate(value: CeilingInput, places: int, label: str) -> SpendCeiling:
    amount = _to_decimal(value, label)
    if not amount.is_finite():
        raise SpendCeilingError(f"{label} must be finite, got {amount}")
    sign, digits, exponent = amount.as_tuple()
    assert isinstance(exponent, int)  # guaranteed for finite decimals
    if sign or not any(digits):
        raise SpendCeilingError(f"{label} must be positive, got {amount}")

    # Strip trailing zeros exactly; Decimal.normalize() would round long values.
    digit_list = list(digits)
    while exponent < 0 and digit_list[-1] == 0:
        digit_list.pop()
        exponent += 1
    if -exponent > places:
        raise SpendCeilingError(
            f"{label} has more than {places} decimal place(s): {amount}"
        )

    shift = exponent + places
    if len(digit_list) + shift > _MAX_SAFE_DIGITS:
        raise _too_large(label, amount)
    minor_units = int("".join(map(str, digit_list))) * 10**shift
    if minor_units > MAX_SAFE_JSON_INTEGER:
        raise _too_large(label, amount)

    canonical = Decimal((0, tuple(digit_list), exponent))
    if Decimal(repr(float(canonical))) != canonical:
        raise SpendCeilingError(
            f"{label} {amount} does not survive an exact JSON numeric round trip"
        )
    return SpendCeiling(amount=canonical, minor_units=minor_units, places=places)


def _too_large(label: str, amount: Decimal) -> SpendCeilingError:
    return SpendCeilingError(
        f"{label} {amount} exceeds the safe JSON integer bound in minor units"
    )


def _reject_constant(name: str) -> NoReturn:
    raise SpendCeilingError(f"dispatch document contains non-finite number {name}")


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for name, value in pairs:
        if name in result:
            raise SpendCeilingError(f"dispatch document repeats key {name!r}")
        result[name] = value
    return result
