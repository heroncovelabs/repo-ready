"""Canonical deduplication fingerprints for card definitions.

A card definition is a non-empty mapping of string field names to JSON-like
values: ``None``, booleans, integers, finite floats, strings, lists, tuples and
nested mappings.  Two definitions share a fingerprint when their canonical
JSON forms are identical.  Canonicalization removes only incidental
differences:

- mapping key order is ignored;
- strings and keys are Unicode NFC normalized, use ``\\n`` line endings and
  have surrounding whitespace removed;
- integral floats equal the matching integer (``2.0`` and ``2``);
- tuples equal lists.

Letter case, inner whitespace, list order, ``None`` values and empty
containers are all significant, and booleans never equal numbers.  Fields that
identify a card without defining it (for example ``id``) can be left out of
the fingerprint with ``exclude``, which applies to top-level fields only.

The output depends only on the arguments, never on the environment.
"""

from __future__ import annotations

import hashlib
import json
import math
import unicodedata
from collections.abc import Iterable, Mapping

__all__ = [
    "FINGERPRINT_VERSION",
    "MAX_DEPTH",
    "CardFingerprintError",
    "canonical_card_json",
    "find_duplicate_cards",
    "fingerprint_card",
]

#: Hashed with every card; change it whenever the canonical form changes.
FINGERPRINT_VERSION = 1

#: Deepest permitted nesting of containers, counting the card itself.
MAX_DEPTH = 64


class CardFingerprintError(ValueError):
    """Raised for a card definition or option that cannot be fingerprinted."""


def canonical_card_json(card: Mapping[str, object], *, exclude: Iterable[str] = ()) -> str:
    """Return the canonical compact JSON form of ``card``.

    Raises :class:`CardFingerprintError` if ``card`` is not a mapping, has no
    fields left after ``exclude``, or holds a value that has no canonical form.
    """
    return _canonical(card, _excluded_fields(exclude))


def fingerprint_card(card: Mapping[str, object], *, exclude: Iterable[str] = ()) -> str:
    """Return the SHA-256 hex fingerprint of ``card``.

    The digest covers :data:`FINGERPRINT_VERSION` and the text returned by
    :func:`canonical_card_json`.
    """
    return _digest(_canonical(card, _excluded_fields(exclude)))


def find_duplicate_cards(
    cards: Iterable[Mapping[str, object]], *, exclude: Iterable[str] = ()
) -> dict[str, tuple[int, ...]]:
    """Map each repeated fingerprint to the input positions that share it.

    Only fingerprints seen at least twice are returned.  Positions are zero
    based and ascending, and entries are ordered by first occurrence.
    """
    if isinstance(cards, (Mapping, str, bytes)) or not isinstance(cards, Iterable):
        raise CardFingerprintError("cards must be an iterable of card mappings")
    excluded = _excluded_fields(exclude)

    positions: dict[str, list[int]] = {}
    for index, card in enumerate(cards):
        try:
            text = _canonical(card, excluded)
        except CardFingerprintError as exc:
            raise CardFingerprintError(f"card {index}: {exc}") from None
        positions.setdefault(_digest(text), []).append(index)
    return {
        fingerprint: tuple(found)
        for fingerprint, found in positions.items()
        if len(found) > 1
    }


def _excluded_fields(exclude: Iterable[str]) -> frozenset[str]:
    if isinstance(exclude, (str, bytes)) or not isinstance(exclude, Iterable):
        raise CardFingerprintError("exclude must be an iterable of field names")
    names = tuple(exclude)
    if not all(isinstance(name, str) for name in names):
        raise CardFingerprintError("exclude must contain only strings")
    return frozenset(_text(name) for name in names)


def _canonical(card: object, excluded: frozenset[str]) -> str:
    if not isinstance(card, Mapping):
        raise CardFingerprintError(f"card must be a mapping, got {type(card).__name__}")
    fields = {
        key: value
        for key, value in _mapping(card, "card", 1).items()
        if key not in excluded
    }
    if not fields:
        raise CardFingerprintError("card has no fields to fingerprint")
    try:
        text = json.dumps(
            fields, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        text.encode("utf-8")
    except UnicodeEncodeError:
        raise CardFingerprintError("card holds text that is not valid Unicode") from None
    except ValueError:
        raise CardFingerprintError("card holds an integer too large to serialize") from None
    return text


def _mapping(value: Mapping[object, object], where: str, depth: int) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise CardFingerprintError(f"{where}: field names must be strings")
        name = _text(key)
        if not name:
            raise CardFingerprintError(f"{where}: field names must not be blank")
        if name in result:
            raise CardFingerprintError(
                f"{where}: field name {name!r} repeats after normalization"
            )
        result[name] = _value(item, f"{where}.{name}", depth)
    return result


def _value(value: object, where: str, depth: int) -> object:
    """Normalize ``value``, held by a container at nesting level ``depth``."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        return _text(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CardFingerprintError(f"{where}: numbers must be finite")
        return int(value) if value.is_integer() else float(value)
    if isinstance(value, (Mapping, list, tuple)):
        # The limit also stops self-referencing containers.
        if depth >= MAX_DEPTH:
            raise CardFingerprintError(f"card nests deeper than {MAX_DEPTH} levels")
        if isinstance(value, Mapping):
            return _mapping(value, where, depth + 1)
        return [
            _value(item, f"{where}[{index}]", depth + 1)
            for index, item in enumerate(value)
        ]
    raise CardFingerprintError(f"{where}: unsupported type {type(value).__name__}")


def _text(value: str) -> str:
    unified = value.replace("\r\n", "\n").replace("\r", "\n")
    return unicodedata.normalize("NFC", unified).strip()


def _digest(canonical: str) -> str:
    payload = f"card-dedup:v{FINGERPRINT_VERSION}\n{canonical}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
