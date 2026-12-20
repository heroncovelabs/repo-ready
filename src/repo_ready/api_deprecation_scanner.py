"""Scan an injected API export inventory for deprecation markers.

Pure standard library.  :func:`scanApiDeprecations` never imports, parses or
executes the code it describes: the caller injects the inventory it already
collected, for example::

    symbols = [
        {"name": "pkg.legacy.parse", "deprecated": "Deprecated since 2.0. Use pkg.parse instead."},
        {"name": "pkg.legacy.dump", "deprecated": True, "replacement": "pkg.dump",
         "since": "2.1", "removal_deadline": "5.0"},
        {"name": "pkg.parse"},
    ]

Each item is a mapping or an object with attributes.  The symbol name is read
from ``name``, ``symbol``, ``id``, ``qualname`` or ``fqn`` (in that order),
matched case-insensitively.  ``None`` and blank text mean "field not given".

Deprecation markers
-------------------
An item is reported when any of these markers is present:

``deprecated`` (also ``is_deprecated``, ``deprecated_flag``)
    ``True`` or a non-zero number; a non-blank string; a collection holding
    at least one text that is not a false word; or a mapping that is
    non-empty, does not say ``"deprecated": False`` and either has a truthy
    ``"deprecated"`` entry or carries any replacement, since or deadline
    key.  A string is a marker unless it is one of ``none``, ``false``,
    ``no``, ``0``, ``null`` or ``n/a`` (any case); ``true``, ``yes`` and
    ``1`` mark the symbol without adding description text.  Every other
    non-blank string is free text that may carry a replacement,
    since-version or removal deadline.  ``False``, ``None`` and empty
    values mean "not deprecated" and do not mark, and a false word never
    clears a marker set by another field.  A non-empty mapping without
    deprecation details does not mark on its own.
``deprecation`` (also ``deprecation_note``)
    A mapping as above or a non-blank string, with the same false/true words.
``status`` (also ``state``)
    ``deprecated``, ``removed``, ``sunset`` or ``eol`` (any case) marks the
    symbol; any other status does not.
``since``, ``deprecated_since``, ``since_version``
    Non-blank text (other than the false words) marks the symbol and gives
    the since-version.  A string such as ``"v2.0: use pkg.parse"`` or
    ``"2.0 (deprecated)"`` carries the version first; any other text is
    scanned like free text and kept as the since-version when no version
    can be read from it.  A collection of texts is accepted.
``removal_deadline``, ``removed_in``, ``deadline``, ``remove_in``,
``removal_version``, ``sunset``, ``eol``, ``removal_date``
    Non-blank text (other than the false words) marks the symbol and gives
    the removal deadline; a bare version or ISO date is taken as given and a
    sentence is scanned like free text.
``replacement``, ``replaced_by``, ``use_instead``, ``instead``, ``successor``
    Non-blank text (other than the false words) marks the symbol and gives
    the replacement.  A mapping needs one of ``name``, ``symbol`` or
    ``replacement``.

Free text is scanned for:

- the replacement: the dotted name after ``replacement:``, ``replaced by``,
  ``replaced with``, ``use``, ``use instead``, ``use instead of``,
  ``instead of``, ``instead:``, ``successor:`` or ``in favor of``.  Use
  phrases stop before ``of``, so ``use pkg.parse instead of pkg.old`` names
  ``pkg.parse``;
- the since-version: the version after ``since``, ``deprecated in``,
  ``as of`` or ``introduced in``;
- the removal deadline: the version or ISO date after ``removed in``,
  ``removal deadline``, ``removal date``, ``remove in``, ``removal
  version``, ``deadline``, ``sunset`` or ``eol``.

When both explicit fields and free text give a value, the explicit field
wins.  A version token (``2.0``, ``2.0.1``, ``v2``, ``1.0.0-rc1``) is
normalized by dropping a leading ``v`` when a digit follows it; a removal
deadline may instead be an ISO date (``2027-01-01``) and is reported exactly
as written.  A replacement is reported as written apart from stripping a
trailing ``()``.

Normalization
-------------
Symbol names are stripped, blanks inside are removed, ``::``, ``/`` and
``\\`` become dots, repeated dots collapse and leading/trailing dots are
dropped.  Fields are compared case-insensitively and free text is matched
case-insensitively.

Output
------
One :class:`DeprecationRecord` per deprecated symbol, de-duplicated by
normalized symbol name; the first deprecated occurrence wins.  Records are
ordered by ``(symbol, since, replacement, removal_deadline)`` with missing
values sorting first.  The output depends only on the inventory, never on
the clock, the environment or anything outside the injected data.

Errors
------
``TypeError`` when ``symbols`` is ``None``, a string, bytes or a mapping
(use ``None`` for an empty inventory), when it is not iterable, when an
entry is not a mapping or object, when a symbol name is not a string, or
when a field value has an unsupported type.
``ValueError`` when an entry has no name, a symbol name is blank, or a
string collection holds a non-string.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["DeprecationRecord", "scanApiDeprecations"]

_VERSION_BODY = r"v?\d+(?:\.\d+)*(?:[-+][A-Za-z0-9]+(?:[.\-][A-Za-z0-9]+)*)?"
_DATE_BODY = r"\d{4}-\d{2}-\d{2}"
_DEADLINE_BODY = rf"(?:{_DATE_BODY}|{_VERSION_BODY})"
_VERSION = re.compile(rf"^{_VERSION_BODY}$")
_DEADLINE = re.compile(rf"^{_DEADLINE_BODY}$")
_LEADING = re.compile(rf"^({_DEADLINE_BODY})(?![A-Za-z0-9_.])")
_REPLACEMENT_NAME = r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*"
_NOT_WORDS = r"(?!(?:of|instead|as|in|by|with|for|to|use|deprecated|removed)\b)"

_SINCE_PATTERN = re.compile(
    rf"\b(?:since|deprecated\s+in|as\s+of|introduced\s+in)"
    rf"\s+(?:version\s+|v(?=\d))?({_VERSION_BODY})\b",
    re.IGNORECASE,
)
_DEADLINE_PATTERNS = (
    re.compile(
        rf"\b(?:removed\s+in|remove\s+in|removal\s+version)"
        rf"\s+(?:version\s+|v(?=\d))?({_DEADLINE_BODY})\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?:removal\s+deadline|removal\s+date|deadline|sunset|eol)"
        rf"\s*(?:of|is|at|version)?\s*[:=]?\s*({_DEADLINE_BODY})\b",
        re.IGNORECASE,
    ),
)
_REPLACEMENT_PATTERNS = (
    re.compile(
        rf"\breplacement\s*[:=]\s*({_REPLACEMENT_NAME})(?:\(\))?",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?:replaced\s+(?:by|with)|successor(?:\s+is)?|in\s+favor\s+of)"
        rf"\s*:?\s*{_NOT_WORDS}({_REPLACEMENT_NAME})(?:\(\))?",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?:use\s+(?:instead\s+)?(?:of\s+)?|instead\s+(?:use\s+)?(?:of\s+)?)"
        rf"{_NOT_WORDS}({_REPLACEMENT_NAME})(?:\(\))?",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\binstead\s*[:=]\s*({_REPLACEMENT_NAME})(?:\(\))?",
        re.IGNORECASE,
    ),
)

_NAME_KEYS = ("name", "symbol", "id", "qualname", "fqn")
_DEPRECATED_KEYS = ("deprecated", "is_deprecated", "deprecated_flag")
_DEPRECATION_KEYS = ("deprecation", "deprecation_note")
_STATUS_KEYS = ("status", "state")
_SINCE_KEYS = ("since", "deprecated_since", "since_version")
_DEADLINE_KEYS = (
    "removal_deadline",
    "removed_in",
    "deadline",
    "remove_in",
    "removal_version",
    "sunset",
    "eol",
    "removal_date",
)
_REPLACEMENT_KEYS = ("replacement", "replaced_by", "use_instead", "instead", "successor")
_OBJECT_FIELDS = (
    *_NAME_KEYS,
    *_DEPRECATED_KEYS,
    *_DEPRECATION_KEYS,
    *_STATUS_KEYS,
    *_SINCE_KEYS,
    *_DEADLINE_KEYS,
    *_REPLACEMENT_KEYS,
)

_FALSE_WORDS = frozenset({"none", "false", "no", "0", "null", "n/a"})
_TRUE_WORDS = frozenset({"true", "yes", "1"})
_STATUS_MARKERS = frozenset({"deprecated", "removed", "sunset", "eol"})
_MISSING = object()


@dataclass(frozen=True)
class DeprecationRecord:
    """One deprecated exported symbol and its structured deprecation data."""

    symbol: str
    replacement: str | None = None
    since: str | None = None
    removal_deadline: str | None = None

    def to_dict(self) -> dict[str, str | None]:
        """Return the record as a plain, JSON-serializable dictionary."""
        return {
            "symbol": self.symbol,
            "replacement": self.replacement,
            "since": self.since,
            "removal_deadline": self.removal_deadline,
        }


def _collapse(text: str) -> str:
    return " ".join(text.replace("`", "").split())


def _lookup(item: Mapping[str, Any], keys: tuple[str, ...]) -> object:
    """The first given (non-``None``) value among ``keys``, else ``_MISSING``.

    Exact key names are tried first, then the same names in any letter case.
    """
    for key in keys:
        value = item.get(key)
        if value is not None:
            return value
    for key in keys:
        for existing, value in item.items():
            if (
                isinstance(existing, str)
                and existing.lower() == key
                and value is not None
            ):
                return value
    return _MISSING


def _as_mapping(item: object, index: int) -> Mapping[str, Any]:
    if isinstance(item, Mapping):
        return item
    data: dict[str, Any] = {}
    if hasattr(item, "__dict__"):
        data.update(vars(item))
    for field in _OBJECT_FIELDS:
        if field not in data and hasattr(item, field):
            data[field] = getattr(item, field)
    if not data:
        raise TypeError(
            f"inventory item {index} must be a mapping or an object with "
            f"fields, got {type(item).__name__}"
        )
    return data


def _normalize_symbol(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"symbol name must be a string, got {type(value).__name__}")
    name = "".join(value.split())
    name = name.replace("::", ".").replace("/", ".").replace("\\", ".")
    name = re.sub(r"\.+", ".", name).strip(".")
    if not name:
        raise ValueError(f"symbol name is blank: {value!r}")
    return name


def _clean_version(value: str) -> str | None:
    text = value.strip().strip(".,;:()[]")
    if not text or text.lower() in _FALSE_WORDS:
        return None
    if len(text) > 1 and text[0] in "vV" and text[1].isdigit():
        text = text[1:]
    return text


def _clean_deadline(value: str) -> str | None:
    text = value.strip().strip(".,;:()[]")
    if not text or text.lower() in _FALSE_WORDS:
        return None
    if len(text) > 1 and text[0] in "vV" and text[1].isdigit():
        text = text[1:]
    return text


def _clean_replacement(value: str) -> str | None:
    text = value.strip().strip(".,;:()[]")
    if text.lower() in _FALSE_WORDS:
        return None
    return text or None


def _texts_from(value: object, field: str) -> list[str]:
    """Flatten a string or a collection of strings into non-blank texts."""
    if isinstance(value, str):
        text = _collapse(value)
        return [text] if text else []
    if isinstance(value, (bytes, bytearray)):
        raise TypeError(f"{field} must be text or a collection of text, got bytes")
    if isinstance(value, Mapping) or not isinstance(value, Iterable):
        raise TypeError(
            f"{field} must be text or a collection of text, "
            f"got {type(value).__name__}"
        )
    texts: list[str] = []
    for element in value:
        if not isinstance(element, str):
            raise ValueError(
                f"{field} entries must be strings, got {type(element).__name__}"
            )
        text = _collapse(element)
        if text:
            texts.append(text)
    return texts


def _extract_replacement(text: str) -> str | None:
    for pattern in _REPLACEMENT_PATTERNS:
        match = pattern.search(text)
        if match:
            candidate = _clean_replacement(match.group(1))
            if candidate and candidate.lower() not in _FALSE_WORDS:
                return candidate
    return None


def _extract_since(text: str) -> str | None:
    match = _SINCE_PATTERN.search(text)
    if match:
        return _clean_version(match.group(1))
    return None


def _extract_deadline(text: str) -> str | None:
    for pattern in _DEADLINE_PATTERNS:
        match = pattern.search(text)
        if match:
            token = _clean_deadline(match.group(1))
            if token:
                return token
    return None


def _first(values: Iterable[str | None]) -> str | None:
    for value in values:
        if value:
            return value
    return None


def _mapping_details(
    mapping: Mapping[str, Any],
) -> tuple[list[str], list[str | None], list[str | None], list[str | None]]:
    """Read the deprecation fields of a nested mapping.

    Returns ``(texts, replacements, sinces, deadlines)``.
    """
    texts: list[str] = []
    replacements: list[str | None] = []
    sinces: list[str | None] = []
    deadlines: list[str | None] = []
    for key in _REPLACEMENT_KEYS:
        value = _lookup(mapping, (key,))
        if value is not _MISSING:
            cleaned = _collapse_text(value, key)
            if cleaned and cleaned.lower() not in _FALSE_WORDS:
                texts.append(cleaned)
                replacements.append(_clean_replacement(cleaned))
    for key in _SINCE_KEYS:
        value = _lookup(mapping, (key,))
        if value is not _MISSING:
            cleaned = _collapse_text(value, key)
            if cleaned and cleaned.lower() not in _FALSE_WORDS:
                texts.append(cleaned)
                sinces.append(_version_from_field(cleaned))
    for key in _DEADLINE_KEYS:
        value = _lookup(mapping, (key,))
        if value is not _MISSING:
            cleaned = _collapse_text(value, key)
            if cleaned and cleaned.lower() not in _FALSE_WORDS:
                texts.append(cleaned)
                deadlines.append(_deadline_from_field(cleaned))
    return texts, replacements, sinces, deadlines


def _nested_flag_value(value: object) -> bool:
    """Interpret ``deprecated`` inside a nested deprecation mapping."""
    if isinstance(value, str):
        lowered = _collapse(value).lower()
        if lowered in _FALSE_WORDS or not lowered:
            return False
        return True
    if value is None:
        return False
    try:
        return bool(value)
    except Exception:  # pragma: no cover - exotic objects are truthy
        return True


def _collapse_text(value: object, field: str) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if not isinstance(value, str):
        raise TypeError(f"{field} must be text, got {type(value).__name__}")
    return _collapse(value) or None


def _field_texts(value: object, field: str) -> list[str]:
    """The non-blank texts of a field given as text or as a collection."""
    if isinstance(value, (list, tuple, set, frozenset)):
        return _texts_from(value, field)
    text = _collapse_text(value, field)
    return [text] if text else []


def _version_from_field(text: str) -> str | None:
    """The since-version carried by a ``since`` field value.

    A leading version (``"v2.0: use pkg.parse"``) or a ``since`` phrase wins;
    otherwise the whole text is the version, so an unusual label is kept.
    """
    match = _LEADING.match(text)
    if match and _VERSION.match(match.group(1)):
        rest = text[match.end():].lstrip()
        if not rest or rest[0] in ":;," or rest.startswith("("):
            return _clean_version(match.group(1))
    return _extract_since(text) or _clean_version(text)


def _deadline_from_field(text: str) -> str | None:
    """The removal deadline carried by a deadline field value."""
    match = _LEADING.match(text)
    if match is None:
        match = re.match(
            rf"^(?:in|at|by|version)\s+({_DEADLINE_BODY})(?![A-Za-z0-9_.])",
            text,
            re.IGNORECASE,
        )
    if match:
        rest = text[match.end():].lstrip()
        if not rest or rest[0] in ":;," or (
            rest[0] == "(" and text.endswith(")")
        ):
            return _clean_deadline(match.group(1))
    return _extract_deadline(text)


def _record_from_item(
    item: object, index: int
) -> DeprecationRecord | None:
    data = _as_mapping(item, index)
    raw_name = _lookup(data, _NAME_KEYS)
    if raw_name is _MISSING:
        raise ValueError(f"inventory item {index} has no symbol name")
    symbol = _normalize_symbol(raw_name)

    mark = False
    texts: list[str] = []
    explicit_replacement: list[str | None] = []
    explicit_since: list[str | None] = []
    explicit_deadline: list[str | None] = []

    flag = _lookup(data, _DEPRECATED_KEYS)
    if flag is not _MISSING:
        if isinstance(flag, bool):
            mark = mark or flag
        elif isinstance(flag, (int, float)):
            mark = mark or bool(flag)
        elif isinstance(flag, str):
            text = _collapse(flag)
            lowered = text.lower()
            if lowered in _TRUE_WORDS:
                mark = True
            elif lowered not in _FALSE_WORDS and text:
                mark = True
                texts.append(text)
        elif isinstance(flag, Mapping):
            nested = _lookup(flag, ("deprecated",))
            has_details = any(
                _lookup(flag, (key,)) is not _MISSING
                for key in (*_REPLACEMENT_KEYS, *_SINCE_KEYS, *_DEADLINE_KEYS)
            )
            if nested is not _MISSING:
                nested_on = _nested_flag_value(nested)
                mark = mark or nested_on
            else:
                nested_on = has_details
                mark = mark or has_details
            if nested_on or (nested is _MISSING and has_details):
                nested_texts, repl, since, dead = _mapping_details(flag)
                texts.extend(nested_texts)
                explicit_replacement.extend(repl)
                explicit_since.extend(since)
                explicit_deadline.extend(dead)
        elif isinstance(flag, Iterable) and not isinstance(flag, (bytes, bytearray)):
            values = _texts_from(flag, "deprecated")
            if any(v.lower() not in _FALSE_WORDS for v in values):
                mark = True
                texts.extend(v for v in values if v.lower() not in _TRUE_WORDS)
        else:
            raise TypeError(
                "deprecated must be a bool, string, mapping or collection, "
                f"got {type(flag).__name__}"
            )

    for key in _DEPRECATION_KEYS:
        value = _lookup(data, (key,))
        if value is _MISSING:
            continue
        if isinstance(value, bool):
            mark = mark or value
        elif isinstance(value, str):
            text = _collapse(value)
            lowered = text.lower()
            if lowered in _TRUE_WORDS:
                mark = True
            elif lowered not in _FALSE_WORDS and text:
                mark = True
                texts.append(text)
        elif isinstance(value, Mapping):
            nested = _lookup(value, ("deprecated",))
            if nested is not _MISSING and not _nested_flag_value(nested):
                continue
            if value:
                mark = True
                nested_texts, repl, since, dead = _mapping_details(value)
                texts.extend(nested_texts)
                explicit_replacement.extend(repl)
                explicit_since.extend(since)
                explicit_deadline.extend(dead)
        else:
            raise TypeError(
                f"{key} must be a string or mapping, got {type(value).__name__}"
            )

    for key in _STATUS_KEYS:
        value = _lookup(data, (key,))
        if value is _MISSING:
            continue
        if isinstance(value, bool):
            mark = mark or (value and key == "status")
            continue
        text = _collapse_text(value, key)
        if text and text.lower() in _STATUS_MARKERS:
            mark = True

    for key in _SINCE_KEYS:
        value = _lookup(data, (key,))
        if value is _MISSING:
            continue
        if isinstance(value, bool):
            mark = mark or value
            continue
        if isinstance(value, Mapping):
            raise TypeError(f"{key} must be text, got Mapping")
        for text in _field_texts(value, key):
            if text.lower() in _FALSE_WORDS or text.lower() in _TRUE_WORDS:
                if text.lower() in _TRUE_WORDS:
                    mark = True
                continue
            mark = True
            texts.append(text)
            explicit_since.append(_version_from_field(text))

    for key in _DEADLINE_KEYS:
        value = _lookup(data, (key,))
        if value is _MISSING:
            continue
        if isinstance(value, bool):
            mark = mark or value
            continue
        if isinstance(value, Mapping):
            raise TypeError(f"{key} must be text, got Mapping")
        for text in _field_texts(value, key):
            if text.lower() in _FALSE_WORDS or text.lower() in _TRUE_WORDS:
                if text.lower() in _TRUE_WORDS:
                    mark = True
                continue
            mark = True
            texts.append(text)
            explicit_deadline.append(_deadline_from_field(text))

    for key in _REPLACEMENT_KEYS:
        value = _lookup(data, (key,))
        if value is _MISSING:
            continue
        if isinstance(value, bool):
            mark = mark or value
            continue
        if isinstance(value, str) and _collapse(value).lower() in _TRUE_WORDS:
            mark = True
            continue
        if isinstance(value, Mapping):
            inner = _lookup(value, ("name", "symbol", "replacement"))
            if inner is _MISSING:
                if value:
                    raise ValueError(
                        f"{key} mapping needs a name, symbol or replacement"
                    )
                continue
            text = _collapse_text(inner, key)
            if text and text.lower() not in _FALSE_WORDS:
                mark = True
                texts.append(text)
                explicit_replacement.append(_clean_replacement(text))
            continue
        if isinstance(value, (list, tuple, set, frozenset)):
            values = _texts_from(value, key)
            if any(v.lower() not in _FALSE_WORDS for v in values):
                mark = True
                texts.extend(values)
                explicit_replacement.append(
                    _first(_clean_replacement(v) for v in values)
                )
            continue
        text = _collapse_text(value, key)
        if text and text.lower() not in _FALSE_WORDS:
            mark = True
            texts.append(text)
            explicit_replacement.append(_clean_replacement(text))

    if not mark:
        return None

    found_replacement = _first(_extract_replacement(t) for t in texts)
    found_since = _first(_extract_since(t) for t in texts)
    found_deadline = _first(_extract_deadline(t) for t in texts)
    return DeprecationRecord(
        symbol=symbol,
        replacement=_first(explicit_replacement) or found_replacement,
        since=_first(explicit_since) or found_since,
        removal_deadline=_first(explicit_deadline) or found_deadline,
    )


def _inventory(items: object) -> list[object]:
    if items is None:
        return []
    if isinstance(items, (str, bytes, bytearray, Mapping)):
        raise TypeError(
            "symbols must be an iterable of symbol entries, "
            f"got {type(items).__name__}"
        )
    if not isinstance(items, Iterable):
        raise TypeError(
            "symbols must be an iterable of symbol entries, "
            f"got {type(items).__name__}"
        )
    return list(items)


def scanApiDeprecations(symbols: Iterable[object] | None) -> list[DeprecationRecord]:
    """Return one :class:`DeprecationRecord` per deprecated exported symbol.

    Args:
        symbols: An iterable of exported-symbol entries, each a mapping or an
            object with fields.  Every entry needs a symbol name; entries with
            no deprecation marker are skipped.  ``None`` is an empty inventory.

    Returns:
        The records, de-duplicated by normalized symbol name (the first
        deprecated occurrence wins) and ordered by
        ``(symbol, since, replacement, removal_deadline)``.

    Raises:
        TypeError: When ``symbols`` is not an iterable of entries, an entry
            has no readable fields, a symbol name is not a string, or a field
            value has an unsupported type.
        ValueError: When an entry has no name, a symbol name is blank, or a
            string collection holds a non-string.
    """
    entries = _inventory(symbols)
    records: dict[str, DeprecationRecord] = {}
    for index, entry in enumerate(entries):
        record = _record_from_item(entry, index)
        if record is not None and record.symbol not in records:
            records[record.symbol] = record
    return sorted(
        records.values(),
        key=lambda r: (
            r.symbol,
            r.since or "",
            r.replacement or "",
            r.removal_deadline or "",
        ),
    )
