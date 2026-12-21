"""Backward-compatibility diff for JSON Schema documents.

``diff_json_schemas`` compares an old (``before``) and new (``after``) schema
and reports each difference as a :class:`SchemaChange`.  A change is
*breaking* when data or clients valid against ``before`` may be rejected or
broken by ``after``:

* a property becomes required (``required_added``);
* a property is removed (``property_removed``);
* the accepted ``type`` set shrinks (``type_narrowed``);
* ``enum`` values are dropped or an enum is introduced (``enum_narrowed``);
* an upper bound such as ``maxLength``/``maximum`` decreases or appears, or a
  lower bound such as ``minLength``/``minimum`` increases or appears
  (``constraint_tightened``).

The mirror-image differences (``required_removed``, ``property_added``,
``type_widened``, ``enum_widened``, ``constraint_relaxed``) are reported as
safe, additive changes.

The comparison descends into ``properties`` and ``items``.  Malformed
keywords (for example a non-list ``required`` or a string ``maxLength``) are
ignored instead of raising, and non-mapping subschemas such as ``true`` are
treated as unconstrained.  Messages name properties and numeric bounds but
never echo ``enum`` values, which may hold sensitive literals.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass

_MAX_DEPTH = 64
_EMPTY: Mapping[str, object] = {}

_UPPER_BOUNDS = ("maxLength", "maxItems", "maxProperties", "maximum", "exclusiveMaximum")
_LOWER_BOUNDS = ("minLength", "minItems", "minProperties", "minimum", "exclusiveMinimum")


@dataclass(frozen=True, order=True)
class SchemaChange:
    """One difference between two JSON Schemas.

    ``path`` is a JSON Pointer fragment (``#/properties/name/maxLength``) to
    the changed keyword or subschema, ``kind`` is a stable identifier such as
    ``required_added`` or ``enum_widened``, ``breaking`` tells whether the
    change can reject previously valid data, and ``message`` is a short
    human-readable description.
    """

    path: str
    kind: str
    breaking: bool
    message: str


def diff_json_schemas(
    before: Mapping[str, object], after: Mapping[str, object]
) -> tuple[SchemaChange, ...]:
    """Return the sorted changes needed to turn ``before`` into ``after``.

    Raises :class:`TypeError` when either argument is not a mapping.  Nested
    malformed keywords are skipped, and nesting deeper than an internal limit
    is not inspected, so cyclic or pathological inputs cannot recurse forever.
    """
    if not isinstance(before, Mapping) or not isinstance(after, Mapping):
        raise TypeError("before and after must be mappings")
    changes: set[SchemaChange] = set()
    _diff_schema(before, after, "#", 0, changes)
    return tuple(sorted(changes))


def _diff_schema(
    before: Mapping[str, object],
    after: Mapping[str, object],
    path: str,
    depth: int,
    changes: set[SchemaChange],
) -> None:
    if depth > _MAX_DEPTH:
        return
    _diff_types(before, after, path, changes)
    _diff_enums(before, after, path, changes)
    _diff_bounds(before, after, path, changes)
    _diff_properties(before, after, path, depth, changes)

    before_items, after_items = before.get("items"), after.get("items")
    if before_items is not None and after_items is not None:
        _diff_schema(
            _as_schema(before_items),
            _as_schema(after_items),
            f"{path}/items",
            depth + 1,
            changes,
        )


def _diff_types(
    before: Mapping[str, object],
    after: Mapping[str, object],
    path: str,
    changes: set[SchemaChange],
) -> None:
    old, new = _types(before), _types(after)
    if old == new:
        return
    where = f"{path}/type"
    if new is not None and (old is None or any(not _type_accepted(t, new) for t in old)):
        lost = "any type" if old is None else ", ".join(
            sorted(t for t in old if not _type_accepted(t, new))
        )
        changes.add(SchemaChange(where, "type_narrowed", True, f"type no longer accepts: {lost}"))
    if old is not None and (new is None or any(not _type_accepted(t, old) for t in new)):
        gained = "any type" if new is None else ", ".join(
            sorted(t for t in new if not _type_accepted(t, old))
        )
        changes.add(SchemaChange(where, "type_widened", False, f"type now also accepts: {gained}"))


def _diff_enums(
    before: Mapping[str, object],
    after: Mapping[str, object],
    path: str,
    changes: set[SchemaChange],
) -> None:
    old, new = _enum_keys(before), _enum_keys(after)
    if old == new:
        return
    where = f"{path}/enum"
    if new is not None and old is None:
        changes.add(SchemaChange(where, "enum_narrowed", True, "enum restriction was added"))
    elif old is not None and new is None:
        changes.add(SchemaChange(where, "enum_widened", False, "enum restriction was removed"))
    elif old is not None and new is not None:
        removed, added = len(old - new), len(new - old)
        if removed:
            changes.add(
                SchemaChange(where, "enum_narrowed", True, f"enum dropped {removed} value(s)")
            )
        if added:
            changes.add(
                SchemaChange(where, "enum_widened", False, f"enum added {added} value(s)")
            )


def _diff_bounds(
    before: Mapping[str, object],
    after: Mapping[str, object],
    path: str,
    changes: set[SchemaChange],
) -> None:
    for keyword in _UPPER_BOUNDS + _LOWER_BOUNDS:
        old, new = _number(before.get(keyword)), _number(after.get(keyword))
        if old == new:
            continue
        is_upper = keyword in _UPPER_BOUNDS
        if new is None:
            tightened = False
        elif old is None:
            tightened = True
        else:
            tightened = new < old if is_upper else new > old
        where = f"{path}/{keyword}"
        detail = f"{keyword} changed from {_describe(old)} to {_describe(new)}"
        if tightened:
            changes.add(SchemaChange(where, "constraint_tightened", True, detail))
        else:
            changes.add(SchemaChange(where, "constraint_relaxed", False, detail))


def _diff_properties(
    before: Mapping[str, object],
    after: Mapping[str, object],
    path: str,
    depth: int,
    changes: set[SchemaChange],
) -> None:
    old_props, new_props = _properties(before), _properties(after)
    old_required, new_required = _required(before), _required(after)

    for name in sorted(old_props.keys() - new_props.keys()):
        status = "required" if name in old_required else "optional"
        changes.add(
            SchemaChange(
                _property_path(path, name),
                "property_removed",
                True,
                f"{status} property {name!r} was removed",
            )
        )
    for name in sorted(new_props.keys() - old_props.keys()):
        if name not in new_required:
            changes.add(
                SchemaChange(
                    _property_path(path, name),
                    "property_added",
                    False,
                    f"optional property {name!r} was added",
                )
            )
    for name in sorted(new_required - old_required):
        changes.add(
            SchemaChange(
                _property_path(path, name),
                "required_added",
                True,
                f"property {name!r} is now required",
            )
        )
    for name in sorted(old_required - new_required):
        if name in old_props and name not in new_props:
            continue  # already reported as property_removed
        changes.add(
            SchemaChange(
                _property_path(path, name),
                "required_removed",
                False,
                f"property {name!r} is no longer required",
            )
        )
    for name in sorted(old_props.keys() & new_props.keys()):
        _diff_schema(
            old_props[name], new_props[name], _property_path(path, name), depth + 1, changes
        )


def _as_schema(value: object) -> Mapping[str, object]:
    """Treat non-mapping subschemas (``true``, malformed values) as unconstrained."""
    return value if isinstance(value, Mapping) else _EMPTY


def _properties(schema: Mapping[str, object]) -> dict[str, Mapping[str, object]]:
    raw = schema.get("properties")
    if not isinstance(raw, Mapping):
        return {}
    return {name: _as_schema(sub) for name, sub in raw.items() if isinstance(name, str)}


def _required(schema: Mapping[str, object]) -> frozenset[str]:
    raw = schema.get("required")
    if not isinstance(raw, (list, tuple)):
        return frozenset()
    return frozenset(name for name in raw if isinstance(name, str))


def _types(schema: Mapping[str, object]) -> frozenset[str] | None:
    """Return the declared type set, or ``None`` when any type is accepted."""
    raw = schema.get("type")
    if isinstance(raw, str):
        return frozenset((raw,))
    if isinstance(raw, (list, tuple)):
        names = frozenset(name for name in raw if isinstance(name, str))
        return names or None
    return None


def _type_accepted(name: str, accepted: frozenset[str]) -> bool:
    return name in accepted or (name == "integer" and "number" in accepted)


def _enum_keys(schema: Mapping[str, object]) -> frozenset[str] | None:
    """Return canonical keys for ``enum`` values, or ``None`` without an enum."""
    raw = schema.get("enum")
    if not isinstance(raw, (list, tuple)):
        return None
    return frozenset(_canonical(value) for value in raw)


def _canonical(value: object) -> str:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError):
        return f"{type(value).__name__}:{value!r}"


def _number(value: object) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _describe(value: int | float | None) -> str:
    return "unset" if value is None else repr(value)


def _property_path(path: str, name: str) -> str:
    escaped = name.replace("~", "~0").replace("/", "~1")
    return f"{path}/properties/{escaped}"
