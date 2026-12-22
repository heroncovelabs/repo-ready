"""Deep-merge nested mappings with an explicit list-handling policy.

Merge rules, applied key by key when ``override`` is laid over ``base``:

* A key present in only one side is copied into the result.
* When both values are mappings they are merged recursively.
* When both values are lists they are combined according to ``list_policy``:

  ``replace``
      The override list wins.
  ``concat``
      Base items followed by override items.
  ``unique``
      Like ``concat``, but later items equal to an earlier one are dropped.
      Items match only if they have the same type and compare equal, so
      ``1``, ``1.0`` and ``True`` stay distinct.  Unhashable items are fine.

* In every other case (including a mapping meeting a list or a scalar) the
  override value wins.

Inputs are never mutated and the result shares no mutable state with them:
mappings become plain ``dict`` objects, lists become new ``list`` objects and
every other value is deep-copied.  Key order is deterministic: base keys keep
their order and keys new in ``override`` follow in their own order.

Only the Python standard library is used.
"""

import copy
from collections.abc import Iterable, Mapping
from typing import Any

LIST_POLICIES = ("replace", "concat", "unique")


def deep_merge(
    base: Mapping[Any, Any],
    override: Mapping[Any, Any],
    *,
    list_policy: str = "replace",
) -> dict[Any, Any]:
    """Return a new dict with ``override`` deep-merged over ``base``.

    Raises :class:`TypeError` if either argument is not a mapping or
    ``list_policy`` is not a string, and :class:`ValueError` if
    ``list_policy`` is not one of :data:`LIST_POLICIES`.
    """
    _check_policy(list_policy)
    _check_mapping(base, "base")
    _check_mapping(override, "override")
    return _merge_mappings(base, override, list_policy)


def deep_merge_all(
    mappings: Iterable[Mapping[Any, Any]],
    *,
    list_policy: str = "replace",
) -> dict[Any, Any]:
    """Deep-merge ``mappings`` left to right; later mappings take precedence.

    An empty iterable yields ``{}``.  Raises :class:`TypeError` if
    ``mappings`` is a mapping or a string rather than a sequence of mappings,
    or if any item is not a mapping, and :class:`ValueError` for an unknown
    ``list_policy``.
    """
    _check_policy(list_policy)
    if isinstance(mappings, (Mapping, str, bytes)):
        raise TypeError(
            f"mappings must be an iterable of mappings, got {type(mappings).__name__}"
        )
    result: dict[Any, Any] = {}
    for index, mapping in enumerate(mappings):
        _check_mapping(mapping, f"mappings[{index}]")
        result = _merge_mappings(result, mapping, list_policy)
    return result


def _check_policy(list_policy: object) -> None:
    if not isinstance(list_policy, str):
        raise TypeError(f"list_policy must be a str, got {type(list_policy).__name__}")
    if list_policy not in LIST_POLICIES:
        raise ValueError(
            f"unknown list_policy {list_policy!r}; expected one of {', '.join(LIST_POLICIES)}"
        )


def _check_mapping(value: object, name: str) -> None:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping, got {type(value).__name__}")


def _merge_mappings(
    base: Mapping[Any, Any], override: Mapping[Any, Any], list_policy: str
) -> dict[Any, Any]:
    result = {key: _copy_value(value) for key, value in base.items()}
    for key, value in override.items():
        if key in base:
            result[key] = _merge_values(base[key], value, list_policy)
        else:
            result[key] = _copy_value(value)
    return result


def _merge_values(base: Any, override: Any, list_policy: str) -> Any:
    if isinstance(base, Mapping) and isinstance(override, Mapping):
        return _merge_mappings(base, override, list_policy)
    if isinstance(base, list) and isinstance(override, list):
        return _merge_lists(base, override, list_policy)
    return _copy_value(override)


def _merge_lists(base: list[Any], override: list[Any], list_policy: str) -> list[Any]:
    if list_policy == "replace":
        return _copy_value(override)
    combined = _copy_value(base) + _copy_value(override)
    if list_policy == "concat":
        return combined
    unique: list[Any] = []
    for item in combined:
        if not any(type(seen) is type(item) and seen == item for seen in unique):
            unique.append(item)
    return unique


def _copy_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _copy_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy_value(item) for item in value]
    return copy.deepcopy(value)
