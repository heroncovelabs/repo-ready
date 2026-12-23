"""Deep-merge nested mappings with explicit list-handling policies.

Policies: ``replace`` (override list wins), ``concat`` (base + override) and
``unique`` (concat, dropping later duplicates, order preserved).  Inputs are
never mutated; the result shares no mutable containers with them.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

REPLACE = "replace"
CONCAT = "concat"
UNIQUE = "unique"
POLICIES = (REPLACE, CONCAT, UNIQUE)


class MergePolicyError(ValueError):
    """Raised for an invalid policy or invalid merge input."""


def _unique(items: list[Any]) -> list[Any]:
    out: list[Any] = []
    for item in items:
        if not any(type(item) is type(seen) and item == seen for seen in out):
            out.append(item)
    return out


def _merge_lists(base: list[Any], over: list[Any], policy: str) -> list[Any]:
    if policy == REPLACE:
        return copy.deepcopy(over)
    combined = copy.deepcopy(base) + copy.deepcopy(over)
    return combined if policy == CONCAT else _unique(combined)


def _merge(base: Mapping[Any, Any], over: Mapping[Any, Any], policy: str) -> dict[Any, Any]:
    result: dict[Any, Any] = {k: copy.deepcopy(v) for k, v in base.items()}
    for key, value in over.items():
        if key in result:
            current = result[key]
            if isinstance(current, Mapping) and isinstance(value, Mapping):
                result[key] = _merge(current, value, policy)
                continue
            if isinstance(current, list) and isinstance(value, list):
                result[key] = _merge_lists(current, value, policy)
                continue
        result[key] = copy.deepcopy(value)
    return result


def deep_merge(
    base: Mapping[Any, Any],
    override: Mapping[Any, Any],
    list_policy: str = REPLACE,
) -> dict[Any, Any]:
    """Return a new dict with ``override`` deep-merged onto ``base``.

    Mappings merge recursively; lists follow ``list_policy``; any other
    type mismatch or scalar is replaced by the override value.
    """
    if not isinstance(list_policy, str) or list_policy not in POLICIES:
        raise MergePolicyError(
            f"unknown list policy {list_policy!r}; expected one of {', '.join(POLICIES)}"
        )
    if not isinstance(base, Mapping):
        raise MergePolicyError("base must be a mapping")
    if not isinstance(override, Mapping):
        raise MergePolicyError("override must be a mapping")
    return _merge(base, override, list_policy)
