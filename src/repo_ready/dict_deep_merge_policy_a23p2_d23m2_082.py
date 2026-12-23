"""Deep-merge nested mappings with explicit list policies, without mutating inputs."""

from __future__ import annotations

import copy
from typing import Any, Mapping

REPLACE = "replace"
CONCAT = "concat"
UNIQUE = "unique"
LIST_POLICIES = (REPLACE, CONCAT, UNIQUE)


class MergeError(ValueError):
    """Raised for invalid merge inputs."""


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


def _merge(base: Mapping[str, Any], over: Mapping[str, Any], policy: str, path: str) -> dict[str, Any]:
    result: dict[str, Any] = {k: copy.deepcopy(v) for k, v in base.items()}
    for key, value in over.items():
        here = f"{path}.{key}" if path else str(key)
        if key not in result:
            result[key] = copy.deepcopy(value)
            continue
        current = result[key]
        if isinstance(current, Mapping) and isinstance(value, Mapping):
            result[key] = _merge(current, value, policy, here)
        elif isinstance(current, list) and isinstance(value, list):
            result[key] = _merge_lists(current, value, policy)
        else:
            result[key] = copy.deepcopy(value)
    return result


def deep_merge(
    base: Mapping[str, Any],
    override: Mapping[str, Any],
    list_policy: str = REPLACE,
) -> dict[str, Any]:
    """Return a new mapping merging ``override`` into ``base``.

    Nested mappings merge recursively; lists combine per ``list_policy``
    ("replace", "concat" or "unique"); any other value is replaced by the
    override. Key order: base keys first, then new override keys.
    """
    if not isinstance(base, Mapping):
        raise MergeError("base must be a mapping")
    if not isinstance(override, Mapping):
        raise MergeError("override must be a mapping")
    if not isinstance(list_policy, str) or list_policy not in LIST_POLICIES:
        raise MergeError(f"unknown list policy: {list_policy!r}")
    return _merge(base, override, list_policy, "")


def merge_all(
    mappings: list[Mapping[str, Any]],
    list_policy: str = REPLACE,
) -> dict[str, Any]:
    """Merge mappings left to right; an empty sequence yields ``{}``."""
    if isinstance(mappings, (str, bytes, Mapping)) or not hasattr(mappings, "__iter__"):
        raise MergeError("mappings must be a sequence of mappings")
    result: dict[str, Any] = deep_merge({}, {}, list_policy)
    for item in mappings:
        result = deep_merge(result, item, list_policy)
    return result
