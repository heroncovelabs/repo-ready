"""Deep-merge nested mappings with explicit list-handling policies.

Policies for lists present on both sides: ``replace`` (override wins),
``concat`` (base items then override items) and ``unique`` (concat with
duplicates removed, first occurrence kept).  Inputs are never mutated and the
result shares no mutable state with them.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

POLICIES: tuple[str, ...] = ("replace", "concat", "unique")


class MergePolicyError(ValueError):
    """Raised for invalid inputs or unknown policies."""


def _check_policy(policy: object, label: str) -> str:
    if not isinstance(policy, str) or policy not in POLICIES:
        raise MergePolicyError(
            f"unknown list policy for {label}: {policy!r}; expected one of {list(POLICIES)}"
        )
    return policy


def _same(a: Any, b: Any) -> bool:
    return type(a) is type(b) and a == b


def _unique(items: list[Any]) -> list[Any]:
    out: list[Any] = []
    for item in items:
        if not any(_same(item, seen) for seen in out):
            out.append(item)
    return out


def _merge_lists(base: list[Any], over: list[Any], policy: str) -> list[Any]:
    if policy == "replace":
        return copy.deepcopy(over)
    combined = copy.deepcopy(base) + copy.deepcopy(over)
    return combined if policy == "concat" else _unique(combined)


def _merge(
    base: Mapping[str, Any],
    over: Mapping[str, Any],
    default: str,
    per_path: Mapping[str, str],
    path: tuple[str, ...],
) -> dict[str, Any]:
    result: dict[str, Any] = {k: copy.deepcopy(v) for k, v in base.items()}
    for key, value in over.items():
        if not isinstance(key, str):
            raise MergePolicyError(f"mapping keys must be str, got {key!r}")
        here = path + (key,)
        if key in base:
            current = base[key]
            if isinstance(current, Mapping) and isinstance(value, Mapping):
                result[key] = _merge(current, value, default, per_path, here)
                continue
            if isinstance(current, list) and isinstance(value, list):
                policy = per_path.get(".".join(here), default)
                result[key] = _merge_lists(current, value, policy)
                continue
        result[key] = copy.deepcopy(value)
    return result


def _check_keys(m: Mapping[Any, Any], name: str) -> None:
    for key, value in m.items():
        if not isinstance(key, str):
            raise MergePolicyError(f"{name}: mapping keys must be str, got {key!r}")
        if isinstance(value, Mapping):
            _check_keys(value, name)


def deep_merge(
    base: Mapping[str, Any],
    override: Mapping[str, Any],
    *,
    list_policy: str = "replace",
    path_policies: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Return a new mapping with ``override`` deep-merged onto ``base``.

    Nested mappings merge recursively; lists present on both sides follow
    ``list_policy`` or the per-path entry in ``path_policies`` (keys are
    dot-joined key paths such as ``"a.b"``).  Any other conflict is won by
    ``override``.  Key order: base keys first, then new override keys.
    """
    if not isinstance(base, Mapping):
        raise MergePolicyError("base must be a mapping")
    if not isinstance(override, Mapping):
        raise MergePolicyError("override must be a mapping")
    default = _check_policy(list_policy, "list_policy")
    if path_policies is None:
        path_policies = {}
    if not isinstance(path_policies, Mapping):
        raise MergePolicyError("path_policies must be a mapping")
    for p, pol in path_policies.items():
        if not isinstance(p, str) or not p:
            raise MergePolicyError(f"invalid path in path_policies: {p!r}")
        _check_policy(pol, repr(p))
    _check_keys(base, "base")
    _check_keys(override, "override")
    return _merge(base, override, default, path_policies, ())
