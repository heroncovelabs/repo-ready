"""Tests for deterministic deep-merge with list-handling policies."""

from __future__ import annotations

import copy
from collections import OrderedDict
from collections.abc import Mapping

import pytest

from repo_ready.dict_deep_merge_policy_c23p1 import deep_merge


def test_scalar_override_wins_and_base_keys_kept() -> None:
    assert deep_merge({"a": 1, "b": 2}, {"b": 3, "c": 4}) == {"a": 1, "b": 3, "c": 4}


def test_nested_mappings_merge_recursively() -> None:
    base = {"db": {"host": "localhost", "opts": {"ssl": False, "timeout": 5}}}
    override = {"db": {"opts": {"ssl": True}, "port": 5432}}
    assert deep_merge(base, override) == {
        "db": {"host": "localhost", "opts": {"ssl": True, "timeout": 5}, "port": 5432}
    }


def test_key_order_base_first_then_new_keys() -> None:
    result = deep_merge({"z": 1, "a": 2}, {"m": 3, "a": 4})
    assert list(result) == ["z", "a", "m"]


def test_default_policy_is_replace() -> None:
    assert deep_merge({"xs": [1, 2]}, {"xs": [3]}) == {"xs": [3]}


def test_replace_policy_explicit() -> None:
    assert deep_merge({"xs": [1, 2]}, {"xs": [2]}, list_policy="replace") == {"xs": [2]}


def test_concat_policy_appends_and_keeps_duplicates() -> None:
    result = deep_merge({"xs": [1, 2]}, {"xs": [2, 3]}, list_policy="concat")
    assert result == {"xs": [1, 2, 2, 3]}


def test_unique_policy_drops_duplicates_keeping_first() -> None:
    result = deep_merge({"xs": [1, 2, 2]}, {"xs": [3, 1, 2]}, list_policy="unique")
    assert result == {"xs": [1, 2, 3]}


def test_unique_policy_supports_unhashable_items() -> None:
    result = deep_merge(
        {"xs": [{"a": 1}]}, {"xs": [{"a": 1}, {"b": 2}]}, list_policy="unique"
    )
    assert result == {"xs": [{"a": 1}, {"b": 2}]}


def test_policy_applies_to_nested_lists() -> None:
    base = {"outer": {"tags": ["x"]}}
    override = {"outer": {"tags": ["x", "y"]}}
    assert deep_merge(base, override, list_policy="concat") == {
        "outer": {"tags": ["x", "x", "y"]}
    }
    assert deep_merge(base, override, list_policy="unique") == {
        "outer": {"tags": ["x", "y"]}
    }


def test_list_vs_scalar_override_takes_override() -> None:
    assert deep_merge({"xs": [1]}, {"xs": "str"}, list_policy="concat") == {"xs": "str"}
    assert deep_merge({"xs": 1}, {"xs": [2]}, list_policy="concat") == {"xs": [2]}


def test_mapping_vs_scalar_override_takes_override() -> None:
    assert deep_merge({"k": {"a": 1}}, {"k": 5}) == {"k": 5}
    assert deep_merge({"k": 5}, {"k": {"a": 1}}) == {"k": {"a": 1}}


def test_mapping_vs_list_override_takes_override() -> None:
    assert deep_merge({"k": {"a": 1}}, {"k": [1]}, list_policy="concat") == {"k": [1]}


def test_tuples_are_treated_as_scalars_and_replaced() -> None:
    assert deep_merge({"t": (1, 2)}, {"t": (3,)}, list_policy="concat") == {"t": (3,)}


def test_none_values_are_overrides() -> None:
    assert deep_merge({"a": [1], "b": {"c": 1}}, {"a": None, "b": None}) == {
        "a": None,
        "b": None,
    }


def test_empty_inputs() -> None:
    assert deep_merge({}, {}) == {}
    assert deep_merge({"a": 1}, {}) == {"a": 1}
    assert deep_merge({}, {"a": 1}) == {"a": 1}


def test_empty_list_override_replaces_and_concat_is_identity() -> None:
    assert deep_merge({"xs": [1, 2]}, {"xs": []}) == {"xs": []}
    assert deep_merge({"xs": [1, 2]}, {"xs": []}, list_policy="concat") == {"xs": [1, 2]}
    assert deep_merge({"xs": []}, {"xs": [1, 1]}, list_policy="unique") == {"xs": [1]}


def test_inputs_are_not_mutated() -> None:
    base = {"a": {"b": [1, 2]}, "c": [{"d": 1}]}
    override = {"a": {"b": [3]}, "c": [{"e": 2}]}
    base_before = copy.deepcopy(base)
    override_before = copy.deepcopy(override)
    for policy in ("replace", "concat", "unique"):
        deep_merge(base, override, list_policy=policy)
    assert base == base_before
    assert override == override_before


def test_result_does_not_alias_inputs() -> None:
    base = {"a": {"b": [1]}}
    override = {"c": {"d": [2]}}
    result = deep_merge(base, override)
    result["a"]["b"].append(99)
    result["c"]["d"].append(99)
    assert base == {"a": {"b": [1]}}
    assert override == {"c": {"d": [2]}}


def test_result_does_not_alias_when_list_replaced() -> None:
    override = {"xs": [{"k": 1}]}
    result = deep_merge({}, override)
    result["xs"][0]["k"] = 2
    assert override == {"xs": [{"k": 1}]}


def test_deterministic_output_across_calls() -> None:
    base = {"b": [1, 2], "a": {"y": 1, "x": 2}}
    override = {"b": [2, 3], "a": {"z": 3}}
    first = deep_merge(base, override, list_policy="unique")
    second = deep_merge(base, override, list_policy="unique")
    assert first == second
    assert list(first) == list(second) == ["b", "a"]
    assert list(first["a"]) == ["y", "x", "z"]


def test_mapping_subclass_inputs_are_accepted() -> None:
    base = OrderedDict([("a", 1)])
    result = deep_merge(base, OrderedDict([("b", 2)]))
    assert result == {"a": 1, "b": 2}
    assert type(result) is dict


def test_custom_mapping_is_accepted_as_nested_value() -> None:
    class ReadOnly(Mapping):  # type: ignore[type-arg]
        def __init__(self, data: dict[str, int]) -> None:
            self._data = data

        def __getitem__(self, key: str) -> int:
            return self._data[key]

        def __iter__(self):  # type: ignore[no-untyped-def]
            return iter(self._data)

        def __len__(self) -> int:
            return len(self._data)

    result = deep_merge({"k": ReadOnly({"a": 1})}, {"k": {"b": 2}})
    assert result == {"k": {"a": 1, "b": 2}}


def test_non_string_keys_supported() -> None:
    assert deep_merge({1: {"x": [1]}}, {1: {"x": [2]}, (2, 3): "t"}, list_policy="concat") == {
        1: {"x": [1, 2]},
        (2, 3): "t",
    }


@pytest.mark.parametrize("bad", [None, [], "text", 3])
def test_non_mapping_base_raises_type_error(bad: object) -> None:
    with pytest.raises(TypeError, match="base must be a Mapping"):
        deep_merge(bad, {})  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [None, [("a", 1)], "text", 3])
def test_non_mapping_override_raises_type_error(bad: object) -> None:
    with pytest.raises(TypeError, match="override must be a Mapping"):
        deep_merge({}, bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [None, 1, ["replace"]])
def test_non_string_policy_raises_type_error(bad: object) -> None:
    with pytest.raises(TypeError, match="list_policy must be a str"):
        deep_merge({}, {}, list_policy=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", ["", "Replace", "append", "union"])
def test_unknown_policy_raises_value_error(bad: str) -> None:
    with pytest.raises(ValueError, match="unknown list_policy"):
        deep_merge({}, {}, list_policy=bad)  # type: ignore[arg-type]


def test_invalid_policy_checked_before_inputs() -> None:
    with pytest.raises(ValueError):
        deep_merge(None, {}, list_policy="nope")  # type: ignore[arg-type]


def test_keyword_only_policy() -> None:
    with pytest.raises(TypeError):
        deep_merge({}, {}, "concat")  # type: ignore[misc]
