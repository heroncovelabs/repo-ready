"""Tests for the layered INI section merger."""

from __future__ import annotations

import copy

import pytest

from repo_ready.ini_section_merger_c23p1 import (
    IniMergeResult,
    OverrideViolation,
    merge_ini_layers,
)


def test_later_layer_wins_and_provenance_is_recorded() -> None:
    result = merge_ini_layers(
        [
            ("base", {"db": {"host": "a", "port": "1"}}),
            ("prod", {"db": {"host": "b"}, "log": {"level": "warn"}}),
        ]
    )
    assert result.sections == {
        "db": {"host": "b", "port": "1"},
        "log": {"level": "warn"},
    }
    assert result.section_layers == {"db": ("base", "prod"), "log": ("prod",)}
    assert result.key_sources == {
        "db": {"host": "prod", "port": "base"},
        "log": {"level": "prod"},
    }
    assert result.violations == ()


def test_no_layers_gives_empty_result() -> None:
    assert merge_ini_layers([]) == IniMergeResult({}, {}, {}, ())


def test_empty_sections_and_values_are_preserved() -> None:
    result = merge_ini_layers([("a", {"empty": {}, "s": {"k": ""}}), ("b", {})])
    assert result.sections == {"empty": {}, "s": {"k": ""}}
    assert result.section_layers == {"empty": ("a",), "s": ("a",)}
    assert result.key_sources == {"empty": {}, "s": {"k": "a"}}


def test_names_are_case_sensitive_and_default_is_ordinary() -> None:
    result = merge_ini_layers(
        [("a", {"DEFAULT": {"k": "1"}, "s": {"K": "2", "k": "3"}})]
    )
    assert result.sections == {"DEFAULT": {"k": "1"}, "s": {"K": "2", "k": "3"}}


def test_output_order_is_sorted() -> None:
    result = merge_ini_layers([("a", {"z": {"b": "1", "a": "2"}, "m": {}})])
    assert list(result.sections) == ["m", "z"]
    assert list(result.section_layers) == ["m", "z"]
    assert list(result.key_sources) == ["m", "z"]
    assert list(result.sections["z"]) == ["a", "b"]
    assert list(result.key_sources["z"]) == ["a", "b"]


def test_protected_override_is_flagged_and_still_merged() -> None:
    result = merge_ini_layers(
        [("base", {"s": {"k": "1"}}), ("top", {"s": {"k": "2"}})],
        [("s", "k")],
    )
    assert result.sections == {"s": {"k": "2"}}
    assert result.key_sources == {"s": {"k": "top"}}
    assert result.violations == (
        OverrideViolation("s", "k", "top", "base", "1", "2"),
    )


def test_first_definition_and_same_value_are_not_violations() -> None:
    result = merge_ini_layers(
        [("a", {"s": {}}), ("b", {"s": {"k": "1"}}), ("c", {"s": {"k": "1"}})],
        [("s", "k"), ("missing", "k")],
    )
    assert result.violations == ()
    assert result.key_sources == {"s": {"k": "c"}}


def test_protection_applies_only_to_the_named_section() -> None:
    result = merge_ini_layers(
        [("a", {"other": {"k": "1"}}), ("b", {"other": {"k": "2"}})],
        [("s", "k")],
    )
    assert result.violations == ()


def test_violations_are_ordered_by_layer_then_section_then_key() -> None:
    protected = {("b", "x"), ("a", "y"), ("a", "x")}
    result = merge_ini_layers(
        [
            ("one", {"b": {"x": "0"}, "a": {"y": "0", "x": "0"}}),
            ("two", {"b": {"x": "1"}, "a": {"y": "1"}}),
            ("three", {"a": {"x": "2", "y": "2"}}),
        ],
        protected,
    )
    assert result.violations == (
        OverrideViolation("a", "y", "two", "one", "0", "1"),
        OverrideViolation("b", "x", "two", "one", "0", "1"),
        OverrideViolation("a", "x", "three", "one", "0", "2"),
        OverrideViolation("a", "y", "three", "two", "1", "2"),
    )


def test_inputs_are_not_modified_or_shared() -> None:
    layers = [("a", {"s": {"k": "1"}}), ("b", {"s": {"j": "2"}})]
    original = copy.deepcopy(layers)
    result = merge_ini_layers(layers)
    result.sections["s"]["k"] = "changed"
    assert layers == original


@pytest.mark.parametrize(
    "layers",
    [
        None,
        "layers",
        {"a": {}},
        ["ab"],
        [(1, {})],
        [("a", [])],
        [("a", {1: {}})],
        [("a", {"s": "k=v"})],
        [("a", {"s": {1: "v"}})],
        [("a", {"s": {"k": 1}})],
        [("a", {"s": {"k": None}})],
    ],
)
def test_wrong_types_raise_type_error(layers: object) -> None:
    with pytest.raises(TypeError):
        merge_ini_layers(layers)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "layers",
    [
        [("a",)],
        [("a", {}, {})],
        [("", {})],
        [("a", {"": {}})],
        [("a", {"s": {"": "v"}})],
        [("a", {}), ("a", {})],
    ],
)
def test_invalid_values_raise_value_error(layers: list) -> None:
    with pytest.raises(ValueError):
        merge_ini_layers(layers)


@pytest.mark.parametrize("protected", [None, "s.k", 1, ["sk"], [("s", 1)]])
def test_wrongly_typed_protected_keys_raise_type_error(protected: object) -> None:
    with pytest.raises(TypeError):
        merge_ini_layers([], protected)  # type: ignore[arg-type]


@pytest.mark.parametrize("protected", [[("s",)], [("s", "k", "x")], [("", "k")]])
def test_invalid_protected_keys_raise_value_error(protected: list) -> None:
    with pytest.raises(ValueError):
        merge_ini_layers([], protected)
