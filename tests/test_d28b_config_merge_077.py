"""Tests for repo_ready.d28b_config_merge_077 (variant d28b-077)."""

from __future__ import annotations

import pytest

from repo_ready.d28b_config_merge_077 import (
    ConfigLayer,
    ConfigMergeError,
    MergeResult,
    layer_from_json,
    merge_layers,
)


def test_empty_layer_list_yields_empty_result() -> None:
    result = merge_layers([])
    assert result == MergeResult(config={}, provenance={})


def test_empty_layers_yield_empty_result() -> None:
    result = merge_layers([ConfigLayer("a", {}), ConfigLayer("b", {})])
    assert result.config == {}
    assert result.provenance == {}


def test_single_layer_is_copied_with_provenance() -> None:
    result = merge_layers([ConfigLayer("defaults", {"port": 80, "db": {"host": "x"}})])
    assert result.config == {"db": {"host": "x"}, "port": 80}
    assert result.provenance == {"db.host": "defaults", "port": "defaults"}


def test_later_layers_win_and_nested_mappings_merge() -> None:
    defaults = ConfigLayer(
        "defaults", {"server": {"host": "0.0.0.0", "port": 80}, "debug": False}
    )
    env = ConfigLayer("env", {"server": {"port": 8080}, "debug": True})
    result = merge_layers([defaults, env])
    assert result.config == {
        "debug": True,
        "server": {"host": "0.0.0.0", "port": 8080},
    }
    assert result.provenance == {
        "debug": "env",
        "server.host": "defaults",
        "server.port": "env",
    }
    assert result.source_of("server.port") == "env"


def test_lists_are_replaced_not_concatenated() -> None:
    result = merge_layers(
        [ConfigLayer("a", {"tags": [1, 2]}), ConfigLayer("b", {"tags": [3]})]
    )
    assert result.config == {"tags": [3]}
    assert result.provenance == {"tags": "b"}


def test_null_overrides_scalar() -> None:
    result = merge_layers([ConfigLayer("a", {"x": 1}), ConfigLayer("b", {"x": None})])
    assert result.config == {"x": None}
    assert result.provenance == {"x": "b"}


def test_empty_mapping_is_a_leaf_until_filled() -> None:
    empty = merge_layers([ConfigLayer("a", {"opts": {}})])
    assert empty.config == {"opts": {}}
    assert empty.provenance == {"opts": "a"}

    filled = merge_layers(
        [ConfigLayer("a", {"opts": {}}), ConfigLayer("b", {"opts": {"k": 1}})]
    )
    assert filled.config == {"opts": {"k": 1}}
    assert filled.provenance == {"opts.k": "b"}

    kept = merge_layers(
        [ConfigLayer("a", {"opts": {"k": 1}}), ConfigLayer("b", {"opts": {}})]
    )
    assert kept.config == {"opts": {"k": 1}}
    assert kept.provenance == {"opts.k": "a"}


def test_output_is_sorted_deterministically() -> None:
    layers = [
        ConfigLayer("one", {"z": 1, "a": {"y": 2, "b": 3}}),
        ConfigLayer("two", {"m": 4}),
    ]
    first = merge_layers(layers)
    second = merge_layers(list(layers))
    assert list(first.config) == ["a", "m", "z"]
    assert list(first.config["a"]) == ["b", "y"]
    assert list(first.provenance) == ["a.b", "a.y", "m", "z"]
    assert first == second


def test_inputs_are_not_mutated() -> None:
    base = {"a": {"b": [1, {"c": 2}]}}
    override = {"a": {"d": 3}}
    result = merge_layers([ConfigLayer("x", base), ConfigLayer("y", override)])
    result.config["a"]["b"][1]["c"] = 99
    assert base == {"a": {"b": [1, {"c": 2}]}}
    assert override == {"a": {"d": 3}}


def test_boundary_values_are_preserved() -> None:
    data = {"big": 2**63, "neg": -1.5e308, "empty": "", "zero": 0, "flag": False}
    result = merge_layers([ConfigLayer("a", data)])
    assert result.config == data


def test_source_of_unknown_path_raises_key_error() -> None:
    result = merge_layers([ConfigLayer("a", {"x": {"y": 1}})])
    with pytest.raises(KeyError, match="x"):
        result.source_of("x")


@pytest.mark.parametrize(
    ("first", "second"),
    [({"x": 1}, {"x": {"y": 1}}), ({"x": {"y": 1}}, {"x": 1})],
)
def test_mapping_scalar_conflict_raises(first: dict, second: dict) -> None:
    with pytest.raises(ConfigMergeError, match="'b'.*'x'"):
        merge_layers([ConfigLayer("a", first), ConfigLayer("b", second)])


def test_schema_accepts_known_keys() -> None:
    schema = {"server": {"host": None, "port": None}, "debug": None}
    result = merge_layers(
        [ConfigLayer("a", {"server": {"port": 1}}), ConfigLayer("b", {"debug": True})],
        schema=schema,
    )
    assert result.config == {"debug": True, "server": {"port": 1}}


def test_schema_leaf_allows_any_value() -> None:
    result = merge_layers([ConfigLayer("a", {"extra": {"any": [1]}})], {"extra": None})
    assert result.config == {"extra": {"any": [1]}}


def test_schema_rejects_unknown_nested_key() -> None:
    schema = {"server": {"host": None}}
    layers = [
        ConfigLayer("ok", {"server": {"host": "h"}}),
        ConfigLayer("bad", {"server": {"prot": 1}}),
    ]
    with pytest.raises(ConfigMergeError, match="'bad'.*'server.prot'"):
        merge_layers(layers, schema=schema)


def test_schema_rejects_scalar_where_section_expected() -> None:
    with pytest.raises(ConfigMergeError, match="'server' must be a mapping"):
        merge_layers([ConfigLayer("a", {"server": 1})], {"server": {"host": None}})


@pytest.mark.parametrize(
    "schema",
    [[], {"": None}, {"a.b": None}, {1: None}, {"a": 5}, {"a": {"b": "x"}}],
)
def test_malformed_schema_raises(schema: object) -> None:
    with pytest.raises(ConfigMergeError, match="schema"):
        merge_layers([], schema=schema)  # type: ignore[arg-type]


@pytest.mark.parametrize("name", ["", "   ", None, 3])
def test_invalid_layer_name_raises(name: object) -> None:
    with pytest.raises(ConfigMergeError, match="layer name"):
        ConfigLayer(name, {})  # type: ignore[arg-type]


@pytest.mark.parametrize("data", [None, [], "x", 1])
def test_non_mapping_layer_data_raises(data: object) -> None:
    with pytest.raises(ConfigMergeError, match="must be a mapping"):
        ConfigLayer("a", data)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"": 1}, "non-empty strings"),
        ({1: 1}, "non-empty strings"),
        ({"a.b": 1}, "must not contain"),
        ({"a": {"b": float("nan")}}, "non-finite number at 'a.b'"),
        ({"a": float("inf")}, "non-finite"),
        ({"a": (1, 2)}, "unsupported value type tuple"),
        ({"a": [1, {2}]}, "unsupported value type set"),
        ({"a": b"x"}, "unsupported value type bytes"),
    ],
)
def test_malformed_layer_values_raise(data: dict, message: str) -> None:
    with pytest.raises(ConfigMergeError, match=message):
        ConfigLayer("a", data)


def test_duplicate_layer_names_raise() -> None:
    with pytest.raises(ConfigMergeError, match="duplicate layer name 'a'"):
        merge_layers([ConfigLayer("a", {}), ConfigLayer("a", {})])


@pytest.mark.parametrize("layers", ["abc", None, {"a": 1}, [{"a": 1}]])
def test_invalid_layers_argument_raises(layers: object) -> None:
    with pytest.raises(ConfigMergeError, match="ConfigLayer"):
        merge_layers(layers)  # type: ignore[arg-type]


def test_layer_from_json_parses_object() -> None:
    layer = layer_from_json("file", '{"a": {"b": [1, 2.5, null, true]}}')
    assert layer == ConfigLayer("file", {"a": {"b": [1, 2.5, None, True]}})


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "invalid JSON"),
        ("{", "invalid JSON"),
        ('{"a": NaN}', "invalid JSON.*NaN"),
        ("[1, 2]", "must be an object"),
        ("3", "must be an object"),
    ],
)
def test_layer_from_json_rejects_malformed_text(text: str, message: str) -> None:
    with pytest.raises(ConfigMergeError, match=message):
        layer_from_json("file", text)


def test_layer_from_json_rejects_non_string() -> None:
    with pytest.raises(ConfigMergeError, match="must be a string"):
        layer_from_json("file", b"{}")  # type: ignore[arg-type]
