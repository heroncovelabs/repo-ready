import math

import pytest

from repo_ready.d28b_config_merge_157 import (
    ConfigLayer,
    ConfigMergeError,
    MergeResult,
    merge_layers,
)


def test_no_layers_yields_empty_result():
    assert merge_layers([]) == MergeResult(config={}, provenance={})


def test_single_layer_records_every_leaf():
    result = merge_layers([ConfigLayer("base", {"a": 1, "b": {"c": "x"}})])
    assert result.config == {"a": 1, "b": {"c": "x"}}
    assert result.provenance == {"a": "base", "b.c": "base"}


def test_later_layers_override_and_nested_objects_merge():
    base = ConfigLayer("base", {"db": {"host": "localhost", "port": 5432}, "debug": False})
    prod = ConfigLayer("prod", {"db": {"host": "db.internal"}, "debug": True})
    result = merge_layers([base, prod])
    assert result.config == {
        "db": {"host": "db.internal", "port": 5432},
        "debug": True,
    }
    assert result.provenance == {
        "db.host": "prod",
        "db.port": "base",
        "debug": "prod",
    }


def test_lists_are_replaced_not_concatenated():
    result = merge_layers(
        [ConfigLayer("a", {"tags": [1, 2]}), ConfigLayer("b", {"tags": [3]})]
    )
    assert result.config == {"tags": [3]}
    assert result.provenance == {"tags": "b"}


def test_scalar_replacing_object_drops_nested_provenance():
    result = merge_layers(
        [ConfigLayer("a", {"x": {"y": 1, "z": 2}}), ConfigLayer("b", {"x": None})]
    )
    assert result.config == {"x": None}
    assert result.provenance == {"x": "b"}


def test_object_replacing_scalar():
    result = merge_layers(
        [ConfigLayer("a", {"x": 5}), ConfigLayer("b", {"x": {"y": 1}})]
    )
    assert result.config == {"x": {"y": 1}}
    assert result.provenance == {"x.y": "b"}


def test_empty_object_is_a_leaf_and_merging_it_is_a_no_op():
    result = merge_layers(
        [ConfigLayer("a", {"x": {}, "y": {"k": 1}}), ConfigLayer("b", {"x": {}, "y": {}})]
    )
    assert result.config == {"x": {}, "y": {"k": 1}}
    assert result.provenance == {"x": "a", "y.k": "a"}


def test_empty_object_becoming_branch_loses_leaf_provenance():
    result = merge_layers(
        [ConfigLayer("a", {"x": {}}), ConfigLayer("b", {"x": {"y": 1}})]
    )
    assert result.provenance == {"x.y": "b"}


def test_output_is_sorted_deterministically():
    result = merge_layers(
        [ConfigLayer("a", {"z": 1, "a": {"y": 2, "b": 3}}), ConfigLayer("b", {"m": 0})]
    )
    assert list(result.config) == ["a", "m", "z"]
    assert list(result.config["a"]) == ["b", "y"]
    assert list(result.provenance) == ["a.b", "a.y", "m", "z"]


def test_inputs_are_not_mutated_or_aliased():
    nested = {"k": [1, {"n": 2}]}
    base = {"x": nested}
    result = merge_layers([ConfigLayer("a", base), ConfigLayer("b", {"x": {"j": 1}})])
    result.config["x"]["k"][1]["n"] = 99
    assert base == {"x": {"k": [1, {"n": 2}]}}
    assert "j" not in nested


def test_boundary_values_are_accepted():
    data = {"big": 2**63, "neg": -1.5e308, "empty": "", "zero": 0, "flag": False}
    assert merge_layers([ConfigLayer("a", data)]).config == dict(sorted(data.items()))


def test_schema_allows_exact_and_ancestor_paths():
    layer = ConfigLayer("a", {"db": {"host": "h", "opts": {"ssl": True}}, "name": "n"})
    result = merge_layers([layer], allowed_keys=["db.host", "db.opts", "name"])
    assert result.provenance == {"db.host": "a", "db.opts.ssl": "a", "name": "a"}


def test_schema_rejects_unknown_key():
    layer = ConfigLayer("a", {"db": {"hots": "h"}})
    with pytest.raises(ConfigMergeError, match="db.hots"):
        merge_layers([layer], allowed_keys=["db.host"])


def test_empty_schema_rejects_any_key_but_allows_empty_config():
    assert merge_layers([ConfigLayer("a", {})], allowed_keys=[]).config == {}
    with pytest.raises(ConfigMergeError):
        merge_layers([ConfigLayer("a", {"x": 1})], allowed_keys=[])


@pytest.mark.parametrize("schema", ["db.host", [""], ["db..host"], [1]])
def test_invalid_schema(schema):
    with pytest.raises(ConfigMergeError):
        merge_layers([], allowed_keys=schema)


@pytest.mark.parametrize("name", ["", "   ", None, 3])
def test_invalid_layer_name(name):
    with pytest.raises(ConfigMergeError, match="name"):
        ConfigLayer(name, {})


@pytest.mark.parametrize("data", [None, [], "{}", 1])
def test_layer_data_must_be_mapping(data):
    with pytest.raises(ConfigMergeError, match="mapping"):
        ConfigLayer("a", data)


@pytest.mark.parametrize(
    "data",
    [
        {1: "x"},
        {"": "x"},
        {"a.b": 1},
        {"a": {"b": {2: 1}}},
        {"a": math.nan},
        {"a": [math.inf]},
        {"a": (1, 2)},
        {"a": {1, 2}},
        {"a": b"bytes"},
        {"a": [object()]},
    ],
)
def test_malformed_layer_data(data):
    with pytest.raises(ConfigMergeError):
        ConfigLayer("a", data)


def test_duplicate_layer_names_rejected():
    with pytest.raises(ConfigMergeError, match="duplicate"):
        merge_layers([ConfigLayer("a", {}), ConfigLayer("a", {})])


@pytest.mark.parametrize("layers", [None, "abc", {"a": 1}, [{"a": 1}]])
def test_layers_must_be_sequence_of_config_layers(layers):
    with pytest.raises(ConfigMergeError):
        merge_layers(layers)


def test_error_is_value_error():
    assert issubclass(ConfigMergeError, ValueError)
