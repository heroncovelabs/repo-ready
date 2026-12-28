from __future__ import annotations

import json

import pytest

from repo_ready.d28b_config_merge_057 import (
    ConfigLayer,
    ConfigMergeError,
    LayerError,
    MergedConfig,
    SchemaError,
    merge_layers,
    validate_schema,
)


def layer(name, data):
    return ConfigLayer(name=name, data=data)


# --- ConfigLayer validation -------------------------------------------------


def test_layer_accepts_json_like_data():
    item = layer("base", {"a": 1, "b": [1, "x", None], "c": {"d": True, "e": 1.5}})
    assert item.name == "base"


@pytest.mark.parametrize("name", ["", None, 3])
def test_layer_rejects_bad_name(name):
    with pytest.raises(LayerError, match="layer name"):
        ConfigLayer(name=name, data={})


@pytest.mark.parametrize("data", [None, [], "x", 1])
def test_layer_rejects_non_mapping_data(data):
    with pytest.raises(LayerError, match="must be a mapping"):
        ConfigLayer(name="base", data=data)


@pytest.mark.parametrize("key", ["", 1, "a.b"])
def test_layer_rejects_invalid_keys(key):
    with pytest.raises(LayerError, match="invalid key"):
        ConfigLayer(name="base", data={key: 1})


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_layer_rejects_non_finite_floats(value):
    with pytest.raises(LayerError, match="non-finite"):
        ConfigLayer(name="base", data={"a": value})


@pytest.mark.parametrize("value", [(1, 2), {1, 2}, object(), b"x"])
def test_layer_rejects_unsupported_values(value):
    with pytest.raises(LayerError, match="unsupported value"):
        ConfigLayer(name="base", data={"a": value})


def test_layer_rejects_unsupported_value_nested_in_list_and_mapping():
    with pytest.raises(LayerError, match="at a.b"):
        ConfigLayer(name="base", data={"a": {"b": [object()]}})


def test_layer_rejects_excessive_nesting():
    data: dict = {}
    cursor = data
    for _ in range(70):
        cursor["x"] = {}
        cursor = cursor["x"]
    with pytest.raises(LayerError, match="nesting deeper"):
        ConfigLayer(name="base", data=data)


def test_layer_is_frozen():
    item = layer("base", {"a": 1})
    with pytest.raises(AttributeError):
        item.name = "other"  # type: ignore[misc]


# --- merge_layers: happy paths ----------------------------------------------


def test_merge_no_layers_returns_empty_result():
    result = merge_layers([])
    assert result == MergedConfig(values={}, provenance={}, layers=())


def test_merge_single_layer():
    result = merge_layers([layer("base", {"b": 2, "a": 1})])
    assert result.values == {"a": 1, "b": 2}
    assert result.provenance == {"a": "base", "b": "base"}
    assert result.layers == ("base",)


def test_later_layer_overrides_scalar():
    result = merge_layers(
        [layer("base", {"port": 80}), layer("local", {"port": 8080})]
    )
    assert result.values == {"port": 8080}
    assert result.provenance == {"port": "local"}


def test_deep_merge_keeps_sibling_keys_and_tracks_leaf_provenance():
    result = merge_layers(
        [
            layer("base", {"server": {"host": "a", "port": 1}}),
            layer("env", {"server": {"port": 2, "tls": True}}),
        ]
    )
    assert result.values == {"server": {"host": "a", "port": 2, "tls": True}}
    assert result.provenance == {
        "server.host": "base",
        "server.port": "env",
        "server.tls": "env",
    }


def test_lists_are_replaced_not_concatenated():
    result = merge_layers(
        [layer("base", {"tags": [1, 2, 3]}), layer("env", {"tags": [9]})]
    )
    assert result.values == {"tags": [9]}
    assert result.provenance == {"tags": "env"}


def test_three_layers_apply_in_order():
    result = merge_layers(
        [
            layer("a", {"k": {"x": 1, "y": 1}}),
            layer("b", {"k": {"y": 2}}),
            layer("c", {"k": {"z": 3}}),
        ]
    )
    assert result.values == {"k": {"x": 1, "y": 2, "z": 3}}
    assert result.provenance == {"k.x": "a", "k.y": "b", "k.z": "c"}
    assert result.layers == ("a", "b", "c")


def test_empty_layer_data_changes_nothing():
    result = merge_layers([layer("base", {"a": 1}), layer("empty", {})])
    assert result.values == {"a": 1}
    assert result.provenance == {"a": "base"}


def test_empty_mapping_value_is_a_leaf_with_provenance():
    result = merge_layers([layer("base", {"a": {}})])
    assert result.values == {"a": {}}
    assert result.provenance == {"a": "base"}


def test_empty_mapping_does_not_wipe_existing_children():
    result = merge_layers([layer("base", {"a": {"x": 1}}), layer("env", {"a": {}})])
    assert result.values == {"a": {"x": 1}}
    assert result.provenance == {"a.x": "base"}


def test_scalar_replaced_by_mapping():
    result = merge_layers([layer("base", {"a": 1}), layer("env", {"a": {"x": 2}})])
    assert result.values == {"a": {"x": 2}}
    assert result.provenance == {"a.x": "env"}


def test_mapping_replaced_by_scalar_drops_child_provenance():
    result = merge_layers([layer("base", {"a": {"x": 1}}), layer("env", {"a": 5})])
    assert result.values == {"a": 5}
    assert result.provenance == {"a": "env"}


def test_mapping_replaced_by_list_drops_child_provenance():
    result = merge_layers([layer("base", {"a": {"x": 1}}), layer("env", {"a": [1]})])
    assert result.values == {"a": [1]}
    assert result.provenance == {"a": "env"}


def test_null_overrides_value():
    result = merge_layers([layer("base", {"a": 1}), layer("env", {"a": None})])
    assert result.values == {"a": None}
    assert result.provenance == {"a": "env"}


def test_falsy_values_override_correctly():
    result = merge_layers(
        [
            layer("base", {"n": 5, "b": True, "s": "x", "l": [1]}),
            layer("env", {"n": 0, "b": False, "s": "", "l": []}),
        ]
    )
    assert result.values == {"n": 0, "b": False, "s": "", "l": []}
    assert result.provenance == {"b": "env", "l": "env", "n": "env", "s": "env"}


def test_boolean_and_integer_values_are_kept_distinct():
    result = merge_layers([layer("base", {"flag": True, "count": 1})])
    assert result.values["flag"] is True
    assert result.values["count"] == 1


def test_boundary_integers_and_floats():
    big = 10**30
    result = merge_layers([layer("base", {"big": big, "neg": -1, "zero": 0, "f": 0.0})])
    assert result.values == {"big": big, "neg": -1, "zero": 0, "f": 0.0}


def test_deeply_nested_merge_at_max_depth_is_allowed():
    data: dict = {}
    cursor = data
    for _ in range(10):
        cursor["x"] = {}
        cursor = cursor["x"]
    cursor["leaf"] = 1
    result = merge_layers([layer("base", data)])
    assert result.provenance == {".".join(["x"] * 10 + ["leaf"]): "base"}


# --- determinism and isolation ----------------------------------------------


def test_output_keys_are_sorted_at_every_level():
    result = merge_layers(
        [layer("base", {"z": {"b": 1, "a": 2}, "a": 0, "m": 3})]
    )
    assert list(result.values) == ["a", "m", "z"]
    assert list(result.values["z"]) == ["a", "b"]
    assert list(result.provenance) == ["a", "m", "z.a", "z.b"]


def test_same_input_gives_same_serialized_output():
    layers = [
        layer("base", {"b": {"y": 1, "x": 2}, "a": [3]}),
        layer("env", {"b": {"x": 5}}),
    ]
    first = json.dumps(merge_layers(layers).values)
    second = json.dumps(merge_layers(layers).values)
    assert first == second == '{"a": [3], "b": {"x": 5, "y": 1}}'


def test_result_does_not_alias_input_data():
    nested = {"inner": {"items": [1, 2]}}
    item = layer("base", nested)
    result = merge_layers([item])
    result.values["inner"]["items"].append(99)
    assert nested == {"inner": {"items": [1, 2]}}


def test_merging_does_not_mutate_layers():
    base = {"a": {"x": 1}}
    override = {"a": {"y": 2}}
    merge_layers([layer("base", base), layer("env", override)])
    assert base == {"a": {"x": 1}}
    assert override == {"a": {"y": 2}}


def test_result_is_stable_across_layer_objects_with_same_data():
    first = merge_layers([layer("base", {"a": 1}), layer("env", {"b": 2})])
    second = merge_layers([layer("base", {"a": 1}), layer("env", {"b": 2})])
    assert first == second


# --- merge_layers: errors ----------------------------------------------------


def test_duplicate_layer_names_are_rejected():
    with pytest.raises(LayerError, match="duplicate layer name 'base'"):
        merge_layers([layer("base", {"a": 1}), layer("base", {"b": 2})])


def test_non_config_layer_is_rejected():
    with pytest.raises(LayerError, match="expected ConfigLayer, got dict"):
        merge_layers([{"name": "base", "data": {}}])  # type: ignore[list-item]


def test_layer_data_mutated_after_construction_is_revalidated():
    data: dict = {"a": 1}
    item = layer("base", data)
    data["bad"] = (1, 2)
    with pytest.raises(LayerError, match="unsupported value"):
        merge_layers([item])


def test_layer_errors_are_config_merge_errors():
    with pytest.raises(ConfigMergeError):
        merge_layers([layer("base", {}), layer("base", {})])


# --- validate_schema ---------------------------------------------------------


def test_schema_accepts_matching_values():
    validate_schema({"name": "x", "port": 1}, {"name": str, "port": int})


def test_schema_allows_missing_keys():
    validate_schema({}, {"name": str})


def test_schema_unknown_key_is_rejected():
    with pytest.raises(SchemaError, match="unknown key 'extra'"):
        validate_schema({"extra": 1}, {"name": str})


def test_schema_wrong_type_is_rejected():
    with pytest.raises(SchemaError, match="'port' must be int, got str"):
        validate_schema({"port": "80"}, {"port": int})


def test_schema_bool_does_not_satisfy_int():
    with pytest.raises(SchemaError, match="must be int, got bool"):
        validate_schema({"port": True}, {"port": int})


def test_schema_bool_satisfies_bool_and_tuple_with_bool():
    validate_schema({"a": True}, {"a": bool})
    validate_schema({"a": True}, {"a": (int, bool)})


def test_schema_tuple_of_types_message_lists_all_types():
    with pytest.raises(SchemaError, match="must be str or int, got float"):
        validate_schema({"a": 1.0}, {"a": (str, int)})


def test_schema_none_value_requires_nonetype_entry():
    with pytest.raises(SchemaError, match="must be str, got NoneType"):
        validate_schema({"a": None}, {"a": str})
    validate_schema({"a": None}, {"a": (str, type(None))})


def test_nested_schema_is_validated_recursively():
    schema = {"server": {"host": str, "port": int}}
    validate_schema({"server": {"host": "h", "port": 1}}, schema)
    with pytest.raises(SchemaError, match="unknown key 'server.tls'"):
        validate_schema({"server": {"tls": True}}, schema)


def test_nested_schema_requires_object_value():
    with pytest.raises(SchemaError, match="'server' must be an object"):
        validate_schema({"server": 1}, {"server": {"host": str}})


def test_schema_checks_run_in_sorted_key_order():
    with pytest.raises(SchemaError, match="unknown key 'a'"):
        validate_schema({"b": 1, "a": 1}, {"b": int})


def test_schema_must_be_mapping():
    with pytest.raises(SchemaError, match="schema must be a mapping"):
        validate_schema({}, [("a", int)])  # type: ignore[arg-type]


def test_values_must_be_mapping():
    with pytest.raises(SchemaError, match="values must be a mapping"):
        validate_schema([], {"a": int})  # type: ignore[arg-type]


@pytest.mark.parametrize("spec", ["str", 1, None, (), (str, "int"), [str]])
def test_invalid_schema_entries_are_rejected(spec):
    with pytest.raises(SchemaError, match="invalid schema entry for 'a'"):
        validate_schema({}, {"a": spec})


def test_invalid_nested_schema_entry_reports_dotted_path():
    with pytest.raises(SchemaError, match="invalid schema entry for 'a.b'"):
        validate_schema({}, {"a": {"b": "int"}})


@pytest.mark.parametrize("key", ["", 1])
def test_schema_keys_must_be_non_empty_strings(key):
    with pytest.raises(SchemaError, match="schema key"):
        validate_schema({}, {key: int})


def test_merge_layers_applies_schema_to_merged_result():
    merged = merge_layers(
        [layer("base", {"port": 80}), layer("env", {"port": 8080})],
        schema={"port": int},
    )
    assert merged.values == {"port": 8080}


def test_merge_layers_schema_failure_is_raised():
    with pytest.raises(SchemaError, match="unknown key 'extra'"):
        merge_layers([layer("base", {"extra": 1})], schema={"port": int})


def test_merge_layers_schema_uses_merged_type():
    # The base value is an int but the override replaces it with a string.
    with pytest.raises(SchemaError, match="'port' must be int, got str"):
        merge_layers(
            [layer("base", {"port": 1}), layer("env", {"port": "80"})],
            schema={"port": int},
        )


def test_merge_layers_with_empty_schema_rejects_any_key():
    with pytest.raises(SchemaError, match="unknown key"):
        merge_layers([layer("base", {"a": 1})], schema={})


def test_merge_layers_with_empty_schema_and_no_keys_passes():
    merged = merge_layers([layer("base", {})], schema={})
    assert merged.values == {}


def test_schema_errors_are_config_merge_errors():
    with pytest.raises(ConfigMergeError):
        validate_schema({"x": 1}, {})
