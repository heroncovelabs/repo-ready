import unittest
from types import MappingProxyType

from repo_ready.d28b_config_merge_037 import (
    MAX_DEPTH,
    PATH_SEPARATOR,
    ConfigInputError,
    ConfigLayer,
    ConfigSchemaError,
    ConfigError,
    MergeResult,
    merge_layers,
    parse_layer_json,
    validate_against_schema,
)


def layer(name, data):
    return ConfigLayer(name=name, data=data)


class TestEmptyInputs(unittest.TestCase):
    def test_no_layers_gives_empty_result(self):
        result = merge_layers([])
        self.assertEqual(result.values, {})
        self.assertEqual(dict(result.provenance), {})

    def test_empty_layer_data_contributes_nothing(self):
        result = merge_layers([layer("a", {}), layer("b", {"x": 1})])
        self.assertEqual(result.values, {"x": 1})
        self.assertEqual(dict(result.provenance), {"x": "b"})

    def test_empty_nested_mapping_is_a_leaf(self):
        result = merge_layers([layer("a", {"x": {}})])
        self.assertEqual(result.values, {"x": {}})
        self.assertEqual(dict(result.provenance), {"x": "a"})

    def test_empty_string_and_empty_list_are_values(self):
        result = merge_layers([layer("a", {"s": "", "l": []})])
        self.assertEqual(result.values, {"s": "", "l": []})
        self.assertEqual(dict(result.provenance), {"s": "a", "l": "a"})

    def test_default_layer_data_is_empty(self):
        self.assertEqual(ConfigLayer(name="a").data, {})


class TestHappyPath(unittest.TestCase):
    def test_later_layer_overrides_scalar(self):
        result = merge_layers([layer("base", {"port": 80}), layer("env", {"port": 8080})])
        self.assertEqual(result.values, {"port": 8080})
        self.assertEqual(dict(result.provenance), {"port": "env"})

    def test_nested_mappings_merge_recursively(self):
        result = merge_layers(
            [
                layer("base", {"db": {"host": "a", "port": 1}}),
                layer("local", {"db": {"port": 2}}),
            ]
        )
        self.assertEqual(result.values, {"db": {"host": "a", "port": 2}})
        self.assertEqual(
            dict(result.provenance), {"db.host": "base", "db.port": "local"}
        )

    def test_lists_are_replaced_not_concatenated(self):
        result = merge_layers([layer("a", {"xs": [1, 2]}), layer("b", {"xs": [3]})])
        self.assertEqual(result.values, {"xs": [3]})
        self.assertEqual(dict(result.provenance), {"xs": "b"})

    def test_list_elements_get_no_provenance_of_their_own(self):
        result = merge_layers([layer("a", {"xs": [{"k": 1}]})])
        self.assertEqual(dict(result.provenance), {"xs": "a"})

    def test_mapping_replaced_by_scalar_drops_old_subpaths(self):
        result = merge_layers(
            [layer("a", {"x": {"p": 1, "q": 2}}), layer("b", {"x": 5})]
        )
        self.assertEqual(result.values, {"x": 5})
        self.assertEqual(dict(result.provenance), {"x": "b"})

    def test_scalar_replaced_by_mapping_records_new_leaves(self):
        result = merge_layers([layer("a", {"x": 5}), layer("b", {"x": {"p": 1}})])
        self.assertEqual(result.values, {"x": {"p": 1}})
        self.assertEqual(dict(result.provenance), {"x.p": "b"})

    def test_nonempty_mapping_replaces_empty_mapping_leaf(self):
        result = merge_layers([layer("a", {"x": {}}), layer("b", {"x": {"p": 1}})])
        self.assertEqual(dict(result.provenance), {"x.p": "b"})

    def test_empty_mapping_replaces_nonempty_mapping(self):
        result = merge_layers([layer("a", {"x": {"p": 1}}), layer("b", {"x": {}})])
        self.assertEqual(result.values, {"x": {}})
        self.assertEqual(dict(result.provenance), {"x": "b"})

    def test_single_layer_is_copied_not_aliased(self):
        source = {"x": {"y": [1]}}
        result = merge_layers([layer("a", source)])
        source["x"]["y"].append(2)
        self.assertEqual(result.values, {"x": {"y": [1]}})

    def test_config_layer_copies_input_data(self):
        source = {"x": [1]}
        lay = layer("a", source)
        source["x"].append(2)
        self.assertEqual(lay.data, {"x": [1]})

    def test_result_is_typed_merge_result(self):
        result = merge_layers([layer("a", {"x": 1})])
        self.assertIsInstance(result, MergeResult)

    def test_provenance_is_read_only(self):
        result = merge_layers([layer("a", {"x": 1})])
        self.assertIsInstance(result.provenance, MappingProxyType)
        with self.assertRaises(TypeError):
            result.provenance["y"] = "b"

    def test_values_are_not_shared_between_calls(self):
        first = merge_layers([layer("a", {"x": {"y": 1}})])
        first.values["x"]["y"] = 99
        second = merge_layers([layer("a", {"x": {"y": 1}})])
        self.assertEqual(second.values, {"x": {"y": 1}})

    def test_non_overlapping_keys_keep_their_layer(self):
        result = merge_layers([layer("a", {"x": 1}), layer("b", {"y": 2})])
        self.assertEqual(dict(result.provenance), {"x": "a", "y": "b"})

    def test_three_layers_last_writer_wins(self):
        result = merge_layers(
            [layer("a", {"k": 1}), layer("b", {"k": 2}), layer("c", {"j": 3})]
        )
        self.assertEqual(result.values, {"k": 2, "j": 3})
        self.assertEqual(dict(result.provenance), {"j": "c", "k": "b"})


class TestDeterminism(unittest.TestCase):
    def test_output_keys_are_sorted(self):
        result = merge_layers([layer("a", {"b": 1, "a": {"d": 1, "c": 2}})])
        self.assertEqual(list(result.values), ["a", "b"])
        self.assertEqual(list(result.values["a"]), ["c", "d"])

    def test_provenance_is_sorted_by_path(self):
        result = merge_layers([layer("a", {"z": 1, "m": {"b": 1, "a": 2}})])
        self.assertEqual(list(result.provenance), ["m.a", "m.b", "z"])

    def test_insertion_order_does_not_change_result(self):
        one = merge_layers([layer("a", {"x": 1, "y": {"p": 1, "q": 2}})])
        two = merge_layers([layer("a", {"y": {"q": 2, "p": 1}, "x": 1})])
        self.assertEqual(one.values, two.values)
        self.assertEqual(list(one.provenance.items()), list(two.provenance.items()))

    def test_repeated_merges_are_identical(self):
        layers = [layer("a", {"x": {"y": 1}}), layer("b", {"x": {"z": 2}})]
        first = merge_layers(layers)
        second = merge_layers(layers)
        self.assertEqual(first.values, second.values)
        self.assertEqual(dict(first.provenance), dict(second.provenance))

    def test_layer_order_matters(self):
        ab = merge_layers([layer("a", {"x": 1}), layer("b", {"x": 2})])
        ba = merge_layers([layer("b", {"x": 2}), layer("a", {"x": 1})])
        self.assertEqual(ab.values, {"x": 2})
        self.assertEqual(ba.values, {"x": 1})


class TestBoundaries(unittest.TestCase):
    def test_key_with_separator_is_rejected(self):
        with self.assertRaises(ConfigInputError):
            ConfigLayer(name="a", data={"a.b": 1})

    def test_nested_key_with_separator_is_rejected(self):
        with self.assertRaises(ConfigInputError):
            ConfigLayer(name="a", data={"a": {"b.c": 1}})

    def test_empty_key_is_rejected(self):
        with self.assertRaises(ConfigInputError):
            ConfigLayer(name="a", data={"": 1})

    def test_non_string_key_is_rejected(self):
        with self.assertRaises(ConfigInputError):
            ConfigLayer(name="a", data={1: "x"})

    def test_max_depth_is_accepted(self):
        data = leaf = {}
        for _ in range(MAX_DEPTH - 1):
            leaf["k"] = {}
            leaf = leaf["k"]
        leaf["v"] = 1
        result = merge_layers([layer("a", data)])
        path = PATH_SEPARATOR.join(["k"] * (MAX_DEPTH - 1)) + PATH_SEPARATOR + "v"
        self.assertEqual(dict(result.provenance), {path: "a"})

    def test_beyond_max_depth_is_rejected(self):
        data = leaf = {}
        for _ in range(MAX_DEPTH + 1):
            leaf["k"] = {}
            leaf = leaf["k"]
        with self.assertRaises(ConfigInputError):
            ConfigLayer(name="a", data=data)

    def test_cyclic_structure_is_rejected(self):
        data = {}
        data["self"] = data
        with self.assertRaises(ConfigInputError):
            ConfigLayer(name="a", data=data)

    def test_large_integers_and_zero_are_preserved(self):
        result = merge_layers([layer("a", {"big": 2**70, "zero": 0, "neg": -1})])
        self.assertEqual(result.values, {"big": 2**70, "neg": -1, "zero": 0})

    def test_float_boundaries_are_preserved(self):
        result = merge_layers([layer("a", {"f": 1.5, "z": 0.0, "n": -0.0})])
        self.assertEqual(result.values["f"], 1.5)

    def test_bool_is_not_coerced_to_int(self):
        result = merge_layers([layer("a", {"t": True, "f": False})])
        self.assertIs(result.values["t"], True)
        self.assertIs(result.values["f"], False)

    def test_null_values_are_preserved(self):
        result = merge_layers([layer("a", {"x": None}), layer("b", {"x": 1})])
        self.assertEqual(result.values, {"x": 1})
        result = merge_layers([layer("a", {"x": 1}), layer("b", {"x": None})])
        self.assertEqual(result.values, {"x": None})


class TestMalformedLayerInput(unittest.TestCase):
    def test_empty_layer_name_is_rejected(self):
        with self.assertRaises(ConfigInputError):
            ConfigLayer(name="", data={})

    def test_non_string_layer_name_is_rejected(self):
        with self.assertRaises(ConfigInputError):
            ConfigLayer(name=3, data={})  # type: ignore[arg-type]

    def test_layer_name_with_whitespace_is_rejected(self):
        with self.assertRaises(ConfigInputError):
            ConfigLayer(name=" a ", data={})

    def test_non_mapping_data_is_rejected(self):
        for bad in ([], "x", None, 3):
            with self.subTest(data=bad):
                with self.assertRaises(ConfigInputError):
                    ConfigLayer(name="a", data=bad)  # type: ignore[arg-type]

    def test_tuple_value_is_rejected(self):
        with self.assertRaises(ConfigInputError):
            ConfigLayer(name="a", data={"x": (1, 2)})

    def test_set_value_is_rejected(self):
        with self.assertRaises(ConfigInputError):
            ConfigLayer(name="a", data={"x": {1}})

    def test_bytes_value_is_rejected(self):
        with self.assertRaises(ConfigInputError):
            ConfigLayer(name="a", data={"x": b"x"})

    def test_nan_and_infinity_are_rejected(self):
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=bad):
                with self.assertRaises(ConfigInputError):
                    ConfigLayer(name="a", data={"x": bad})

    def test_nested_bad_value_reports_error(self):
        with self.assertRaises(ConfigInputError):
            ConfigLayer(name="a", data={"x": [1, {"y": object()}]})

    def test_non_sequence_layers_are_rejected(self):
        with self.assertRaises(ConfigInputError):
            merge_layers("abc")  # type: ignore[arg-type]
        with self.assertRaises(ConfigInputError):
            merge_layers(None)  # type: ignore[arg-type]

    def test_non_layer_item_is_rejected(self):
        with self.assertRaises(ConfigInputError):
            merge_layers([{"name": "a", "data": {}}])  # type: ignore[list-item]

    def test_duplicate_layer_names_are_rejected(self):
        with self.assertRaises(ConfigInputError):
            merge_layers([layer("a", {}), layer("a", {})])

    def test_all_errors_are_config_errors(self):
        with self.assertRaises(ConfigError):
            ConfigLayer(name="", data={})
        self.assertTrue(issubclass(ConfigError, ValueError))


class TestJsonParsing(unittest.TestCase):
    def test_parses_object(self):
        lay = parse_layer_json("env", '{"a": {"b": [1, "x", null, true]}}')
        self.assertEqual(lay.name, "env")
        self.assertEqual(lay.data, {"a": {"b": [1, "x", None, True]}})

    def test_empty_object(self):
        self.assertEqual(parse_layer_json("a", "{}").data, {})

    def test_top_level_array_is_rejected(self):
        with self.assertRaises(ConfigInputError):
            parse_layer_json("a", "[1]")

    def test_top_level_scalar_is_rejected(self):
        with self.assertRaises(ConfigInputError):
            parse_layer_json("a", "3")

    def test_invalid_json_is_rejected(self):
        with self.assertRaises(ConfigInputError):
            parse_layer_json("a", "{nope")

    def test_empty_text_is_rejected(self):
        with self.assertRaises(ConfigInputError):
            parse_layer_json("a", "")

    def test_non_string_text_is_rejected(self):
        with self.assertRaises(ConfigInputError):
            parse_layer_json("a", b"{}")  # type: ignore[arg-type]

    def test_duplicate_keys_are_rejected(self):
        with self.assertRaises(ConfigInputError):
            parse_layer_json("a", '{"x": 1, "x": 2}')

    def test_nan_constant_is_rejected(self):
        with self.assertRaises(ConfigInputError):
            parse_layer_json("a", '{"x": NaN}')

    def test_infinity_constant_is_rejected(self):
        with self.assertRaises(ConfigInputError):
            parse_layer_json("a", '{"x": Infinity}')

    def test_invalid_layer_name_still_rejected(self):
        with self.assertRaises(ConfigInputError):
            parse_layer_json("", "{}")

    def test_parsed_layers_merge(self):
        result = merge_layers(
            [parse_layer_json("base", '{"db": {"port": 1}}'),
             parse_layer_json("local", '{"db": {"port": 2}}')]
        )
        self.assertEqual(result.values, {"db": {"port": 2}})
        self.assertEqual(dict(result.provenance), {"db.port": "local"})


SCHEMA = {
    "server": {"host": str, "port": int},
    "debug": bool,
    "tags": (list, type(None)),
}


class TestSchemaValidation(unittest.TestCase):
    def test_valid_values_pass(self):
        result = merge_layers(
            [layer("a", {"server": {"host": "h", "port": 1}, "debug": False, "tags": None})],
            schema=SCHEMA,
        )
        self.assertEqual(result.values["server"]["port"], 1)

    def test_unknown_top_level_key_is_rejected(self):
        with self.assertRaises(ConfigSchemaError) as ctx:
            merge_layers([layer("a", {"nope": 1})], schema=SCHEMA)
        self.assertIn("nope", str(ctx.exception))

    def test_unknown_nested_key_is_rejected(self):
        with self.assertRaises(ConfigSchemaError) as ctx:
            merge_layers([layer("a", {"server": {"extra": 1}})], schema=SCHEMA)
        self.assertIn("server.extra", str(ctx.exception))

    def test_wrong_leaf_type_is_rejected(self):
        with self.assertRaises(ConfigSchemaError):
            merge_layers([layer("a", {"server": {"port": "80"}})], schema=SCHEMA)

    def test_bool_is_not_accepted_for_int(self):
        with self.assertRaises(ConfigSchemaError):
            merge_layers([layer("a", {"server": {"port": True}})], schema=SCHEMA)

    def test_int_is_not_accepted_for_bool(self):
        with self.assertRaises(ConfigSchemaError):
            merge_layers([layer("a", {"debug": 0})], schema=SCHEMA)

    def test_tuple_of_types_accepts_each(self):
        for value in ([1], None):
            with self.subTest(value=value):
                merge_layers([layer("a", {"tags": value})], schema=SCHEMA)

    def test_tuple_of_types_rejects_others(self):
        with self.assertRaises(ConfigSchemaError):
            merge_layers([layer("a", {"tags": "x"})], schema=SCHEMA)

    def test_nested_mapping_requires_mapping_value(self):
        with self.assertRaises(ConfigSchemaError):
            merge_layers([layer("a", {"server": 5})], schema=SCHEMA)

    def test_schema_applies_to_merged_result(self):
        with self.assertRaises(ConfigSchemaError):
            merge_layers(
                [layer("a", {"server": {"port": 1}}), layer("b", {"server": {"port": "x"}})],
                schema=SCHEMA,
            )

    def test_empty_schema_rejects_any_key(self):
        with self.assertRaises(ConfigSchemaError):
            merge_layers([layer("a", {"x": 1})], schema={})

    def test_empty_schema_accepts_empty_values(self):
        merge_layers([], schema={})
        merge_layers([layer("a", {})], schema={})

    def test_missing_keys_are_allowed(self):
        result = merge_layers([layer("a", {"debug": True})], schema=SCHEMA)
        self.assertEqual(result.values, {"debug": True})

    def test_schema_must_be_mapping(self):
        with self.assertRaises(ConfigSchemaError):
            merge_layers([], schema=[])  # type: ignore[arg-type]

    def test_schema_leaf_must_be_type(self):
        with self.assertRaises(ConfigSchemaError):
            merge_layers([], schema={"x": "str"})  # type: ignore[dict-item]

    def test_schema_tuple_must_contain_only_types(self):
        with self.assertRaises(ConfigSchemaError):
            merge_layers([], schema={"x": (str, 3)})  # type: ignore[dict-item]

    def test_schema_empty_tuple_is_rejected(self):
        with self.assertRaises(ConfigSchemaError):
            merge_layers([], schema={"x": ()})

    def test_schema_key_with_separator_is_rejected(self):
        with self.assertRaises(ConfigInputError):
            merge_layers([], schema={"a.b": str})

    def test_schema_validation_is_exposed(self):
        validate_against_schema({"debug": True}, SCHEMA)
        with self.assertRaises(ConfigSchemaError):
            validate_against_schema({"debug": "yes"}, SCHEMA)

    def test_schema_errors_are_config_errors(self):
        self.assertTrue(issubclass(ConfigSchemaError, ConfigError))


if __name__ == "__main__":
    unittest.main()
