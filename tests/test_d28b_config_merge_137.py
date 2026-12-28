import math
import unittest

from repo_ready.d28b_config_merge_137 import (
    MAX_DEPTH,
    ConfigLayer,
    ConfigMergeError,
    ConfigValidationError,
    MergeResult,
    deep_merge,
    merge_layers,
    parse_layer_json,
    validate_schema_keys,
)


class TestMergeHappyPath(unittest.TestCase):
    def test_later_layer_overrides_scalar(self) -> None:
        result = merge_layers(
            [ConfigLayer("base", {"a": 1}), ConfigLayer("env", {"a": 2})]
        )
        self.assertEqual(result.values, {"a": 2})
        self.assertEqual(result.source_of(("a",)), "env")

    def test_nested_dicts_merge_key_by_key(self) -> None:
        result = merge_layers(
            [
                ConfigLayer("base", {"db": {"host": "a", "port": 1}}),
                ConfigLayer("env", {"db": {"port": 2}}),
            ]
        )
        self.assertEqual(result.values, {"db": {"host": "a", "port": 2}})
        self.assertEqual(result.source_of(("db", "host")), "base")
        self.assertEqual(result.source_of(("db", "port")), "env")

    def test_list_is_replaced_not_concatenated(self) -> None:
        result = merge_layers(
            [ConfigLayer("base", {"xs": [1, 2]}), ConfigLayer("env", {"xs": [3]})]
        )
        self.assertEqual(result.values, {"xs": [3]})
        self.assertEqual(result.source_of(("xs",)), "env")

    def test_dict_replaces_scalar_and_scalar_replaces_dict(self) -> None:
        result = merge_layers(
            [
                ConfigLayer("base", {"a": 1, "b": {"x": 1}}),
                ConfigLayer("env", {"a": {"y": 2}, "b": "flat"}),
            ]
        )
        self.assertEqual(result.values, {"a": {"y": 2}, "b": "flat"})
        self.assertEqual(result.source_of(("a", "y")), "env")
        self.assertEqual(result.source_of(("b",)), "env")
        self.assertEqual(set(result.provenance), {("a", "y"), ("b",)})

    def test_three_layers_track_last_writer(self) -> None:
        result = merge_layers(
            [
                ConfigLayer("one", {"k": 1, "j": 1}),
                ConfigLayer("two", {"k": 2}),
                ConfigLayer("three", {"j": 3}),
            ]
        )
        self.assertEqual(result.values, {"j": 3, "k": 2})
        self.assertEqual(result.source_of(("k",)), "two")
        self.assertEqual(result.source_of(("j",)), "three")

    def test_inputs_are_not_mutated_or_aliased(self) -> None:
        base = {"db": {"host": "a"}, "xs": [1]}
        override = {"db": {"port": 2}, "xs": [2]}
        layer = ConfigLayer("base", base)
        result = merge_layers([layer, ConfigLayer("env", override)])
        result.values["db"]["host"] = "changed"
        result.values["xs"].append(9)
        self.assertEqual(base, {"db": {"host": "a"}, "xs": [1]})
        self.assertEqual(override, {"db": {"port": 2}, "xs": [2]})

    def test_output_keys_are_sorted_recursively(self) -> None:
        result = merge_layers(
            [ConfigLayer("base", {"z": {"b": 1, "a": 2}, "a": 0})]
        )
        self.assertEqual(list(result.values), ["a", "z"])
        self.assertEqual(list(result.values["z"]), ["a", "b"])
        self.assertEqual(list(result.provenance), [("a",), ("z", "a"), ("z", "b")])

    def test_result_is_deterministic_across_calls(self) -> None:
        layers = [
            ConfigLayer("base", {"b": {"y": 1, "x": 2}, "a": [1]}),
            ConfigLayer("env", {"b": {"x": 3}}),
        ]
        first = merge_layers(layers)
        second = merge_layers(layers)
        self.assertEqual(first, second)
        self.assertEqual(repr(first), repr(second))

    def test_result_type(self) -> None:
        result = merge_layers([ConfigLayer("base", {"a": 1})])
        self.assertIsInstance(result, MergeResult)

    def test_provenance_survives_layer_with_missing_key_in_middle(self) -> None:
        result = merge_layers(
            [
                ConfigLayer("base", {"a": {"x": 1}}),
                ConfigLayer("mid", {"b": 2}),
                ConfigLayer("top", {"a": {"x": 3}}),
            ]
        )
        self.assertEqual(result.values, {"a": {"x": 3}, "b": 2})
        self.assertEqual(result.source_of(("a", "x")), "top")
        self.assertEqual(result.source_of(("b",)), "mid")


class TestEdgeCases(unittest.TestCase):
    def test_no_layers_gives_empty_result(self) -> None:
        result = merge_layers([])
        self.assertEqual(result.values, {})
        self.assertEqual(result.provenance, {})

    def test_tuple_of_layers_accepted(self) -> None:
        result = merge_layers((ConfigLayer("base", {"a": 1}),))
        self.assertEqual(result.values, {"a": 1})

    def test_empty_layer_data_is_noop(self) -> None:
        result = merge_layers(
            [ConfigLayer("base", {"a": {"x": 1}}), ConfigLayer("env", {})]
        )
        self.assertEqual(result.values, {"a": {"x": 1}})
        self.assertEqual(result.source_of(("a", "x")), "base")

    def test_empty_nested_dict_does_not_clobber_existing_object(self) -> None:
        result = merge_layers(
            [ConfigLayer("base", {"a": {"x": 1}}), ConfigLayer("env", {"a": {}})]
        )
        self.assertEqual(result.values, {"a": {"x": 1}})
        self.assertNotIn(("a",), result.provenance)

    def test_empty_dict_replaces_scalar_and_is_tracked(self) -> None:
        result = merge_layers(
            [ConfigLayer("base", {"a": 1}), ConfigLayer("env", {"a": {}})]
        )
        self.assertEqual(result.values, {"a": {}})
        self.assertEqual(result.source_of(("a",)), "env")

    def test_empty_dict_over_missing_key_is_tracked(self) -> None:
        result = merge_layers([ConfigLayer("base", {"a": {}})])
        self.assertEqual(result.values, {"a": {}})
        self.assertEqual(result.source_of(("a",)), "base")

    def test_null_and_falsy_values_are_real_values(self) -> None:
        result = merge_layers(
            [
                ConfigLayer("base", {"a": 5, "b": 5, "c": 5, "d": 5, "e": 5}),
                ConfigLayer(
                    "env", {"a": None, "b": False, "c": 0, "d": "", "e": []}
                ),
            ]
        )
        self.assertEqual(
            result.values, {"a": None, "b": False, "c": 0, "d": "", "e": []}
        )

    def test_boundary_numbers(self) -> None:
        big = 10**400
        result = merge_layers(
            [
                ConfigLayer(
                    "base",
                    {"big": big, "neg": -(2**63), "f": 1.5e308, "zero": 0.0},
                )
            ]
        )
        self.assertEqual(result.values["big"], big)
        self.assertEqual(result.values["neg"], -(2**63))
        self.assertEqual(result.values["f"], 1.5e308)
        self.assertEqual(result.values["zero"], 0.0)

    def test_bool_is_distinct_from_int_value(self) -> None:
        result = merge_layers([ConfigLayer("base", {"flag": True})])
        self.assertIs(result.values["flag"], True)

    def test_unicode_keys_and_values(self) -> None:
        result = merge_layers([ConfigLayer("base", {"naïve": {"ключ": "значение"}})])
        self.assertEqual(result.values, {"naïve": {"ключ": "значение"}})
        self.assertEqual(result.source_of(("naïve", "ключ")), "base")

    def test_max_depth_accepted(self) -> None:
        data: dict = {}
        node = data
        for _ in range(MAX_DEPTH - 1):
            node["n"] = {}
            node = node["n"]
        node["leaf"] = 1
        result = merge_layers([ConfigLayer("base", data)])
        self.assertEqual(result.source_of(("n",) * (MAX_DEPTH - 1) + ("leaf",)), "base")

    def test_nesting_beyond_max_depth_rejected(self) -> None:
        data: dict = {}
        node = data
        for _ in range(MAX_DEPTH + 1):
            node["n"] = {}
            node = node["n"]
        node["leaf"] = 1
        with self.assertRaises(ConfigMergeError):
            ConfigLayer("base", data)

    def test_deterministic_list_order_preserved(self) -> None:
        result = merge_layers([ConfigLayer("base", {"xs": [3, 1, 2]})])
        self.assertEqual(result.values["xs"], [3, 1, 2])


class TestSourceOf(unittest.TestCase):
    def setUp(self) -> None:
        self.result = merge_layers([ConfigLayer("base", {"a": {"b": 1}})])

    def test_returns_layer_name(self) -> None:
        self.assertEqual(self.result.source_of(["a", "b"]), "base")

    def test_missing_path_raises_key_error(self) -> None:
        with self.assertRaises(KeyError):
            self.result.source_of(("a",))
        with self.assertRaises(KeyError):
            self.result.source_of(("nope",))

    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(ConfigMergeError):
            self.result.source_of(())

    def test_non_sequence_path_rejected(self) -> None:
        with self.assertRaises(TypeError):
            self.result.source_of("a")  # type: ignore[arg-type]

    def test_non_str_path_part_rejected(self) -> None:
        with self.assertRaises(TypeError):
            self.result.source_of(("a", 1))  # type: ignore[arg-type]


class TestInvalidLayers(unittest.TestCase):
    def test_layers_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            merge_layers(ConfigLayer("base", {}))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            merge_layers(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            merge_layers({"base": {}})  # type: ignore[arg-type]

    def test_each_layer_must_be_config_layer(self) -> None:
        with self.assertRaises(TypeError):
            merge_layers([{"name": "base", "data": {}}])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            merge_layers([("base", {})])  # type: ignore[list-item]

    def test_duplicate_layer_names_rejected(self) -> None:
        with self.assertRaises(ConfigMergeError):
            merge_layers([ConfigLayer("x", {}), ConfigLayer("x", {})])

    def test_layer_name_must_be_str(self) -> None:
        for name in (None, 1, b"base", ["base"]):
            with self.subTest(name=name):
                with self.assertRaises(TypeError):
                    ConfigLayer(name, {})  # type: ignore[arg-type]

    def test_layer_name_must_not_be_empty(self) -> None:
        for name in ("", "   "):
            with self.subTest(name=name):
                with self.assertRaises(ConfigMergeError):
                    ConfigLayer(name, {})

    def test_layer_data_must_be_mapping(self) -> None:
        for data in (None, [], "", 0, False, [("a", 1)]):
            with self.subTest(data=data):
                with self.assertRaises(TypeError):
                    ConfigLayer("base", data)  # type: ignore[arg-type]

    def test_non_str_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            ConfigLayer("base", {1: "x"})  # type: ignore[dict-item]

    def test_nested_non_str_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            ConfigLayer("base", {"a": {("t",): 1}})  # type: ignore[dict-item]

    def test_empty_key_rejected(self) -> None:
        with self.assertRaises(ConfigMergeError):
            ConfigLayer("base", {"": 1})
        with self.assertRaises(ConfigMergeError):
            ConfigLayer("base", {"a": {"": 1}})

    def test_non_finite_float_rejected(self) -> None:
        for value in (math.nan, math.inf, -math.inf):
            with self.subTest(value=value):
                with self.assertRaises(ConfigMergeError):
                    ConfigLayer("base", {"a": value})

    def test_non_finite_float_inside_list_rejected(self) -> None:
        with self.assertRaises(ConfigMergeError):
            ConfigLayer("base", {"a": [1.0, math.nan]})

    def test_unsupported_value_types_rejected(self) -> None:
        for value in ({1, 2}, frozenset(), b"raw", (1, 2), object(), 1 + 2j):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    ConfigLayer("base", {"a": value})

    def test_unsupported_value_inside_list_rejected(self) -> None:
        with self.assertRaises(TypeError):
            ConfigLayer("base", {"a": [[{1}]]})

    def test_list_inside_dict_is_checked_without_set_hashing(self) -> None:
        with self.assertRaises(TypeError):
            ConfigLayer("base", {"a": [[1, 2], {"k": [3]}, {"x": {1}}]})

    def test_nested_lists_of_lists_and_dicts_allowed(self) -> None:
        layer = ConfigLayer("base", {"a": [[1, 2], {"k": [3]}]})
        result = merge_layers([layer])
        self.assertEqual(result.values, {"a": [[1, 2], {"k": [3]}]})


class TestDeepMerge(unittest.TestCase):
    def test_basic(self) -> None:
        self.assertEqual(
            deep_merge({"a": {"x": 1, "y": 2}}, {"a": {"y": 3}, "b": 4}),
            {"a": {"x": 1, "y": 3}, "b": 4},
        )

    def test_does_not_mutate_inputs(self) -> None:
        base = {"a": {"x": 1}}
        override = {"a": {"y": 2}}
        deep_merge(base, override)
        self.assertEqual(base, {"a": {"x": 1}})
        self.assertEqual(override, {"a": {"y": 2}})

    def test_non_mapping_base_rejected(self) -> None:
        with self.assertRaises(TypeError):
            deep_merge([("a", 1)], {})  # type: ignore[arg-type]

    def test_non_mapping_override_rejected(self) -> None:
        with self.assertRaises(TypeError):
            deep_merge({}, None)  # type: ignore[arg-type]

    def test_empty_inputs(self) -> None:
        self.assertEqual(deep_merge({}, {}), {})


class TestParseLayerJson(unittest.TestCase):
    def test_parses_object(self) -> None:
        layer = parse_layer_json("env", '{"a": {"b": 1}}')
        self.assertEqual(layer, ConfigLayer("env", {"a": {"b": 1}}))

    def test_invalid_json_rejected(self) -> None:
        with self.assertRaises(ConfigMergeError):
            parse_layer_json("env", "{not json")

    def test_empty_text_rejected(self) -> None:
        with self.assertRaises(ConfigMergeError):
            parse_layer_json("env", "")

    def test_top_level_must_be_object(self) -> None:
        for text in ("[]", "1", '"s"', "null", "true"):
            with self.subTest(text=text):
                with self.assertRaises(ConfigMergeError):
                    parse_layer_json("env", text)

    def test_nan_and_infinity_tokens_rejected(self) -> None:
        for text in ('{"a": NaN}', '{"a": Infinity}', '{"a": -Infinity}'):
            with self.subTest(text=text):
                with self.assertRaises(ConfigMergeError):
                    parse_layer_json("env", text)

    def test_text_must_be_str(self) -> None:
        for text in (None, b"{}", {}, 1):
            with self.subTest(text=text):
                with self.assertRaises(TypeError):
                    parse_layer_json("env", text)  # type: ignore[arg-type]

    def test_name_validated(self) -> None:
        with self.assertRaises(TypeError):
            parse_layer_json(None, "{}")  # type: ignore[arg-type]
        with self.assertRaises(ConfigMergeError):
            parse_layer_json("", "{}")

    def test_deep_nesting_rejected_cleanly(self) -> None:
        text = "[" * 100000 + "]" * 100000
        with self.assertRaises(ConfigMergeError):
            parse_layer_json("env", text)

    def test_duplicate_json_keys_last_wins(self) -> None:
        layer = parse_layer_json("env", '{"a": 1, "a": 2}')
        self.assertEqual(layer.data, {"a": 2})


class TestSchemaValidation(unittest.TestCase):
    SCHEMA = {
        "name": str,
        "port": int,
        "debug": bool,
        "db": {"host": str, "timeout": (int, float)},
        "tags": list,
        "extra": dict,
        "maybe": (str, type(None)),
    }

    def test_valid_values_pass(self) -> None:
        validate_schema_keys(
            {
                "name": "svc",
                "port": 80,
                "debug": False,
                "db": {"host": "h", "timeout": 1.5},
                "tags": ["a"],
                "extra": {"anything": {"goes": 1}},
                "maybe": None,
            },
            self.SCHEMA,
        )

    def test_empty_values_pass(self) -> None:
        validate_schema_keys({}, self.SCHEMA)

    def test_unknown_top_level_key_rejected(self) -> None:
        with self.assertRaisesRegex(ConfigValidationError, "unknown key nope"):
            validate_schema_keys({"nope": 1}, self.SCHEMA)

    def test_unknown_nested_key_rejected_with_path(self) -> None:
        with self.assertRaisesRegex(ConfigValidationError, "db.user"):
            validate_schema_keys({"db": {"user": "x"}}, self.SCHEMA)

    def test_wrong_leaf_type_rejected(self) -> None:
        with self.assertRaises(ConfigValidationError):
            validate_schema_keys({"port": "80"}, self.SCHEMA)
        with self.assertRaises(ConfigValidationError):
            validate_schema_keys({"name": None}, self.SCHEMA)

    def test_bool_not_accepted_for_int(self) -> None:
        with self.assertRaises(ConfigValidationError):
            validate_schema_keys({"port": True}, self.SCHEMA)

    def test_int_not_accepted_for_bool(self) -> None:
        with self.assertRaises(ConfigValidationError):
            validate_schema_keys({"debug": 1}, self.SCHEMA)

    def test_tuple_of_types_accepts_each(self) -> None:
        validate_schema_keys({"db": {"timeout": 2}}, self.SCHEMA)
        validate_schema_keys({"db": {"timeout": 2.0}}, self.SCHEMA)
        with self.assertRaises(ConfigValidationError):
            validate_schema_keys({"db": {"timeout": "2"}}, self.SCHEMA)

    def test_nested_object_must_be_dict(self) -> None:
        with self.assertRaisesRegex(ConfigValidationError, "db must be an object"):
            validate_schema_keys({"db": "x"}, self.SCHEMA)
        with self.assertRaises(ConfigValidationError):
            validate_schema_keys({"db": None}, self.SCHEMA)

    def test_list_leaf_rejects_dict(self) -> None:
        with self.assertRaises(ConfigValidationError):
            validate_schema_keys({"tags": {"a": 1}}, self.SCHEMA)

    def test_dict_leaf_accepts_any_dict(self) -> None:
        validate_schema_keys({"extra": {"deep": {"ok": [1]}}}, self.SCHEMA)

    def test_missing_keys_are_allowed(self) -> None:
        validate_schema_keys({"name": "x"}, self.SCHEMA)

    def test_merge_layers_applies_schema(self) -> None:
        layers = [ConfigLayer("base", {"port": 80}), ConfigLayer("env", {"port": "x"})]
        with self.assertRaises(ConfigValidationError):
            merge_layers(layers, schema={"port": int})

    def test_merge_layers_schema_passes(self) -> None:
        layers = [ConfigLayer("base", {"port": 80}), ConfigLayer("env", {"port": 81})]
        result = merge_layers(layers, schema={"port": int})
        self.assertEqual(result.values, {"port": 81})

    def test_merge_layers_schema_unknown_key_rejected(self) -> None:
        with self.assertRaises(ConfigValidationError):
            merge_layers([ConfigLayer("base", {"x": 1})], schema={"port": int})

    def test_validation_error_is_config_merge_error(self) -> None:
        self.assertTrue(issubclass(ConfigValidationError, ConfigMergeError))
        self.assertTrue(issubclass(ConfigMergeError, ValueError))

    def test_values_must_be_mapping(self) -> None:
        for values in (None, [], "", [("a", 1)]):
            with self.subTest(values=values):
                with self.assertRaises(TypeError):
                    validate_schema_keys(values, self.SCHEMA)  # type: ignore[arg-type]

    def test_schema_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            validate_schema_keys({}, None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            validate_schema_keys({}, [("a", int)])  # type: ignore[arg-type]

    def test_schema_leaf_must_be_type(self) -> None:
        for node in ("str", 1, None, (), (int, "str"), [int]):
            with self.subTest(node=node):
                with self.assertRaises(TypeError):
                    validate_schema_keys({"a": 1}, {"a": node})  # type: ignore[dict-item]

    def test_schema_keys_must_be_non_empty_str(self) -> None:
        with self.assertRaises(TypeError):
            validate_schema_keys({}, {1: int})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            validate_schema_keys({}, {"": int})

    def test_schema_checked_even_when_values_empty(self) -> None:
        with self.assertRaises(TypeError):
            validate_schema_keys({}, {"a": "str"})  # type: ignore[dict-item]


if __name__ == "__main__":
    unittest.main()
