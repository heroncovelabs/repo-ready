import dataclasses
import unittest

from repo_ready.d28b_config_merge_087 import (
    MAX_DEPTH,
    ConfigMergeError,
    ConfigSchemaError,
    MergeResult,
    merge_configs,
)


class TestHappyPaths(unittest.TestCase):
    def test_later_layers_override_leaves_and_keep_siblings(self) -> None:
        result = merge_configs(
            [
                {"db": {"host": "a", "port": 5432}, "debug": False},
                {"db": {"host": "b"}},
            ],
            layer_names=["defaults", "project"],
        )
        self.assertEqual(result.config, {"db": {"host": "b", "port": 5432}, "debug": False})
        self.assertEqual(
            result.provenance,
            {"db.host": "project", "db.port": "defaults", "debug": "defaults"},
        )

    def test_default_layer_names(self) -> None:
        result = merge_configs([{"a": 1}, {"a": 2}])
        self.assertEqual(result.provenance, {"a": "layer-1"})

    def test_lists_and_none_replace_wholesale(self) -> None:
        result = merge_configs([{"tags": [1, 2], "x": 1}, {"tags": [3], "x": None}])
        self.assertEqual(result.config, {"tags": [3], "x": None})

    def test_mapping_replaces_scalar(self) -> None:
        result = merge_configs([{"a": 1}, {"a": {"b": 2}}], layer_names=["one", "two"])
        self.assertEqual(result.config, {"a": {"b": 2}})
        self.assertEqual(result.provenance, {"a.b": "two"})

    def test_scalar_replaces_mapping_and_drops_its_provenance(self) -> None:
        result = merge_configs([{"a": {"b": 1, "c": {"d": 2}}}, {"a": 5}])
        self.assertEqual(result.config, {"a": 5})
        self.assertEqual(result.provenance, {"a": "layer-1"})

    def test_empty_mapping_merges_to_nothing(self) -> None:
        result = merge_configs([{"a": {"b": 1}}, {"a": {}}])
        self.assertEqual(result.config, {"a": {"b": 1}})
        self.assertEqual(result.provenance, {"a.b": "layer-0"})

    def test_result_is_frozen_dataclass(self) -> None:
        result = merge_configs([{"a": 1}])
        self.assertIsInstance(result, MergeResult)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.config = {}  # type: ignore[misc]

    def test_inputs_are_not_mutated_or_aliased(self) -> None:
        layer = {"a": {"b": [1, {"c": 2}]}}
        result = merge_configs([layer])
        result.config["a"]["b"][1]["c"] = 99
        self.assertEqual(layer, {"a": {"b": [1, {"c": 2}]}})

    def test_deterministic_provenance_order(self) -> None:
        result = merge_configs([{"z": 1, "a": {"y": 2, "b": 3}}])
        self.assertEqual(list(result.provenance), ["a.b", "a.y", "z"])

    def test_bool_and_zero_values_are_kept(self) -> None:
        result = merge_configs([{"a": 0, "b": False, "c": ""}, {"a": 0}])
        self.assertEqual(result.config, {"a": 0, "b": False, "c": ""})


class TestEmptyAndBoundary(unittest.TestCase):
    def test_no_layers(self) -> None:
        result = merge_configs([])
        self.assertEqual(result, MergeResult(config={}, provenance={}))

    def test_empty_layers_are_neutral(self) -> None:
        self.assertEqual(merge_configs([{}, {"a": 1}, {}]).config, {"a": 1})
        self.assertEqual(merge_configs([{}]).provenance, {})

    def test_empty_list_value_is_allowed(self) -> None:
        self.assertEqual(merge_configs([{"a": []}]).config, {"a": []})

    def test_nesting_at_limit_is_accepted(self) -> None:
        value: object = 1
        for _ in range(MAX_DEPTH - 2):
            value = [value]
        merge_configs([{"a": value}])

    def test_nesting_over_limit_is_rejected(self) -> None:
        value: object = 1
        for _ in range(MAX_DEPTH + 5):
            value = [value]
        with self.assertRaises(ConfigMergeError):
            merge_configs([{"a": value}])

    def test_large_int_and_float_limits(self) -> None:
        big = 10**400
        self.assertEqual(merge_configs([{"n": big}]).config, {"n": big})
        self.assertEqual(merge_configs([{"f": 1.5e308}]).config, {"f": 1.5e308})

    def test_non_finite_float_rejected(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(ConfigMergeError):
                    merge_configs([{"f": bad}])

    def test_non_finite_float_in_overridden_layer_rejected(self) -> None:
        with self.assertRaises(ConfigMergeError):
            merge_configs([{"f": float("nan")}, {"f": 1.0}])


class TestSchema(unittest.TestCase):
    def test_valid_config_passes(self) -> None:
        result = merge_configs(
            [{"db": {"host": "h", "port": 1}, "on": True}],
            schema={"db.host": str, "db.port": int, "on": bool},
        )
        self.assertEqual(result.config["db"]["port"], 1)

    def test_undeclared_leaf_rejected_with_layer_name(self) -> None:
        with self.assertRaisesRegex(ConfigSchemaError, "undeclared key 'db.extra'.*env"):
            merge_configs(
                [{"db": {"host": "h"}}, {"db": {"extra": 1}}],
                schema={"db.host": str},
                layer_names=["base", "env"],
            )

    def test_wrong_type_rejected(self) -> None:
        with self.assertRaisesRegex(ConfigSchemaError, "'port'.*expected int"):
            merge_configs([{"port": "80"}], schema={"port": int})

    def test_bool_is_not_int(self) -> None:
        with self.assertRaises(ConfigSchemaError):
            merge_configs([{"n": True}], schema={"n": int})

    def test_int_is_not_bool(self) -> None:
        with self.assertRaises(ConfigSchemaError):
            merge_configs([{"n": 1}], schema={"n": bool})

    def test_type_tuple_and_none(self) -> None:
        schema = {"x": (int, type(None))}
        merge_configs([{"x": None}], schema=schema)
        merge_configs([{"x": 3}], schema=schema)
        with self.assertRaises(ConfigSchemaError):
            merge_configs([{"x": "3"}], schema=schema)

    def test_schema_checks_merged_result_not_layers(self) -> None:
        # The overridden layer value is replaced, so its type no longer matters.
        merge_configs([{"a": "x"}, {"a": 1}], schema={"a": int})

    def test_schema_empty_mapping_is_not_a_leaf(self) -> None:
        merge_configs([{"a": {}}], schema={})

    def test_empty_schema_rejects_any_leaf(self) -> None:
        with self.assertRaises(ConfigSchemaError):
            merge_configs([{"a": 1}], schema={})

    def test_schema_entry_must_be_type(self) -> None:
        with self.assertRaises(ConfigMergeError):
            merge_configs([{"a": 1}], schema={"a": "int"})

    def test_schema_entry_empty_tuple_rejected(self) -> None:
        with self.assertRaises(ConfigMergeError):
            merge_configs([{"a": 1}], schema={"a": ()})

    def test_schema_path_must_be_valid(self) -> None:
        for bad in ("", "a..b", ".a", "a.", " a"):
            with self.subTest(bad=bad):
                with self.assertRaises(ConfigMergeError):
                    merge_configs([{}], schema={bad: int})

    def test_schema_key_must_be_str(self) -> None:
        with self.assertRaises(ConfigMergeError):
            merge_configs([{}], schema={1: int})  # type: ignore[dict-item]


class TestLayerNames(unittest.TestCase):
    def test_names_length_mismatch(self) -> None:
        with self.assertRaises(ConfigMergeError):
            merge_configs([{}, {}], layer_names=["only"])

    def test_names_must_be_unique(self) -> None:
        with self.assertRaises(ConfigMergeError):
            merge_configs([{}, {}], layer_names=["x", "x"])

    def test_empty_name_rejected(self) -> None:
        with self.assertRaises(ConfigMergeError):
            merge_configs([{}], layer_names=[""])

    def test_padded_name_rejected(self) -> None:
        with self.assertRaises(ConfigMergeError):
            merge_configs([{}], layer_names=[" env"])

    def test_non_str_name_rejected(self) -> None:
        with self.assertRaises(ConfigMergeError):
            merge_configs([{}], layer_names=[3])

    def test_names_as_string_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            merge_configs([{}], layer_names="abc")


class TestMalformedInput(unittest.TestCase):
    def test_layers_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            merge_configs({"a": 1})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            merge_configs("ab")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            merge_configs(None)  # type: ignore[arg-type]

    def test_layer_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            merge_configs([{"a": 1}, ["a"]])  # type: ignore[list-item]

    def test_schema_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            merge_configs([{}], schema=[("a", int)])  # type: ignore[arg-type]

    def test_non_str_key_in_overridden_layer_rejected(self) -> None:
        with self.assertRaises(ConfigMergeError):
            merge_configs([{1: "x"}, {"a": 1}])  # type: ignore[dict-item]

    def test_non_str_nested_key_rejected(self) -> None:
        with self.assertRaises(ConfigMergeError):
            merge_configs([{"a": {None: 1}}])  # type: ignore[dict-item]

    def test_key_with_separator_rejected(self) -> None:
        with self.assertRaises(ConfigMergeError):
            merge_configs([{"a.b": 1}])

    def test_empty_and_padded_keys_rejected(self) -> None:
        for bad in ("", " a", "a "):
            with self.subTest(bad=bad):
                with self.assertRaises(ConfigMergeError):
                    merge_configs([{bad: 1}])

    def test_unsupported_value_types_rejected(self) -> None:
        bad_values = [b"raw", (1, 2), {1, 2}, object(), 1j]
        for bad in bad_values:
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(ConfigMergeError):
                    merge_configs([{"a": bad}])

    def test_list_containing_list_is_allowed(self) -> None:
        result = merge_configs([{"a": [[1], [2, [3]]]}])
        self.assertEqual(result.config, {"a": [[1], [2, [3]]]})

    def test_bad_value_inside_list_rejected(self) -> None:
        with self.assertRaises(ConfigMergeError):
            merge_configs([{"a": [1, {"b": (2,)}]}])

    def test_cyclic_mapping_rejected(self) -> None:
        cyc: dict = {}
        cyc["self"] = cyc
        with self.assertRaises(ConfigMergeError):
            merge_configs([cyc])

    def test_cyclic_list_rejected(self) -> None:
        cyc: list = []
        cyc.append(cyc)
        with self.assertRaises(ConfigMergeError):
            merge_configs([{"a": cyc}])

    def test_shared_non_cyclic_reference_is_allowed(self) -> None:
        shared = [1]
        result = merge_configs([{"a": [shared, shared]}])
        self.assertEqual(result.config, {"a": [[1], [1]]})


if __name__ == "__main__":
    unittest.main()
