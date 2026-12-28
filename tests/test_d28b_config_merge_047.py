import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28b_config_merge_047 import ConfigLayer, MergeResult, merge_configs


class TestConfigLayer(unittest.TestCase):
    def test_accepts_name_and_mapping(self) -> None:
        layer = ConfigLayer("base", {"a": 1})
        self.assertEqual(layer.name, "base")
        self.assertEqual(layer.data, {"a": 1})

    def test_rejects_empty_or_non_string_name(self) -> None:
        for bad in ("", None, 3):
            with self.subTest(name=bad), self.assertRaises(ValueError):
                ConfigLayer(bad, {})  # type: ignore[arg-type]

    def test_rejects_non_mapping_data(self) -> None:
        for bad in (None, [("a", 1)], "a=1"):
            with self.subTest(data=bad), self.assertRaises(TypeError):
                ConfigLayer("base", bad)  # type: ignore[arg-type]

    def test_is_frozen(self) -> None:
        layer = ConfigLayer("base", {})
        with self.assertRaises(FrozenInstanceError):
            layer.name = "other"  # type: ignore[misc]


class TestMergeHappyPath(unittest.TestCase):
    def test_later_layer_overrides_scalar(self) -> None:
        result = merge_configs(
            [ConfigLayer("base", {"port": 80}), ConfigLayer("env", {"port": 8080})]
        )
        self.assertEqual(result.data, {"port": 8080})
        self.assertEqual(result.provenance, {"port": "env"})

    def test_nested_mappings_merge_recursively(self) -> None:
        result = merge_configs(
            [
                ConfigLayer("base", {"db": {"host": "a", "port": 5432}}),
                ConfigLayer("env", {"db": {"host": "b"}}),
            ]
        )
        self.assertEqual(result.data, {"db": {"host": "b", "port": 5432}})
        self.assertEqual(result.provenance, {"db.host": "env", "db.port": "base"})

    def test_lists_are_replaced_not_concatenated(self) -> None:
        result = merge_configs(
            [ConfigLayer("base", {"tags": [1, 2]}), ConfigLayer("env", {"tags": [3]})]
        )
        self.assertEqual(result.data, {"tags": [3]})
        self.assertEqual(result.provenance, {"tags": "env"})

    def test_none_overrides_value(self) -> None:
        result = merge_configs(
            [ConfigLayer("base", {"x": 1}), ConfigLayer("env", {"x": None})]
        )
        self.assertEqual(result.data, {"x": None})
        self.assertEqual(result.provenance, {"x": "env"})

    def test_mapping_replaces_scalar(self) -> None:
        result = merge_configs(
            [ConfigLayer("base", {"x": 1}), ConfigLayer("env", {"x": {"y": 2}})]
        )
        self.assertEqual(result.data, {"x": {"y": 2}})
        self.assertEqual(result.provenance, {"x.y": "env"})

    def test_scalar_replaces_mapping_and_drops_its_provenance(self) -> None:
        result = merge_configs(
            [ConfigLayer("base", {"x": {"y": 1, "z": 2}}), ConfigLayer("env", {"x": 5})]
        )
        self.assertEqual(result.data, {"x": 5})
        self.assertEqual(result.provenance, {"x": "env"})

    def test_empty_mapping_replaces_scalar_without_provenance(self) -> None:
        result = merge_configs(
            [ConfigLayer("base", {"x": 1}), ConfigLayer("env", {"x": {}})]
        )
        self.assertEqual(result.data, {"x": {}})
        self.assertEqual(result.provenance, {})

    def test_three_layers_track_last_writer(self) -> None:
        result = merge_configs(
            [
                ConfigLayer("a", {"k": 1, "n": {"p": 1}}),
                ConfigLayer("b", {"k": 2}),
                ConfigLayer("c", {"n": {"q": 3}}),
            ]
        )
        self.assertEqual(result.data, {"k": 2, "n": {"p": 1, "q": 3}})
        self.assertEqual(result.provenance, {"k": "b", "n.p": "a", "n.q": "c"})

    def test_returns_merge_result(self) -> None:
        result = merge_configs([ConfigLayer("a", {"k": 1})])
        self.assertIsInstance(result, MergeResult)

    def test_does_not_mutate_inputs(self) -> None:
        base = {"db": {"host": "a"}, "tags": [1]}
        env = {"db": {"port": 1}}
        merge_configs([ConfigLayer("base", base), ConfigLayer("env", env)])
        self.assertEqual(base, {"db": {"host": "a"}, "tags": [1]})
        self.assertEqual(env, {"db": {"port": 1}})

    def test_result_does_not_alias_input_lists(self) -> None:
        tags = [1, [2]]
        result = merge_configs([ConfigLayer("a", {"tags": tags})])
        result.data["tags"][1].append(9)
        self.assertEqual(tags, [1, [2]])


class TestMergeEdgeCases(unittest.TestCase):
    def test_no_layers_gives_empty_result(self) -> None:
        result = merge_configs([])
        self.assertEqual(result.data, {})
        self.assertEqual(result.provenance, {})

    def test_empty_layer_data_is_noop(self) -> None:
        result = merge_configs([ConfigLayer("a", {}), ConfigLayer("b", {"k": 1})])
        self.assertEqual(result.data, {"k": 1})
        self.assertEqual(result.provenance, {"k": "b"})

    def test_empty_nested_mapping_is_kept_without_provenance(self) -> None:
        result = merge_configs([ConfigLayer("a", {"db": {}})])
        self.assertEqual(result.data, {"db": {}})
        self.assertEqual(result.provenance, {})

    def test_output_keys_are_sorted(self) -> None:
        result = merge_configs(
            [ConfigLayer("a", {"z": 1, "m": {"y": 2, "b": 3}, "a": 4})]
        )
        self.assertEqual(list(result.data), ["a", "m", "z"])
        self.assertEqual(list(result.data["m"]), ["b", "y"])
        self.assertEqual(list(result.provenance), ["a", "m.b", "m.y", "z"])

    def test_is_deterministic_across_runs(self) -> None:
        layers = [
            ConfigLayer("a", {"k2": 1, "k1": {"x": 1}}),
            ConfigLayer("b", {"k1": {"y": 2}}),
        ]
        self.assertEqual(merge_configs(layers), merge_configs(layers))

    def test_accepts_tuple_of_layers(self) -> None:
        result = merge_configs((ConfigLayer("a", {"k": 1}),))
        self.assertEqual(result.data, {"k": 1})

    def test_boundary_scalar_values_are_kept(self) -> None:
        result = merge_configs(
            [ConfigLayer("a", {"zero": 0, "neg": -1, "f": 0.0, "t": False, "s": ""})]
        )
        self.assertEqual(result.data, {"f": 0.0, "neg": -1, "s": "", "t": False, "zero": 0})
        self.assertEqual(result.provenance["zero"], "a")

    def test_deep_nesting(self) -> None:
        result = merge_configs(
            [ConfigLayer("a", {"l1": {"l2": {"l3": {"l4": 1}}}}), ConfigLayer("b", {"l1": {"l2": {"l3": {"l4": 2}}}})]
        )
        self.assertEqual(result.data, {"l1": {"l2": {"l3": {"l4": 2}}}})
        self.assertEqual(result.provenance, {"l1.l2.l3.l4": "b"})

    def test_list_of_mappings_is_copied_as_leaf(self) -> None:
        result = merge_configs([ConfigLayer("a", {"items": [{"k": 1}]})])
        self.assertEqual(result.data, {"items": [{"k": 1}]})
        self.assertEqual(result.provenance, {"items": "a"})


class TestSchema(unittest.TestCase):
    def test_accepts_declared_paths_with_correct_types(self) -> None:
        result = merge_configs(
            [ConfigLayer("a", {"db": {"host": "h", "port": 5432}, "debug": True})],
            schema={"db.host": str, "db.port": int, "debug": bool},
        )
        self.assertEqual(result.data["db"]["port"], 5432)

    def test_tuple_of_types_is_allowed(self) -> None:
        merge_configs([ConfigLayer("a", {"n": 1.5})], schema={"n": (int, float)})

    def test_empty_schema_rejects_any_leaf(self) -> None:
        with self.assertRaises(ValueError):
            merge_configs([ConfigLayer("a", {"k": 1})], schema={})

    def test_unknown_key_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown config key 'db.user'"):
            merge_configs([ConfigLayer("a", {"db": {"user": "x"}})], schema={"db.host": str})

    def test_wrong_type_is_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "wrong type str"):
            merge_configs([ConfigLayer("a", {"port": "80"})], schema={"port": int})

    def test_bool_is_not_accepted_for_int(self) -> None:
        with self.assertRaises(TypeError):
            merge_configs([ConfigLayer("a", {"port": True})], schema={"port": int})

    def test_schema_path_given_a_mapping_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "expects a value"):
            merge_configs([ConfigLayer("a", {"db": {"x": 1}})], schema={"db": str})

    def test_schema_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            merge_configs([], schema=["db"])  # type: ignore[arg-type]

    def test_schema_keys_must_be_valid(self) -> None:
        for bad in ("", "a..b", ".a", "a.", 3):
            with self.subTest(key=bad):
                with self.assertRaises((TypeError, ValueError)):
                    merge_configs([], schema={bad: str})  # type: ignore[dict-item]

    def test_dotted_schema_path_is_valid(self) -> None:
        merge_configs([ConfigLayer("a", {"db": {"host": "h"}})], schema={"db.host": str})

    def test_schema_types_must_be_types(self) -> None:
        for bad in ("str", (), (int, "str"), None):
            with self.subTest(expected=bad), self.assertRaises(TypeError):
                merge_configs([], schema={"k": bad})  # type: ignore[dict-item]

    def test_none_schema_disables_checks(self) -> None:
        result = merge_configs([ConfigLayer("a", {"anything": [1]})], schema=None)
        self.assertEqual(result.data, {"anything": [1]})

    def test_schema_checks_overridden_values_too(self) -> None:
        with self.assertRaises(TypeError):
            merge_configs(
                [ConfigLayer("a", {"port": 1}), ConfigLayer("b", {"port": "x"})],
                schema={"port": int},
            )


class TestInvalidInput(unittest.TestCase):
    def test_layers_must_be_sequence(self) -> None:
        for bad in (None, 5, "abc", {"a": 1}):
            with self.subTest(layers=bad), self.assertRaises(TypeError):
                merge_configs(bad)  # type: ignore[arg-type]

    def test_layer_items_must_be_config_layers(self) -> None:
        with self.assertRaises(TypeError):
            merge_configs([{"name": "a", "data": {}}])  # type: ignore[list-item]

    def test_non_string_keys_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            merge_configs([ConfigLayer("a", {1: "x"})])  # type: ignore[dict-item]

    def test_nested_non_string_keys_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            merge_configs([ConfigLayer("a", {"db": {2: "x"}})])  # type: ignore[dict-item]

    def test_empty_key_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            merge_configs([ConfigLayer("a", {"": 1})])

    def test_dotted_key_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "must not contain"):
            merge_configs([ConfigLayer("a", {"a.b": 1})])

    def test_non_json_value_is_rejected(self) -> None:
        for bad in ({1, 2}, (1, 2), b"raw", object()):
            with self.subTest(value=bad), self.assertRaises(TypeError):
                merge_configs([ConfigLayer("a", {"k": bad})])

    def test_non_json_value_inside_list_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            merge_configs([ConfigLayer("a", {"k": [1, (2,)]})])

    def test_non_json_value_inside_nested_mapping_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            merge_configs([ConfigLayer("a", {"db": {"k": {1, 2}}})])


if __name__ == "__main__":
    unittest.main()
