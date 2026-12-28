import copy
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28b_config_merge_027 import (
    ConfigLayer,
    ConfigMergeError,
    MergeResult,
    layer_from_json,
    merge_layers,
)


class TestMergeLayers(unittest.TestCase):
    def test_later_layers_override_and_nested_objects_merge(self) -> None:
        result = merge_layers(
            [
                ConfigLayer("defaults", {"db": {"host": "localhost", "port": 5432}, "debug": False}),
                ConfigLayer("env", {"db": {"port": 6543}, "debug": True}),
            ]
        )
        self.assertEqual(
            result.config,
            {"db": {"host": "localhost", "port": 6543}, "debug": True},
        )
        self.assertEqual(
            result.provenance,
            {"db.host": "defaults", "db.port": "env", "debug": "env"},
        )
        self.assertEqual(result.source_of("db.port"), "env")

    def test_empty_inputs(self) -> None:
        self.assertEqual(merge_layers([]), MergeResult(config={}, provenance={}))
        result = merge_layers([ConfigLayer("a", {}), ConfigLayer("b", {})])
        self.assertEqual(result.config, {})
        self.assertEqual(result.provenance, {})

    def test_single_layer_is_copied(self) -> None:
        data = {"a": {"b": [1, {"c": 2}]}}
        result = merge_layers([ConfigLayer("only", data)])
        self.assertEqual(result.config, data)
        self.assertEqual(result.provenance, {"a.b": "only"})
        result.config["a"]["b"][1]["c"] = 99
        self.assertEqual(data, {"a": {"b": [1, {"c": 2}]}})

    def test_inputs_are_not_mutated(self) -> None:
        base = {"x": {"y": 1}, "items": [1, 2]}
        override = {"x": {"z": 2}, "items": [3]}
        snapshot = copy.deepcopy((base, override))
        merge_layers([ConfigLayer("base", base), ConfigLayer("over", override)])
        self.assertEqual((base, override), snapshot)

    def test_lists_replace_wholesale(self) -> None:
        result = merge_layers(
            [ConfigLayer("a", {"hosts": ["a", "b"]}), ConfigLayer("b", {"hosts": ["c"]})]
        )
        self.assertEqual(result.config, {"hosts": ["c"]})
        self.assertEqual(result.provenance, {"hosts": "b"})

    def test_scalar_replaces_object_and_drops_nested_provenance(self) -> None:
        result = merge_layers(
            [
                ConfigLayer("a", {"cache": {"ttl": 60, "size": 10}}),
                ConfigLayer("b", {"cache": None}),
            ]
        )
        self.assertEqual(result.config, {"cache": None})
        self.assertEqual(result.provenance, {"cache": "b"})

    def test_object_replaces_scalar(self) -> None:
        result = merge_layers(
            [ConfigLayer("a", {"cache": False}), ConfigLayer("b", {"cache": {"ttl": 5}})]
        )
        self.assertEqual(result.config, {"cache": {"ttl": 5}})
        self.assertEqual(result.provenance, {"cache.ttl": "b"})

    def test_empty_object_is_a_leaf_until_filled(self) -> None:
        result = merge_layers([ConfigLayer("a", {"plugins": {}})])
        self.assertEqual(result.provenance, {"plugins": "a"})

        result = merge_layers(
            [ConfigLayer("a", {"plugins": {}}), ConfigLayer("b", {"plugins": {"x": 1}})]
        )
        self.assertEqual(result.config, {"plugins": {"x": 1}})
        self.assertEqual(result.provenance, {"plugins.x": "b"})

    def test_empty_object_over_object_keeps_existing_values(self) -> None:
        result = merge_layers(
            [ConfigLayer("a", {"plugins": {"x": 1}}), ConfigLayer("b", {"plugins": {}})]
        )
        self.assertEqual(result.config, {"plugins": {"x": 1}})
        self.assertEqual(result.provenance, {"plugins.x": "a"})

    def test_three_layers_deep(self) -> None:
        result = merge_layers(
            [
                ConfigLayer("defaults", {"a": {"b": {"c": 1, "d": 2}}}),
                ConfigLayer("site", {"a": {"b": {"d": 3}, "e": 4}}),
                ConfigLayer("env", {"a": {"b": {"c": 5}}}),
            ]
        )
        self.assertEqual(result.config, {"a": {"b": {"c": 5, "d": 3}, "e": 4}})
        self.assertEqual(
            result.provenance, {"a.b.c": "env", "a.b.d": "site", "a.e": "site"}
        )

    def test_output_ordering_is_deterministic(self) -> None:
        first = merge_layers(
            [ConfigLayer("a", {"z": 1, "m": {"y": 1, "b": 2}}), ConfigLayer("b", {"a": 0})]
        )
        second = merge_layers(
            [ConfigLayer("a", {"m": {"b": 2, "y": 1}, "z": 1}), ConfigLayer("b", {"a": 0})]
        )
        self.assertEqual(list(first.config), ["a", "m", "z"])
        self.assertEqual(list(first.config["m"]), ["b", "y"])
        self.assertEqual(list(first.provenance), ["a", "m.b", "m.y", "z"])
        self.assertEqual(list(first.config), list(second.config))
        self.assertEqual(list(first.provenance), list(second.provenance))

    def test_boundary_values_are_kept(self) -> None:
        data = {"zero": 0, "neg": -1, "big": 2**63, "f": 1e-308, "empty": "", "flag": False, "none": None}
        result = merge_layers([ConfigLayer("a", data)])
        self.assertEqual(result.config, dict(sorted(data.items())))

    def test_result_is_frozen(self) -> None:
        result = merge_layers([ConfigLayer("a", {"k": 1})])
        with self.assertRaises(FrozenInstanceError):
            result.config = {}  # type: ignore[misc]
        with self.assertRaises(KeyError):
            result.source_of("missing")


class TestSchemaValidation(unittest.TestCase):
    def test_allowed_keys_accept_exact_and_ancestor_paths(self) -> None:
        result = merge_layers(
            [ConfigLayer("a", {"db": {"port": 1}, "logging": {"level": "info", "file": "x"}})],
            allowed_keys=["db.port", "logging"],
        )
        self.assertEqual(result.provenance["logging.level"], "a")

    def test_unknown_keys_are_reported_sorted_with_layer(self) -> None:
        with self.assertRaisesRegex(ConfigMergeError, r"layer 'env': unknown keys: db\.user, zeta"):
            merge_layers(
                [
                    ConfigLayer("base", {"db": {"port": 1}}),
                    ConfigLayer("env", {"zeta": 1, "db": {"user": "u", "port": 2}}),
                ],
                allowed_keys={"db.port"},
            )

    def test_prefix_of_segment_is_not_an_ancestor(self) -> None:
        with self.assertRaisesRegex(ConfigMergeError, "dbx"):
            merge_layers([ConfigLayer("a", {"dbx": 1})], allowed_keys=["db"])

    def test_empty_schema_rejects_any_key_but_allows_empty_layers(self) -> None:
        self.assertEqual(merge_layers([ConfigLayer("a", {})], allowed_keys=[]).config, {})
        with self.assertRaises(ConfigMergeError):
            merge_layers([ConfigLayer("a", {"k": 1})], allowed_keys=[])

    def test_empty_object_leaf_is_checked(self) -> None:
        with self.assertRaisesRegex(ConfigMergeError, "plugins"):
            merge_layers([ConfigLayer("a", {"plugins": {}})], allowed_keys=["other"])

    def test_malformed_schema(self) -> None:
        for bad in ("db.port", ["", "a"], ["a..b"], [".a"], [1]):
            with self.subTest(bad=bad), self.assertRaises(ConfigMergeError):
                merge_layers([ConfigLayer("a", {})], allowed_keys=bad)  # type: ignore[arg-type]


class TestInvalidInputs(unittest.TestCase):
    def test_bad_layer_names(self) -> None:
        for name in ("", "   ", None, 3):
            with self.subTest(name=name), self.assertRaises(ConfigMergeError):
                ConfigLayer(name, {})  # type: ignore[arg-type]

    def test_non_object_data(self) -> None:
        for data in ([], "x", None, 1):
            with self.subTest(data=data), self.assertRaisesRegex(ConfigMergeError, "JSON object"):
                ConfigLayer("a", data)  # type: ignore[arg-type]

    def test_bad_keys(self) -> None:
        for data in ({1: "x"}, {"": 1}, {"a": {"": 1}}, {"a.b": 1}, {"a": [{2: 1}]}):
            with self.subTest(data=data), self.assertRaises(ConfigMergeError):
                ConfigLayer("a", data)  # type: ignore[arg-type]

    def test_non_json_values(self) -> None:
        for value in (float("nan"), float("inf"), (1, 2), {1, 2}, b"x", object(), [float("-inf")]):
            with self.subTest(value=value), self.assertRaises(ConfigMergeError):
                ConfigLayer("a", {"k": value})

    def test_layers_argument_must_be_sequence_of_layers(self) -> None:
        for layers in (None, "ab", {"a": 1}, [{"a": 1}], [ConfigLayer("a", {}), None]):
            with self.subTest(layers=layers), self.assertRaises(ConfigMergeError):
                merge_layers(layers)  # type: ignore[arg-type]

    def test_duplicate_layer_names(self) -> None:
        with self.assertRaisesRegex(ConfigMergeError, "duplicate layer name 'a'"):
            merge_layers([ConfigLayer("a", {}), ConfigLayer("a", {})])


class TestLayerFromJson(unittest.TestCase):
    def test_parses_object(self) -> None:
        layer = layer_from_json("file", '{"b": 1, "a": {"c": [true, null]}}')
        self.assertEqual(layer, ConfigLayer("file", {"b": 1, "a": {"c": [True, None]}}))
        self.assertEqual(merge_layers([layer]).provenance, {"a.c": "file", "b": "file"})

    def test_rejects_malformed_json(self) -> None:
        for text in ("", "{", '{"a": 1,}', "[1, 2]", '"x"', '{"a": NaN}', '{"a": Infinity}'):
            with self.subTest(text=text), self.assertRaises(ConfigMergeError):
                layer_from_json("file", text)

    def test_rejects_non_string_text(self) -> None:
        with self.assertRaises(ConfigMergeError):
            layer_from_json("file", b"{}")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
