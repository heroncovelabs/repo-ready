import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28b_config_merge_127 import (
    ConfigLayer,
    ConfigMergeError,
    MergeResult,
    merge_config_layers,
)


class TestMergeConfigLayers(unittest.TestCase):
    def test_later_layers_override_and_nested_maps_merge(self) -> None:
        result = merge_config_layers(
            [
                ConfigLayer("defaults", {"db": {"host": "localhost", "port": 5432}, "debug": False}),
                ConfigLayer("env", {"db": {"port": 6543}}),
                ConfigLayer("cli", {"debug": True}),
            ]
        )
        self.assertEqual(
            result.config,
            {"db": {"host": "localhost", "port": 6543}, "debug": True},
        )
        self.assertEqual(
            result.provenance,
            {"db.host": "defaults", "db.port": "env", "debug": "cli"},
        )

    def test_empty_inputs(self) -> None:
        self.assertEqual(merge_config_layers([]), MergeResult(config={}, provenance={}))
        result = merge_config_layers([ConfigLayer("a", {}), ConfigLayer("b", {})])
        self.assertEqual(result, MergeResult(config={}, provenance={}))

    def test_generator_input(self) -> None:
        layers = (ConfigLayer(name, {"k": name}) for name in ("first", "second"))
        result = merge_config_layers(layers)
        self.assertEqual(result.config, {"k": "second"})
        self.assertEqual(result.provenance, {"k": "second"})

    def test_lists_and_scalars_replace_wholesale(self) -> None:
        result = merge_config_layers(
            [
                ConfigLayer("base", {"tags": ["a", "b"], "opts": {"x": 1, "y": 2}}),
                ConfigLayer("override", {"tags": ["c"], "opts": None}),
            ]
        )
        self.assertEqual(result.config, {"opts": None, "tags": ["c"]})
        self.assertEqual(result.provenance, {"opts": "override", "tags": "override"})

    def test_mapping_replaces_scalar(self) -> None:
        result = merge_config_layers(
            [
                ConfigLayer("base", {"log": "info"}),
                ConfigLayer("override", {"log": {"level": "debug"}}),
            ]
        )
        self.assertEqual(result.config, {"log": {"level": "debug"}})
        self.assertEqual(result.provenance, {"log.level": "override"})

    def test_empty_mapping_is_a_leaf_until_filled(self) -> None:
        result = merge_config_layers([ConfigLayer("base", {"plugins": {}})])
        self.assertEqual(result.config, {"plugins": {}})
        self.assertEqual(result.provenance, {"plugins": "base"})

        result = merge_config_layers(
            [ConfigLayer("base", {"plugins": {}}), ConfigLayer("extra", {"plugins": {"a": 1}})]
        )
        self.assertEqual(result.config, {"plugins": {"a": 1}})
        self.assertEqual(result.provenance, {"plugins.a": "extra"})

    def test_empty_mapping_does_not_clear_existing(self) -> None:
        result = merge_config_layers(
            [ConfigLayer("base", {"db": {"port": 1}}), ConfigLayer("noop", {"db": {}})]
        )
        self.assertEqual(result.config, {"db": {"port": 1}})
        self.assertEqual(result.provenance, {"db.port": "base"})

    def test_boundary_values_are_preserved(self) -> None:
        values = {"zero": 0, "neg": -1, "big": 2**63, "f": 0.0, "s": "", "n": None, "b": False, "l": []}
        result = merge_config_layers([ConfigLayer("only", values)])
        self.assertEqual(result.config, values)
        self.assertEqual(set(result.provenance), set(values))

    def test_deterministic_key_order(self) -> None:
        forward = merge_config_layers([ConfigLayer("a", {"z": 1, "a": {"y": 2, "b": 3}})])
        backward = merge_config_layers([ConfigLayer("a", {"a": {"b": 3, "y": 2}, "z": 1})])
        self.assertEqual(list(forward.config), ["a", "z"])
        self.assertEqual(list(forward.config["a"]), ["b", "y"])
        self.assertEqual(list(forward.provenance), ["a.b", "a.y", "z"])
        self.assertEqual(list(backward.config), list(forward.config))
        self.assertEqual(list(backward.provenance), list(forward.provenance))

    def test_inputs_are_not_mutated_or_aliased(self) -> None:
        source = {"db": {"hosts": ["a"]}}
        layer = ConfigLayer("base", source)
        source["db"]["hosts"].append("b")
        result = merge_config_layers([layer, ConfigLayer("extra", {"db": {"port": 1}})])
        self.assertEqual(result.config, {"db": {"hosts": ["a"], "port": 1}})
        result.config["db"]["hosts"].append("c")
        self.assertEqual(layer.values, {"db": {"hosts": ["a"]}})

    def test_dataclasses_are_frozen(self) -> None:
        layer = ConfigLayer("a", {})
        result = merge_config_layers([layer])
        with self.assertRaises(FrozenInstanceError):
            layer.name = "b"  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            result.config = {}  # type: ignore[misc]

    def test_schema_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            merge_config_layers([], ["a"])  # type: ignore[misc]


class TestSchemaValidation(unittest.TestCase):
    SCHEMA = ("db.host", "db.port", "features", "debug")

    def test_known_keys_pass(self) -> None:
        result = merge_config_layers(
            [ConfigLayer("a", {"db": {"host": "h"}, "features": {"anything": {"deep": 1}}, "debug": True})],
            schema=self.SCHEMA,
        )
        self.assertEqual(result.provenance["features.anything.deep"], "a")

    def test_unknown_top_level_key_raises(self) -> None:
        with self.assertRaisesRegex(ConfigMergeError, r"layer 'env': unknown config key 'verbose'"):
            merge_config_layers(
                [ConfigLayer("base", {"debug": True}), ConfigLayer("env", {"verbose": 1})],
                schema=self.SCHEMA,
            )

    def test_unknown_nested_key_raises(self) -> None:
        with self.assertRaisesRegex(ConfigMergeError, r"'db\.user'"):
            merge_config_layers([ConfigLayer("a", {"db": {"user": "x"}})], schema=self.SCHEMA)

    def test_empty_schema_rejects_every_key(self) -> None:
        self.assertEqual(merge_config_layers([ConfigLayer("a", {})], schema=[]).config, {})
        with self.assertRaises(ConfigMergeError):
            merge_config_layers([ConfigLayer("a", {"x": 1})], schema=[])

    def test_malformed_schema_raises(self) -> None:
        for bad in ("db.host", ["db..host"], [""], [".db"], [3]):
            with self.subTest(bad=bad), self.assertRaises(ConfigMergeError):
                merge_config_layers([], schema=bad)  # type: ignore[arg-type]


class TestInvalidInput(unittest.TestCase):
    def test_invalid_layer_name(self) -> None:
        for bad in ("", "   ", None, 3):
            with self.subTest(bad=bad), self.assertRaises(ConfigMergeError):
                ConfigLayer(bad, {})  # type: ignore[arg-type]

    def test_values_must_be_mapping(self) -> None:
        for bad in ([], "x", None, 1):
            with self.subTest(bad=bad), self.assertRaises(ConfigMergeError):
                ConfigLayer("a", bad)  # type: ignore[arg-type]

    def test_invalid_keys(self) -> None:
        for bad in ({"": 1}, {1: 1}, {"a.b": 1}, {"ok": {"": 1}}):
            with self.subTest(bad=bad), self.assertRaises(ConfigMergeError):
                ConfigLayer("a", bad)  # type: ignore[arg-type]

    def test_non_json_values(self) -> None:
        for bad in (
            {"x": float("nan")},
            {"x": float("inf")},
            {"x": (1, 2)},
            {"x": {1, 2}},
            {"x": object()},
            {"x": [1, {"y": b"raw"}]},
        ):
            with self.subTest(bad=bad), self.assertRaises(ConfigMergeError):
                ConfigLayer("a", bad)

    def test_error_reports_path(self) -> None:
        with self.assertRaisesRegex(ConfigMergeError, r"layer 'a'.*db\.hosts\[1\]"):
            ConfigLayer("a", {"db": {"hosts": ["ok", float("nan")]}})

    def test_non_layer_items_rejected(self) -> None:
        with self.assertRaisesRegex(ConfigMergeError, "expected ConfigLayer"):
            merge_config_layers([{"a": 1}])  # type: ignore[list-item]

    def test_duplicate_layer_names_rejected(self) -> None:
        with self.assertRaisesRegex(ConfigMergeError, "duplicate layer name 'a'"):
            merge_config_layers([ConfigLayer("a", {}), ConfigLayer("a", {})])

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(ConfigMergeError, ValueError))


if __name__ == "__main__":
    unittest.main()
