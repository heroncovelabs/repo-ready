import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28b_config_merge_167 import (
    MAX_DEPTH,
    ConfigLayer,
    ConfigMergeError,
    MergeResult,
    merge_config_layers,
)


def nested(depth: int) -> dict:
    """Return ``{"k": {"k": ... 1}}`` whose leaf sits ``depth`` keys deep."""
    value: object = 1
    for _ in range(depth):
        value = {"k": value}
    return value  # type: ignore[return-value]


class TestMergeConfigLayers(unittest.TestCase):
    def test_deep_merge_with_provenance(self) -> None:
        result = merge_config_layers(
            [
                ConfigLayer("defaults", {"db": {"host": "localhost", "port": 5432}, "debug": False}),
                ConfigLayer("env", {"db": {"host": "db.internal"}}),
                ConfigLayer("cli", {"debug": True}),
            ]
        )
        self.assertEqual(
            result.config,
            {"db": {"host": "db.internal", "port": 5432}, "debug": True},
        )
        self.assertEqual(
            result.provenance,
            {("db", "host"): "env", ("db", "port"): "defaults", ("debug",): "cli"},
        )
        self.assertEqual(result.source_of("db", "port"), "defaults")
        self.assertIsNone(result.source_of("db"))
        self.assertIsNone(result.source_of("missing"))

    def test_lists_and_null_replace(self) -> None:
        result = merge_config_layers(
            [
                ConfigLayer("base", {"hosts": ["a", "b"], "proxy": "p:1"}),
                ConfigLayer("override", {"hosts": ["c"], "proxy": None}),
            ]
        )
        self.assertEqual(result.config, {"hosts": ["c"], "proxy": None})
        self.assertEqual(result.provenance, {("hosts",): "override", ("proxy",): "override"})

    def test_scalar_replaces_object_and_drops_its_provenance(self) -> None:
        result = merge_config_layers(
            [
                ConfigLayer("base", {"cache": {"ttl": 60, "size": 10}}),
                ConfigLayer("off", {"cache": False}),
            ]
        )
        self.assertEqual(result.config, {"cache": False})
        self.assertEqual(result.provenance, {("cache",): "off"})

    def test_object_replaces_scalar(self) -> None:
        result = merge_config_layers(
            [
                ConfigLayer("base", {"cache": False}),
                ConfigLayer("on", {"cache": {"ttl": 60}}),
            ]
        )
        self.assertEqual(result.config, {"cache": {"ttl": 60}})
        self.assertEqual(result.provenance, {("cache", "ttl"): "on"})

    def test_empty_objects(self) -> None:
        result = merge_config_layers(
            [
                ConfigLayer("base", {"plugins": {}, "db": {"host": "h"}}),
                ConfigLayer("noop", {"db": {}}),
            ]
        )
        self.assertEqual(result.config, {"db": {"host": "h"}, "plugins": {}})
        self.assertEqual(result.provenance, {("db", "host"): "base", ("plugins",): "base"})

        filled = merge_config_layers(
            [ConfigLayer("base", {"plugins": {}}), ConfigLayer("site", {"plugins": {"x": 1}})]
        )
        self.assertEqual(filled.config, {"plugins": {"x": 1}})
        self.assertEqual(filled.provenance, {("plugins", "x"): "site"})

    def test_empty_inputs(self) -> None:
        self.assertEqual(merge_config_layers([]), MergeResult(config={}, provenance={}))
        result = merge_config_layers([ConfigLayer("a", {}), ConfigLayer("b", {})])
        self.assertEqual(result, MergeResult(config={}, provenance={}))

    def test_generator_input(self) -> None:
        layers = (ConfigLayer(name, {"x": name}) for name in ("a", "b"))
        result = merge_config_layers(layers)
        self.assertEqual(result.config, {"x": "b"})

    def test_deterministic_key_order(self) -> None:
        forward = merge_config_layers([ConfigLayer("a", {"b": 1, "a": {"y": 1, "x": 2}})])
        backward = merge_config_layers([ConfigLayer("a", {"a": {"x": 2, "y": 1}, "b": 1})])
        self.assertEqual(list(forward.config), ["a", "b"])
        self.assertEqual(list(forward.config["a"]), ["x", "y"])
        self.assertEqual(list(forward.provenance), [("a", "x"), ("a", "y"), ("b",)])
        self.assertEqual(list(forward.provenance), list(backward.provenance))
        self.assertEqual(list(forward.config), list(backward.config))

    def test_layer_order_sets_precedence(self) -> None:
        low, high = ConfigLayer("low", {"x": 1}), ConfigLayer("high", {"x": 2})
        self.assertEqual(merge_config_layers([low, high]).config, {"x": 2})
        self.assertEqual(merge_config_layers([high, low]).config, {"x": 1})

    def test_inputs_are_not_mutated_or_shared(self) -> None:
        raw = {"db": {"hosts": ["a"]}}
        layer = ConfigLayer("base", raw)
        raw["db"]["hosts"].append("b")
        result = merge_config_layers([layer, ConfigLayer("site", {"db": {"port": 1}})])
        self.assertEqual(result.config, {"db": {"hosts": ["a"], "port": 1}})
        result.config["db"]["hosts"].append("c")
        self.assertEqual(layer.data, {"db": {"hosts": ["a"]}})

    def test_tuples_become_lists_and_numbers_pass_through(self) -> None:
        layer = ConfigLayer("base", {"pair": (1, 2.5), "big": 2**70, "neg": -0.0})
        self.assertEqual(layer.data, {"pair": [1, 2.5], "big": 2**70, "neg": -0.0})

    def test_max_depth_boundary(self) -> None:
        self.assertEqual(ConfigLayer("ok", nested(MAX_DEPTH)).data, nested(MAX_DEPTH))
        with self.assertRaisesRegex(ConfigMergeError, "deeper than"):
            ConfigLayer("deep", nested(MAX_DEPTH + 1))

    def test_list_items_count_towards_depth(self) -> None:
        value: object = 1
        for _ in range(MAX_DEPTH + 1):
            value = [value]
        with self.assertRaises(ConfigMergeError):
            ConfigLayer("deep", {"k": value})

    def test_schema_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            merge_config_layers([], {})  # type: ignore[misc]


class TestSchemaValidation(unittest.TestCase):
    SCHEMA = {"db": {"host": None, "port": None}, "debug": None, "extra": None}

    def test_allowed_keys_pass(self) -> None:
        result = merge_config_layers(
            [
                ConfigLayer("base", {"db": {"host": "h"}, "extra": {"anything": [1]}}),
                ConfigLayer("env", {"db": {"port": 1}, "debug": True}),
            ],
            schema=self.SCHEMA,
        )
        self.assertEqual(
            result.config,
            {"db": {"host": "h", "port": 1}, "debug": True, "extra": {"anything": [1]}},
        )

    def test_unknown_top_level_key(self) -> None:
        with self.assertRaisesRegex(ConfigMergeError, "layer 'env': unknown key 'verbose'"):
            merge_config_layers([ConfigLayer("env", {"verbose": 1})], schema=self.SCHEMA)

    def test_unknown_nested_key(self) -> None:
        with self.assertRaisesRegex(ConfigMergeError, "unknown key 'db.user'"):
            merge_config_layers([ConfigLayer("env", {"db": {"user": "u"}})], schema=self.SCHEMA)

    def test_object_expected(self) -> None:
        with self.assertRaisesRegex(ConfigMergeError, "'db' must be an object"):
            merge_config_layers([ConfigLayer("env", {"db": "url"})], schema=self.SCHEMA)

    def test_empty_schema_allows_no_keys(self) -> None:
        self.assertEqual(merge_config_layers([ConfigLayer("a", {})], schema={}).config, {})
        with self.assertRaises(ConfigMergeError):
            merge_config_layers([ConfigLayer("a", {"x": 1})], schema={})

    def test_malformed_schema(self) -> None:
        for schema in ([], {"db": 1}, {"": None}, {1: None}, {"db": {"host": "str"}}):
            with self.subTest(schema=schema), self.assertRaises(ConfigMergeError):
                merge_config_layers([], schema=schema)  # type: ignore[arg-type]


class TestInvalidInput(unittest.TestCase):
    def test_bad_layer_names(self) -> None:
        for name in ("", "   ", None, 3):
            with self.subTest(name=name), self.assertRaises(ConfigMergeError):
                ConfigLayer(name, {})  # type: ignore[arg-type]

    def test_layer_name_is_stripped(self) -> None:
        self.assertEqual(ConfigLayer(" env ", {}).name, "env")

    def test_bad_layer_data(self) -> None:
        for data in (None, [], "x", 1):
            with self.subTest(data=data), self.assertRaises(ConfigMergeError):
                ConfigLayer("a", data)  # type: ignore[arg-type]

    def test_bad_keys(self) -> None:
        for data in ({1: "x"}, {"": 1}, {"a": {None: 1}}):
            with self.subTest(data=data), self.assertRaises(ConfigMergeError):
                ConfigLayer("a", data)  # type: ignore[arg-type]

    def test_bad_values(self) -> None:
        for value in (float("nan"), float("inf"), -float("inf"), {1, 2}, b"x", object()):
            with self.subTest(value=value), self.assertRaises(ConfigMergeError):
                ConfigLayer("a", {"x": value})

    def test_error_names_layer_and_path(self) -> None:
        with self.assertRaisesRegex(ConfigMergeError, r"layer 'site': a\.list\.1: non-finite"):
            ConfigLayer("site", {"a": {"list": [0, float("nan")]}})

    def test_bad_layers_argument(self) -> None:
        for layers in (None, "abc", b"abc", {"a": 1}, 5):
            with self.subTest(layers=layers), self.assertRaises(ConfigMergeError):
                merge_config_layers(layers)  # type: ignore[arg-type]

    def test_non_layer_item(self) -> None:
        with self.assertRaisesRegex(ConfigMergeError, "expected a ConfigLayer, got dict"):
            merge_config_layers([{"x": 1}])  # type: ignore[list-item]

    def test_duplicate_layer_names(self) -> None:
        with self.assertRaisesRegex(ConfigMergeError, "duplicate layer name 'env'"):
            merge_config_layers([ConfigLayer("env", {}), ConfigLayer(" env", {})])

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(ConfigMergeError, ValueError))

    def test_dataclasses_are_frozen(self) -> None:
        layer = ConfigLayer("a", {"x": 1})
        result = merge_config_layers([layer])
        with self.assertRaises(FrozenInstanceError):
            layer.name = "b"  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            result.config = {}  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
