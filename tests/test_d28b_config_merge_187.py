import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28b_config_merge_187 import ConfigLayer, MergeResult, merge_config_layers


class TestConfigLayer(unittest.TestCase):
    def test_strips_name_and_copies_data(self) -> None:
        data = {"db": {"hosts": ["a"]}}
        layer = ConfigLayer(" base ", data)
        data["db"]["hosts"].append("b")
        self.assertEqual(layer.name, "base")
        self.assertEqual(layer.data, {"db": {"hosts": ["a"]}})

    def test_defaults_to_empty_data(self) -> None:
        self.assertEqual(ConfigLayer("empty").data, {})

    def test_is_frozen(self) -> None:
        layer = ConfigLayer("base", {})
        with self.assertRaises(FrozenInstanceError):
            layer.name = "other"  # type: ignore[misc]

    def test_invalid_name_raises(self) -> None:
        for name in ("", "   ", 3, None):
            with self.subTest(name=name), self.assertRaises(ValueError):
                ConfigLayer(name, {})  # type: ignore[arg-type]

    def test_non_mapping_data_raises(self) -> None:
        for data in ([("a", 1)], "a=1", None):
            with self.subTest(data=data), self.assertRaises(TypeError):
                ConfigLayer("base", data)  # type: ignore[arg-type]

    def test_invalid_keys_raise(self) -> None:
        for data, error in (
            ({1: "x"}, TypeError),
            ({"": 1}, ValueError),
            ({"a.b": 1}, ValueError),
            ({"a": {"": 1}}, ValueError),
        ):
            with self.subTest(data=data), self.assertRaises(error):
                ConfigLayer("base", data)

    def test_non_json_values_raise(self) -> None:
        for data, error in (
            ({"a": (1, 2)}, TypeError),
            ({"a": {1, 2}}, TypeError),
            ({"a": [object()]}, TypeError),
            ({"a": float("nan")}, ValueError),
            ({"a": {"b": [float("inf")]}}, ValueError),
        ):
            with self.subTest(data=data), self.assertRaises(error):
                ConfigLayer("base", data)

    def test_error_names_layer_and_path(self) -> None:
        with self.assertRaisesRegex(TypeError, r"layer 'env'.*'db\.port\[1\]'"):
            ConfigLayer("env", {"db": {"port": [1, b"2"]}})

    def test_accepts_json_boundary_values(self) -> None:
        data = {"none": None, "t": True, "zero": 0, "neg": -1.5, "big": 10**30, "s": "", "l": []}
        self.assertEqual(ConfigLayer("base", data).data, data)


class TestMergeConfigLayers(unittest.TestCase):
    def test_deep_merge_with_provenance(self) -> None:
        result = merge_config_layers(
            [
                ConfigLayer("defaults", {"db": {"host": "localhost", "port": 5432}, "debug": False}),
                ConfigLayer("prod", {"db": {"host": "db.internal"}}),
                ConfigLayer("env", {"debug": True}),
            ]
        )
        self.assertEqual(
            result,
            MergeResult(
                config={"db": {"host": "db.internal", "port": 5432}, "debug": True},
                provenance={"db.host": "prod", "db.port": "defaults", "debug": "env"},
            ),
        )

    def test_empty_inputs(self) -> None:
        self.assertEqual(merge_config_layers([]), MergeResult(config={}, provenance={}))
        result = merge_config_layers([ConfigLayer("a"), ConfigLayer("b", {})])
        self.assertEqual(result, MergeResult(config={}, provenance={}))

    def test_empty_mapping_does_not_erase(self) -> None:
        result = merge_config_layers([ConfigLayer("a", {"db": {"port": 1}}), ConfigLayer("b", {"db": {}})])
        self.assertEqual(result.config, {"db": {"port": 1}})
        self.assertEqual(result.provenance, {"db.port": "a"})

    def test_lists_and_none_replace(self) -> None:
        result = merge_config_layers(
            [
                ConfigLayer("a", {"tags": ["x", "y"], "proxy": "http://p"}),
                ConfigLayer("b", {"tags": ["z"], "proxy": None}),
            ]
        )
        self.assertEqual(result.config, {"proxy": None, "tags": ["z"]})
        self.assertEqual(result.provenance, {"proxy": "b", "tags": "b"})

    def test_scalar_replaces_mapping_and_drops_provenance(self) -> None:
        result = merge_config_layers(
            [ConfigLayer("a", {"db": {"host": "h", "port": 1}}), ConfigLayer("b", {"db": "sqlite://"})]
        )
        self.assertEqual(result.config, {"db": "sqlite://"})
        self.assertEqual(result.provenance, {"db": "b"})

    def test_mapping_replaces_scalar(self) -> None:
        result = merge_config_layers([ConfigLayer("a", {"db": "sqlite://"}), ConfigLayer("b", {"db": {"port": 2}})])
        self.assertEqual(result.config, {"db": {"port": 2}})
        self.assertEqual(result.provenance, {"db.port": "b"})

    def test_prefix_sibling_keys_are_not_dropped(self) -> None:
        result = merge_config_layers(
            [ConfigLayer("a", {"db": {"x": 1}, "dbx": 2}), ConfigLayer("b", {"db": 3})]
        )
        self.assertEqual(result.provenance, {"db": "b", "dbx": "a"})

    def test_deterministic_sorted_output(self) -> None:
        result = merge_config_layers([ConfigLayer("a", {"z": 1, "a": {"y": 2, "b": 3}}), ConfigLayer("b", {"m": 4})])
        self.assertEqual(list(result.config), ["a", "m", "z"])
        self.assertEqual(list(result.config["a"]), ["b", "y"])
        self.assertEqual(list(result.provenance), ["a.b", "a.y", "m", "z"])

    def test_list_order_is_preserved(self) -> None:
        result = merge_config_layers([ConfigLayer("a", {"order": [3, 1, 2]})])
        self.assertEqual(result.config["order"], [3, 1, 2])

    def test_result_does_not_alias_layers(self) -> None:
        layer = ConfigLayer("a", {"db": {"hosts": ["h1"]}})
        result = merge_config_layers([layer])
        result.config["db"]["hosts"].append("h2")
        self.assertEqual(layer.data, {"db": {"hosts": ["h1"]}})
        self.assertEqual(merge_config_layers([layer]).config, {"db": {"hosts": ["h1"]}})

    def test_accepts_generator(self) -> None:
        layers = (ConfigLayer(name, {"k": name}) for name in ("a", "b"))
        self.assertEqual(merge_config_layers(layers).provenance, {"k": "b"})

    def test_invalid_layers_raise(self) -> None:
        with self.assertRaises(TypeError):
            merge_config_layers([{"name": "a", "data": {}}])  # type: ignore[list-item]
        with self.assertRaisesRegex(ValueError, "duplicate layer name 'a'"):
            merge_config_layers([ConfigLayer("a"), ConfigLayer(" a ")])

    def test_schema_keys_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            merge_config_layers([], ["a"])  # type: ignore[misc]


class TestSchemaValidation(unittest.TestCase):
    SCHEMA = ("db.host", "db.port", "debug")

    def test_known_keys_and_parents_pass(self) -> None:
        result = merge_config_layers(
            [ConfigLayer("a", {"db": {"host": "h"}}), ConfigLayer("b", {"db": "sqlite://", "debug": True})],
            schema_keys=self.SCHEMA,
        )
        self.assertEqual(result.config, {"db": "sqlite://", "debug": True})

    def test_unknown_key_raises_with_layer_and_path(self) -> None:
        layers = [ConfigLayer("base", {"db": {"host": "h"}}), ConfigLayer("env", {"db": {"user": "u"}})]
        with self.assertRaisesRegex(ValueError, r"layer 'env': unknown config key 'db\.user'"):
            merge_config_layers(layers, schema_keys=self.SCHEMA)

    def test_children_of_leaf_keys_are_unknown(self) -> None:
        with self.assertRaisesRegex(ValueError, r"'debug\.level'"):
            merge_config_layers([ConfigLayer("a", {"debug": {"level": 1}})], schema_keys=self.SCHEMA)

    def test_empty_schema_allows_only_empty_layers(self) -> None:
        self.assertEqual(merge_config_layers([ConfigLayer("a")], schema_keys=[]).config, {})
        with self.assertRaises(ValueError):
            merge_config_layers([ConfigLayer("a", {"x": 1})], schema_keys=[])

    def test_schema_ignored_when_none(self) -> None:
        result = merge_config_layers([ConfigLayer("a", {"anything": 1})], schema_keys=None)
        self.assertEqual(result.config, {"anything": 1})

    def test_invalid_schema_keys_raise(self) -> None:
        for schema, error in (("db.host", TypeError), ([1], TypeError), (["db..host"], ValueError), ([""], ValueError)):
            with self.subTest(schema=schema), self.assertRaises(error):
                merge_config_layers([], schema_keys=schema)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
