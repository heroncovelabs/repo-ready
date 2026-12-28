import json
import math
import unittest
from types import MappingProxyType

from repo_ready.d28b_config_merge_197 import (
    ConfigLayer,
    ConfigMergeError,
    MergeResult,
    merge_layers,
    validate_keys,
)


class TestConfigLayer(unittest.TestCase):
    def test_copies_input_into_plain_dicts(self) -> None:
        source = {"db": {"hosts": ["a", "b"]}}
        layer = ConfigLayer("base", source)
        source["db"]["hosts"].append("c")
        self.assertEqual(layer.data, {"db": {"hosts": ["a", "b"]}})

    def test_accepts_read_only_mappings(self) -> None:
        layer = ConfigLayer("base", MappingProxyType({"a": MappingProxyType({"b": 1})}))
        self.assertEqual(layer.data, {"a": {"b": 1}})
        self.assertIs(type(layer.data["a"]), dict)

    def test_accepts_all_json_value_types(self) -> None:
        data = {
            "null": None,
            "flag": True,
            "count": 0,
            "big": 2**63,
            "ratio": -1.5,
            "text": "",
            "items": [1, "x", None, {"dotted.key": [{}]}],
            "empty": {},
        }
        self.assertEqual(ConfigLayer("base", data).data, data)

    def test_rejects_invalid_names(self) -> None:
        for name in ("", "   ", None, 3):
            with self.subTest(name=name):
                with self.assertRaises(ConfigMergeError):
                    ConfigLayer(name, {})  # type: ignore[arg-type]

    def test_rejects_non_object_data(self) -> None:
        for data in ([], "{}", None, 1):
            with self.subTest(data=data):
                with self.assertRaises(ConfigMergeError):
                    ConfigLayer("base", data)  # type: ignore[arg-type]

    def test_rejects_malformed_keys(self) -> None:
        for data in ({1: "x"}, {"": 1}, {"a.b": 1}, {"a": {"": 1}}, {"a": {"b.c": 1}}):
            with self.subTest(data=data):
                with self.assertRaises(ConfigMergeError):
                    ConfigLayer("base", data)

    def test_rejects_non_string_keys_inside_lists(self) -> None:
        with self.assertRaises(ConfigMergeError):
            ConfigLayer("base", {"items": [{1: "x"}]})

    def test_rejects_non_json_values(self) -> None:
        for value in (math.nan, math.inf, -math.inf, (1, 2), {1, 2}, b"x", object(), [math.nan]):
            with self.subTest(value=value):
                with self.assertRaises(ConfigMergeError):
                    ConfigLayer("base", {"a": {"b": value}})

    def test_error_names_layer_and_path(self) -> None:
        with self.assertRaisesRegex(ConfigMergeError, r"'env'.*a\.b\[1\]"):
            ConfigLayer("env", {"a": {"b": [1, math.inf]}})

    def test_is_a_value_error(self) -> None:
        with self.assertRaises(ValueError):
            ConfigLayer("", {})


class TestMergeLayers(unittest.TestCase):
    def test_empty_sequence(self) -> None:
        self.assertEqual(merge_layers([]), MergeResult(config={}, provenance={}))

    def test_single_empty_layer(self) -> None:
        self.assertEqual(merge_layers([ConfigLayer("base", {})]), MergeResult())

    def test_deep_merge_with_provenance(self) -> None:
        base = ConfigLayer("base", {"server": {"host": "localhost", "port": 80}, "debug": False})
        env = ConfigLayer("env", {"server": {"port": 8080}, "log": {"level": "info"}})
        result = merge_layers([base, env])
        self.assertEqual(
            result.config,
            {
                "debug": False,
                "log": {"level": "info"},
                "server": {"host": "localhost", "port": 8080},
            },
        )
        self.assertEqual(
            result.provenance,
            {
                "debug": "base",
                "log.level": "env",
                "server.host": "base",
                "server.port": "env",
            },
        )

    def test_later_layers_win(self) -> None:
        layers = [ConfigLayer(f"l{i}", {"a": i}) for i in range(5)]
        result = merge_layers(layers)
        self.assertEqual(result.config, {"a": 4})
        self.assertEqual(result.provenance, {"a": "l4"})

    def test_lists_and_null_replace_wholesale(self) -> None:
        result = merge_layers(
            [
                ConfigLayer("base", {"tags": [1, 2, 3], "opt": "on"}),
                ConfigLayer("env", {"tags": [9], "opt": None}),
            ]
        )
        self.assertEqual(result.config, {"opt": None, "tags": [9]})
        self.assertEqual(result.provenance, {"opt": "env", "tags": "env"})

    def test_scalar_replaces_object_and_drops_its_provenance(self) -> None:
        result = merge_layers(
            [
                ConfigLayer("base", {"db": {"host": "h", "port": 1}}),
                ConfigLayer("env", {"db": "sqlite://"}),
            ]
        )
        self.assertEqual(result.config, {"db": "sqlite://"})
        self.assertEqual(result.provenance, {"db": "env"})

    def test_object_replaces_scalar(self) -> None:
        result = merge_layers(
            [
                ConfigLayer("base", {"db": "sqlite://"}),
                ConfigLayer("env", {"db": {"host": "h"}}),
            ]
        )
        self.assertEqual(result.config, {"db": {"host": "h"}})
        self.assertEqual(result.provenance, {"db.host": "env"})

    def test_empty_object_is_a_leaf(self) -> None:
        result = merge_layers([ConfigLayer("base", {"plugins": {}})])
        self.assertEqual(result.config, {"plugins": {}})
        self.assertEqual(result.provenance, {"plugins": "base"})

    def test_empty_object_becomes_branch(self) -> None:
        result = merge_layers(
            [
                ConfigLayer("base", {"plugins": {}}),
                ConfigLayer("env", {"plugins": {"x": True}}),
            ]
        )
        self.assertEqual(result.config, {"plugins": {"x": True}})
        self.assertEqual(result.provenance, {"plugins.x": "env"})

    def test_empty_object_onto_object_changes_nothing(self) -> None:
        result = merge_layers(
            [
                ConfigLayer("base", {"plugins": {"x": True}}),
                ConfigLayer("env", {"plugins": {}}),
            ]
        )
        self.assertEqual(result.config, {"plugins": {"x": True}})
        self.assertEqual(result.provenance, {"plugins.x": "base"})

    def test_output_is_sorted_and_deterministic(self) -> None:
        layers = [
            ConfigLayer("base", {"z": 1, "a": {"y": 1, "b": 2}}),
            ConfigLayer("env", {"m": 3, "a": {"c": 4}}),
        ]
        first = merge_layers(layers)
        second = merge_layers(list(layers))
        self.assertEqual(list(first.config), ["a", "m", "z"])
        self.assertEqual(list(first.config["a"]), ["b", "c", "y"])
        self.assertEqual(list(first.provenance), sorted(first.provenance))
        self.assertEqual(json.dumps(first.config), json.dumps(second.config))
        self.assertEqual(first, second)

    def test_does_not_mutate_layers_and_result_is_independent(self) -> None:
        base = ConfigLayer("base", {"a": {"b": [1]}})
        env = ConfigLayer("env", {"a": {"c": 2}})
        result = merge_layers([base, env])
        result.config["a"]["b"].append(2)
        self.assertEqual(base.data, {"a": {"b": [1]}})
        self.assertEqual(env.data, {"a": {"c": 2}})
        self.assertEqual(merge_layers([base, env]).config, {"a": {"b": [1], "c": 2}})

    def test_accepts_tuple_of_layers(self) -> None:
        result = merge_layers((ConfigLayer("base", {"a": 1}),))
        self.assertEqual(result.config, {"a": 1})

    def test_rejects_malformed_layer_sequences(self) -> None:
        for layers in (None, "base", {"a": 1}, [{"a": 1}], [ConfigLayer("base", {}), None]):
            with self.subTest(layers=layers):
                with self.assertRaises(ConfigMergeError):
                    merge_layers(layers)  # type: ignore[arg-type]

    def test_rejects_duplicate_layer_names(self) -> None:
        with self.assertRaisesRegex(ConfigMergeError, "duplicate"):
            merge_layers([ConfigLayer("base", {}), ConfigLayer("base", {"a": 1})])


class TestSchemaValidation(unittest.TestCase):
    SCHEMA = ("server.host", "server.port", "debug", "plugins")

    def test_valid_layers_pass(self) -> None:
        result = merge_layers(
            [
                ConfigLayer("base", {"server": {"host": "h"}, "debug": True}),
                ConfigLayer("env", {"server": {"port": 1}, "plugins": {"any": {"deep": 1}}}),
            ],
            allowed_keys=self.SCHEMA,
        )
        self.assertEqual(result.provenance["plugins.any.deep"], "env")

    def test_unknown_keys_are_listed_sorted_with_layer(self) -> None:
        layers = [
            ConfigLayer("base", {"debug": True}),
            ConfigLayer("env", {"zeta": 1, "server": {"tls": True, "host": "h"}, "alpha": 0}),
        ]
        with self.assertRaisesRegex(
            ConfigMergeError, r"layer 'env': unknown keys: alpha, server\.tls, zeta$"
        ):
            merge_layers(layers, allowed_keys=self.SCHEMA)

    def test_empty_schema_rejects_every_key(self) -> None:
        with self.assertRaises(ConfigMergeError):
            merge_layers([ConfigLayer("base", {"a": 1})], allowed_keys=[])
        self.assertEqual(merge_layers([ConfigLayer("base", {})], allowed_keys=[]), MergeResult())

    def test_validate_keys(self) -> None:
        data = {"server": {"host": "h", "extra": 1}, "debug": 1, "other": {"x": 1}}
        self.assertEqual(validate_keys(data, self.SCHEMA), ["other", "server.extra"])
        self.assertEqual(validate_keys({}, self.SCHEMA), [])
        self.assertEqual(validate_keys({"server": "flat"}, self.SCHEMA), [])

    def test_validate_keys_rejects_malformed_data(self) -> None:
        for data in ([], {"a.b": 1}, {"a": math.nan}):
            with self.subTest(data=data):
                with self.assertRaises(ConfigMergeError):
                    validate_keys(data, self.SCHEMA)  # type: ignore[arg-type]

    def test_rejects_malformed_schemas(self) -> None:
        for schema in ("debug", b"debug", 5, [""], ["a..b"], [".a"], ["a."], [1]):
            with self.subTest(schema=schema):
                with self.assertRaises(ConfigMergeError):
                    validate_keys({}, schema)  # type: ignore[arg-type]
                with self.assertRaises(ConfigMergeError):
                    merge_layers([], allowed_keys=schema)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
