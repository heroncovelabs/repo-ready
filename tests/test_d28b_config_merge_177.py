import json
import unittest

from repo_ready.d28b_config_merge_177 import (
    ConfigLayer,
    ConfigMergeError,
    MergeResult,
    merge_layers,
)


class TestMergeLayers(unittest.TestCase):
    def test_empty_layer_sequence(self) -> None:
        result = merge_layers([])
        self.assertEqual(result, MergeResult(config={}, provenance={}))

    def test_single_empty_layer(self) -> None:
        result = merge_layers([ConfigLayer("defaults", {})])
        self.assertEqual(result.config, {})
        self.assertEqual(result.provenance, {})

    def test_deep_merge_with_provenance(self) -> None:
        defaults = ConfigLayer(
            "defaults",
            {"server": {"host": "localhost", "port": 8000}, "debug": False},
        )
        user = ConfigLayer("user", {"server": {"port": 9000}, "theme": "dark"})
        result = merge_layers([defaults, user])
        self.assertEqual(
            result.config,
            {
                "debug": False,
                "server": {"host": "localhost", "port": 9000},
                "theme": "dark",
            },
        )
        self.assertEqual(
            result.provenance,
            {
                "debug": "defaults",
                "server.host": "defaults",
                "server.port": "user",
                "theme": "user",
            },
        )
        self.assertEqual(result.source_of("server.port"), "user")

    def test_source_of_unknown_path(self) -> None:
        result = merge_layers([ConfigLayer("a", {"x": 1})])
        with self.assertRaises(KeyError):
            result.source_of("y")

    def test_lists_are_replaced_not_merged(self) -> None:
        result = merge_layers(
            [ConfigLayer("a", {"tags": [1, 2, 3]}), ConfigLayer("b", {"tags": [4]})]
        )
        self.assertEqual(result.config, {"tags": [4]})
        self.assertEqual(result.provenance, {"tags": "b"})

    def test_scalar_replaces_object_and_drops_old_provenance(self) -> None:
        result = merge_layers(
            [
                ConfigLayer("a", {"db": {"host": "h", "opts": {"ssl": True}}}),
                ConfigLayer("b", {"db": None}),
            ]
        )
        self.assertEqual(result.config, {"db": None})
        self.assertEqual(result.provenance, {"db": "b"})

    def test_object_replaces_scalar(self) -> None:
        result = merge_layers(
            [ConfigLayer("a", {"db": "sqlite"}), ConfigLayer("b", {"db": {"host": "h"}})]
        )
        self.assertEqual(result.config, {"db": {"host": "h"}})
        self.assertEqual(result.provenance, {"db.host": "b"})

    def test_empty_object_is_a_leaf_until_filled(self) -> None:
        first = merge_layers([ConfigLayer("a", {"plugins": {}})])
        self.assertEqual(first.provenance, {"plugins": "a"})
        filled = merge_layers(
            [ConfigLayer("a", {"plugins": {}}), ConfigLayer("b", {"plugins": {"x": 1}})]
        )
        self.assertEqual(filled.config, {"plugins": {"x": 1}})
        self.assertEqual(filled.provenance, {"plugins.x": "b"})

    def test_empty_object_does_not_clear_existing_object(self) -> None:
        result = merge_layers(
            [ConfigLayer("a", {"plugins": {"x": 1}}), ConfigLayer("b", {"plugins": {}})]
        )
        self.assertEqual(result.config, {"plugins": {"x": 1}})
        self.assertEqual(result.provenance, {"plugins.x": "a"})

    def test_boundary_values_are_preserved(self) -> None:
        data = {
            "big": 2**63,
            "neg": -1,
            "zero": 0,
            "float": -0.5,
            "flag": True,
            "none": None,
            "text": "",
            "unicode": "héllo",
        }
        result = merge_layers([ConfigLayer("a", data)])
        self.assertEqual(result.config, data)
        self.assertIs(result.config["flag"], True)

    def test_output_is_sorted_and_deterministic(self) -> None:
        layers = [
            ConfigLayer("a", {"z": {"b": 1, "a": 2}, "m": 1}),
            ConfigLayer("b", {"c": 3, "z": {"c": 4}}),
        ]
        first = merge_layers(layers)
        second = merge_layers(list(layers))
        self.assertEqual(list(first.config), ["c", "m", "z"])
        self.assertEqual(list(first.config["z"]), ["a", "b", "c"])
        self.assertEqual(list(first.provenance), ["c", "m", "z.a", "z.b", "z.c"])
        self.assertEqual(json.dumps(first.config), json.dumps(second.config))
        self.assertEqual(first.provenance, second.provenance)

    def test_inputs_are_not_mutated_and_result_is_independent(self) -> None:
        base = {"server": {"port": 1, "hosts": ["a"]}}
        override = {"server": {"port": 2}}
        snapshot = json.loads(json.dumps(base))
        result = merge_layers([ConfigLayer("a", base), ConfigLayer("b", override)])
        self.assertEqual(base, snapshot)
        result.config["server"]["hosts"].append("b")
        self.assertEqual(base["server"]["hosts"], ["a"])

    def test_three_layers_last_wins(self) -> None:
        result = merge_layers(
            [
                ConfigLayer("defaults", {"level": "info"}),
                ConfigLayer("project", {"level": "warn"}),
                ConfigLayer("env", {"level": "debug"}),
            ]
        )
        self.assertEqual(result.config, {"level": "debug"})
        self.assertEqual(result.provenance, {"level": "env"})

    def test_tuple_of_layers_is_accepted(self) -> None:
        result = merge_layers((ConfigLayer("a", {"x": 1}),))
        self.assertEqual(result.config, {"x": 1})


class TestSchema(unittest.TestCase):
    def test_known_keys_pass(self) -> None:
        result = merge_layers(
            [ConfigLayer("a", {"server": {"port": 1}, "debug": True})],
            schema=["server.port", "debug"],
        )
        self.assertEqual(result.config, {"debug": True, "server": {"port": 1}})

    def test_schema_entry_covers_subtree(self) -> None:
        result = merge_layers(
            [ConfigLayer("a", {"extras": {"any": {"depth": 1}}})], schema=["extras"]
        )
        self.assertEqual(result.provenance, {"extras.any.depth": "a"})

    def test_empty_object_ancestor_of_schema_path_is_permitted(self) -> None:
        result = merge_layers([ConfigLayer("a", {"server": {}})], schema=["server.port"])
        self.assertEqual(result.config, {"server": {}})

    def test_unknown_keys_are_reported_sorted(self) -> None:
        layers = [
            ConfigLayer("a", {"zeta": 1, "server": {"port": 1, "bogus": 2}}),
            ConfigLayer("b", {"alpha": 3}),
        ]
        with self.assertRaises(ConfigMergeError) as ctx:
            merge_layers(layers, schema=["server.port"])
        self.assertEqual(str(ctx.exception), "unknown config keys: alpha, server.bogus, zeta")

    def test_empty_schema_rejects_any_key(self) -> None:
        self.assertEqual(merge_layers([], schema=[]).config, {})
        with self.assertRaises(ConfigMergeError):
            merge_layers([ConfigLayer("a", {"x": 1})], schema=[])

    def test_malformed_schema(self) -> None:
        cases = ["server.port", ["", "a"], ["a..b"], [".a"], [1], 5]
        for schema in cases:
            with self.subTest(schema=schema):
                with self.assertRaises(ConfigMergeError):
                    merge_layers([], schema=schema)  # type: ignore[arg-type]


class TestInvalidInput(unittest.TestCase):
    def test_invalid_layer_names(self) -> None:
        for name in ["", "   ", None, 3]:
            with self.subTest(name=name):
                with self.assertRaises(ConfigMergeError):
                    ConfigLayer(name, {})  # type: ignore[arg-type]

    def test_non_object_data(self) -> None:
        for data in [[], "x", None, 1]:
            with self.subTest(data=data):
                with self.assertRaises(ConfigMergeError):
                    ConfigLayer("a", data)  # type: ignore[arg-type]

    def test_invalid_keys(self) -> None:
        for data in [{1: "x"}, {"": 1}, {"a.b": 1}, {"ok": {None: 1}}]:
            with self.subTest(data=data):
                with self.assertRaises(ConfigMergeError):
                    ConfigLayer("a", data)  # type: ignore[arg-type]

    def test_invalid_values(self) -> None:
        bad_values = [
            float("nan"),
            float("inf"),
            float("-inf"),
            (1, 2),
            {1, 2},
            b"bytes",
            object(),
            [1, [float("nan")]],
            {"nested": {"deep": (1,)}},
        ]
        for value in bad_values:
            with self.subTest(value=value):
                with self.assertRaises(ConfigMergeError):
                    ConfigLayer("a", {"key": value})

    def test_error_message_names_layer_and_path(self) -> None:
        with self.assertRaises(ConfigMergeError) as ctx:
            ConfigLayer("user", {"server": {"port": float("nan")}})
        self.assertIn("'user'", str(ctx.exception))
        self.assertIn("'server.port'", str(ctx.exception))

    def test_invalid_layers_argument(self) -> None:
        for layers in [None, "abc", {"a": 1}, [{"a": 1}]]:
            with self.subTest(layers=layers):
                with self.assertRaises(ConfigMergeError):
                    merge_layers(layers)  # type: ignore[arg-type]

    def test_duplicate_layer_names(self) -> None:
        with self.assertRaises(ConfigMergeError) as ctx:
            merge_layers([ConfigLayer("a", {}), ConfigLayer("a", {"x": 1})])
        self.assertIn("duplicate layer name 'a'", str(ctx.exception))

    def test_config_merge_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(ConfigMergeError, ValueError))


if __name__ == "__main__":
    unittest.main()
