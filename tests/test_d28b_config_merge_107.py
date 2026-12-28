import unittest
from dataclasses import FrozenInstanceError
from types import MappingProxyType

from repo_ready.d28b_config_merge_107 import (
    ConfigLayer,
    ConfigMergeError,
    MergeResult,
    layer_from_json,
    merge_layers,
)

SCHEMA = {
    "server": {"host": None, "port": None, "tls": {"enabled": None}},
    "features": None,
    "name": None,
}


class TestMergeLayers(unittest.TestCase):
    def test_empty_sequence_yields_empty_result(self) -> None:
        self.assertEqual(merge_layers([]), MergeResult(config={}, provenance={}))

    def test_single_layer_records_every_leaf(self) -> None:
        result = merge_layers([ConfigLayer("defaults", {"a": 1, "b": {"c": "x"}})])
        self.assertEqual(result.config, {"a": 1, "b": {"c": "x"}})
        self.assertEqual(result.provenance, {"a": "defaults", "b.c": "defaults"})

    def test_later_layers_override_and_nested_objects_merge(self) -> None:
        result = merge_layers(
            [
                ConfigLayer("defaults", {"server": {"host": "localhost", "port": 80}, "debug": False}),
                ConfigLayer("project", {"server": {"port": 8080}}),
                ConfigLayer("env", {"debug": True}),
            ]
        )
        self.assertEqual(
            result.config,
            {"server": {"host": "localhost", "port": 8080}, "debug": True},
        )
        self.assertEqual(
            result.provenance,
            {"debug": "env", "server.host": "defaults", "server.port": "project"},
        )
        self.assertEqual(result.source_of("server.port"), "project")

    def test_lists_are_replaced_not_concatenated(self) -> None:
        result = merge_layers(
            [ConfigLayer("a", {"tags": [1, 2]}), ConfigLayer("b", {"tags": [3]})]
        )
        self.assertEqual(result.config, {"tags": [3]})
        self.assertEqual(result.provenance, {"tags": "b"})

    def test_scalar_replaces_object_and_drops_its_provenance(self) -> None:
        result = merge_layers(
            [ConfigLayer("a", {"db": {"host": "h", "port": 1}}), ConfigLayer("b", {"db": None})]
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
        empty = merge_layers([ConfigLayer("a", {"extra": {}})])
        self.assertEqual(empty.config, {"extra": {}})
        self.assertEqual(empty.provenance, {"extra": "a"})

        filled = merge_layers(
            [ConfigLayer("a", {"extra": {}}), ConfigLayer("b", {"extra": {"k": 0}})]
        )
        self.assertEqual(filled.provenance, {"extra.k": "b"})

    def test_empty_object_does_not_clear_existing_keys(self) -> None:
        result = merge_layers(
            [ConfigLayer("a", {"extra": {"k": 1}}), ConfigLayer("b", {"extra": {}})]
        )
        self.assertEqual(result.config, {"extra": {"k": 1}})
        self.assertEqual(result.provenance, {"extra.k": "a"})

    def test_empty_layer_changes_nothing(self) -> None:
        result = merge_layers([ConfigLayer("a", {"x": 1}), ConfigLayer("b", {})])
        self.assertEqual(result.config, {"x": 1})
        self.assertEqual(result.provenance, {"x": "a"})

    def test_boundary_json_values_are_kept(self) -> None:
        data = {"zero": 0, "neg": -1, "big": 2**63, "f": 0.0, "s": "", "flag": False, "none": None}
        result = merge_layers([ConfigLayer("a", data)])
        self.assertEqual(result.config, data)

    def test_ordering_is_deterministic(self) -> None:
        layers = [ConfigLayer("a", {"z": 1, "m": {"y": 1, "b": 2}}), ConfigLayer("b", {"a": 1, "z": 2})]
        result = merge_layers(layers)
        self.assertEqual(list(result.config), ["z", "m", "a"])
        self.assertEqual(list(result.provenance), ["a", "m.b", "m.y", "z"])
        self.assertEqual(merge_layers(layers), result)

    def test_inputs_are_not_mutated_or_aliased(self) -> None:
        base = {"server": {"tags": ["a"]}}
        result = merge_layers([ConfigLayer("a", base), ConfigLayer("b", {"server": {"port": 1}})])
        result.config["server"]["tags"].append("b")
        self.assertEqual(base, {"server": {"tags": ["a"]}})

    def test_accepts_read_only_mappings(self) -> None:
        result = merge_layers([ConfigLayer("a", MappingProxyType({"x": {"y": 1}}))])
        self.assertEqual(result.config, {"x": {"y": 1}})
        self.assertIsInstance(result.config["x"], dict)

    def test_layer_is_frozen(self) -> None:
        layer = ConfigLayer("a", {})
        with self.assertRaises(FrozenInstanceError):
            layer.name = "b"  # type: ignore[misc]

    def test_source_of_unknown_path_raises_key_error(self) -> None:
        with self.assertRaises(KeyError):
            merge_layers([ConfigLayer("a", {"x": 1})]).source_of("y")


class TestSchemaValidation(unittest.TestCase):
    def test_known_keys_pass(self) -> None:
        result = merge_layers(
            [
                ConfigLayer("defaults", {"server": {"host": "h", "tls": {"enabled": False}}}),
                ConfigLayer("env", {"server": {"port": 443}, "features": {"anything": [1]}}),
            ],
            schema=SCHEMA,
        )
        self.assertEqual(result.config["server"], {"host": "h", "tls": {"enabled": False}, "port": 443})
        self.assertEqual(result.provenance["features.anything"], "env")

    def test_unknown_top_level_key(self) -> None:
        with self.assertRaisesRegex(ConfigMergeError, "layer 'env': unknown key 'colour'"):
            merge_layers([ConfigLayer("env", {"colour": "red"})], schema=SCHEMA)

    def test_unknown_nested_key(self) -> None:
        with self.assertRaisesRegex(ConfigMergeError, "unknown key 'server.tls.cert'"):
            merge_layers([ConfigLayer("a", {"server": {"tls": {"cert": "x"}}})], schema=SCHEMA)

    def test_section_requires_object(self) -> None:
        with self.assertRaisesRegex(ConfigMergeError, "server must be an object"):
            merge_layers([ConfigLayer("a", {"server": 1})], schema=SCHEMA)

    def test_failure_in_later_layer_rejects_whole_merge(self) -> None:
        with self.assertRaisesRegex(ConfigMergeError, "layer 'b'"):
            merge_layers(
                [ConfigLayer("a", {"name": "ok"}), ConfigLayer("b", {"bogus": 1})],
                schema=SCHEMA,
            )

    def test_empty_schema_rejects_any_key(self) -> None:
        self.assertEqual(merge_layers([ConfigLayer("a", {})], schema={}).config, {})
        with self.assertRaises(ConfigMergeError):
            merge_layers([ConfigLayer("a", {"x": 1})], schema={})

    def test_malformed_schema(self) -> None:
        for schema in ([], {"": None}, {"a.b": None}, {"a": {1: None}}):
            with self.subTest(schema=schema), self.assertRaises(ConfigMergeError):
                merge_layers([], schema=schema)  # type: ignore[arg-type]


class TestInvalidInput(unittest.TestCase):
    def test_layers_must_be_a_sequence_of_layers(self) -> None:
        for layers in ("ab", {"a": 1}, None, [{"x": 1}]):
            with self.subTest(layers=layers), self.assertRaises(ConfigMergeError):
                merge_layers(layers)  # type: ignore[arg-type]

    def test_layer_names_must_be_non_empty_and_unique(self) -> None:
        for name in ("", "  ", None):
            with self.subTest(name=name), self.assertRaises(ConfigMergeError):
                merge_layers([ConfigLayer(name, {})])  # type: ignore[arg-type]
        with self.assertRaisesRegex(ConfigMergeError, "duplicate layer name 'a'"):
            merge_layers([ConfigLayer("a", {}), ConfigLayer("a", {})])

    def test_layer_data_must_be_an_object(self) -> None:
        with self.assertRaisesRegex(ConfigMergeError, "<root> must be an object"):
            merge_layers([ConfigLayer("a", [1, 2])])  # type: ignore[arg-type]

    def test_bad_keys(self) -> None:
        for data in ({1: "x"}, {"": 1}, {"a.b": 1}, {"a": {"b.c": 1}}):
            with self.subTest(data=data), self.assertRaises(ConfigMergeError):
                merge_layers([ConfigLayer("a", data)])  # type: ignore[arg-type]

    def test_non_json_values(self) -> None:
        values = (float("nan"), float("inf"), (1, 2), {1, 2}, b"x", object(), [1, [float("-inf")]], [{1: 2}])
        for value in values:
            with self.subTest(value=value), self.assertRaises(ConfigMergeError):
                merge_layers([ConfigLayer("a", {"k": value})])

    def test_error_names_the_offending_path(self) -> None:
        with self.assertRaisesRegex(ConfigMergeError, r"a\.b\[1\] has non-JSON type tuple"):
            merge_layers([ConfigLayer("x", {"a": {"b": [0, (1,)]}})])


class TestLayerFromJson(unittest.TestCase):
    def test_parses_object(self) -> None:
        layer = layer_from_json("file", '{"a": {"b": [1, null, true]}}')
        self.assertEqual(layer, ConfigLayer("file", {"a": {"b": [1, None, True]}}))

    def test_round_trip_through_merge(self) -> None:
        result = merge_layers(
            [layer_from_json("defaults", '{"port": 80}'), layer_from_json("env", '{"port": 81}')]
        )
        self.assertEqual(result.provenance, {"port": "env"})

    def test_rejects_malformed_json(self) -> None:
        for text in ("", "{", "[1]", '"x"', "null", '{"a": 1, "a": 2}', '{"a": NaN}', '{"a": Infinity}'):
            with self.subTest(text=text), self.assertRaisesRegex(ConfigMergeError, "layer 'f'"):
                layer_from_json("f", text)

    def test_rejects_non_string_text(self) -> None:
        with self.assertRaises(ConfigMergeError):
            layer_from_json("f", b"{}")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
