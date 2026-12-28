import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28b_config_merge_007 import ConfigLayer, MergeResult, merge_layers, parse_layer

SCHEMA = {
    "debug": None,
    "db": {"host": None, "port": None, "options": None},
    "features": None,
}


class TestMergeLayers(unittest.TestCase):
    def test_later_layers_override_and_nested_objects_merge(self) -> None:
        result = merge_layers(
            [
                ConfigLayer("defaults", {"debug": False, "db": {"host": "localhost", "port": 5432}}),
                ConfigLayer("project", {"db": {"port": 6543}}),
                ConfigLayer("env", {"debug": True}),
            ]
        )
        self.assertEqual(result.config, {"db": {"host": "localhost", "port": 6543}, "debug": True})
        self.assertEqual(
            dict(result.provenance),
            {"db.host": "defaults", "db.port": "project", "debug": "env"},
        )
        self.assertEqual(result.source_of("db.port"), "project")

    def test_lists_and_null_replace_rather_than_merge(self) -> None:
        result = merge_layers(
            [
                ConfigLayer("a", {"features": ["x", "y"], "debug": True}),
                ConfigLayer("b", {"features": ["z"], "debug": None}),
            ]
        )
        self.assertEqual(result.config, {"debug": None, "features": ["z"]})
        self.assertEqual(dict(result.provenance), {"debug": "b", "features": "b"})

    def test_scalar_replacing_object_drops_nested_provenance(self) -> None:
        result = merge_layers(
            [
                ConfigLayer("a", {"db": {"host": "h", "port": 1}}),
                ConfigLayer("b", {"db": "sqlite:///x"}),
            ]
        )
        self.assertEqual(result.config, {"db": "sqlite:///x"})
        self.assertEqual(dict(result.provenance), {"db": "b"})

    def test_object_replacing_scalar_attributes_all_new_leaves(self) -> None:
        result = merge_layers(
            [
                ConfigLayer("a", {"db": "sqlite"}),
                ConfigLayer("b", {"db": {"host": "h", "options": {"ssl": True}}}),
            ]
        )
        self.assertEqual(result.config, {"db": {"host": "h", "options": {"ssl": True}}})
        self.assertEqual(dict(result.provenance), {"db.host": "b", "db.options.ssl": "b"})

    def test_empty_inputs(self) -> None:
        self.assertEqual(merge_layers([]), MergeResult(config={}, provenance={}))
        result = merge_layers([ConfigLayer("a", {}), ConfigLayer("b", {})])
        self.assertEqual(result.config, {})
        self.assertEqual(dict(result.provenance), {})

    def test_empty_object_merges_without_changing_values(self) -> None:
        result = merge_layers([ConfigLayer("a", {"db": {"port": 1}}), ConfigLayer("b", {"db": {}})])
        self.assertEqual(result.config, {"db": {"port": 1}})
        self.assertEqual(dict(result.provenance), {"db.port": "a"})

    def test_boundary_values_are_kept(self) -> None:
        values = {"zero": 0, "neg": -1, "big": 2**63, "float": 1e308, "empty": "", "false": False}
        result = merge_layers([ConfigLayer("a", values)])
        self.assertEqual(result.config, dict(sorted(values.items())))

    def test_tuples_become_lists(self) -> None:
        result = merge_layers([ConfigLayer("a", {"features": ("x", ("y",))})])
        self.assertEqual(result.config, {"features": ["x", ["y"]]})

    def test_output_order_is_deterministic(self) -> None:
        forward = merge_layers([ConfigLayer("a", {"b": 1, "a": {"z": 1, "y": 2}})])
        backward = merge_layers([ConfigLayer("a", {"a": {"y": 2, "z": 1}, "b": 1})])
        self.assertEqual(list(forward.config), ["a", "b"])
        self.assertEqual(list(forward.config["a"]), ["y", "z"])
        self.assertEqual(list(forward.provenance), ["a.y", "a.z", "b"])
        self.assertEqual(forward, backward)

    def test_inputs_are_not_mutated(self) -> None:
        base = {"db": {"host": "h"}}
        override = {"db": {"port": 2}}
        result = merge_layers([ConfigLayer("a", base), ConfigLayer("b", override)])
        self.assertEqual(base, {"db": {"host": "h"}})
        self.assertEqual(override, {"db": {"port": 2}})
        result.config["db"]["host"] = "changed"
        self.assertEqual(base["db"]["host"], "h")

    def test_result_is_immutable(self) -> None:
        result = merge_layers([ConfigLayer("a", {"debug": True})])
        with self.assertRaises(FrozenInstanceError):
            result.config = {}  # type: ignore[misc]
        with self.assertRaises(TypeError):
            result.provenance["debug"] = "x"  # type: ignore[index]

    def test_source_of_unknown_path_raises(self) -> None:
        result = merge_layers([ConfigLayer("a", {"db": {"port": 1}})])
        for path in ("db", "missing", ""):
            with self.subTest(path=path), self.assertRaises(KeyError):
                result.source_of(path)


class TestSchemaValidation(unittest.TestCase):
    def test_known_keys_pass(self) -> None:
        result = merge_layers(
            [ConfigLayer("a", {"debug": True, "db": {"port": 1, "options": {"anything": [1]}}})],
            schema=SCHEMA,
        )
        self.assertEqual(result.config["db"]["options"], {"anything": [1]})

    def test_unknown_keys_raise_with_path_and_layer(self) -> None:
        cases = [
            ({"verbose": True}, "'verbose'"),
            ({"db": {"user": "x"}}, "'db.user'"),
        ]
        for data, path in cases:
            with self.subTest(data=data):
                with self.assertRaises(ValueError) as ctx:
                    merge_layers([ConfigLayer("ok", {}), ConfigLayer("env", data)], schema=SCHEMA)
                self.assertIn(path, str(ctx.exception))
                self.assertIn("'env'", str(ctx.exception))

    def test_section_must_be_object(self) -> None:
        with self.assertRaisesRegex(ValueError, "'db' must be an object"):
            merge_layers([ConfigLayer("a", {"db": "sqlite"})], schema=SCHEMA)

    def test_empty_schema_rejects_any_key(self) -> None:
        self.assertEqual(merge_layers([ConfigLayer("a", {})], schema={}).config, {})
        with self.assertRaises(ValueError):
            merge_layers([ConfigLayer("a", {"x": 1})], schema={})

    def test_malformed_schema_raises(self) -> None:
        for schema, error in (
            ([], TypeError),
            ({"db": "str"}, TypeError),
            ({"": None}, ValueError),
            ({"a.b": None}, ValueError),
            ({1: None}, ValueError),
        ):
            with self.subTest(schema=schema), self.assertRaises(error):
                merge_layers([], schema=schema)  # type: ignore[arg-type]


class TestInvalidInputs(unittest.TestCase):
    def test_layers_must_be_sequence_of_config_layers(self) -> None:
        for layers in ("abc", None, {"a": 1}, (x for x in [])):
            with self.subTest(layers=layers), self.assertRaises(TypeError):
                merge_layers(layers)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            merge_layers([{"debug": True}])  # type: ignore[list-item]

    def test_layer_names_must_be_non_empty_and_unique(self) -> None:
        for name in ("", "   ", None, 3):
            with self.subTest(name=name), self.assertRaises(ValueError):
                merge_layers([ConfigLayer(name, {})])  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "duplicate layer name 'a'"):
            merge_layers([ConfigLayer("a", {}), ConfigLayer("a", {})])

    def test_layer_data_must_be_mapping(self) -> None:
        for data in (None, [], "x", 1):
            with self.subTest(data=data), self.assertRaises(TypeError):
                merge_layers([ConfigLayer("a", data)])  # type: ignore[arg-type]

    def test_malformed_keys_raise(self) -> None:
        for data, error in (
            ({1: "x"}, TypeError),
            ({"": 1}, ValueError),
            ({"a.b": 1}, ValueError),
            ({"db": {None: 1}}, TypeError),
        ):
            with self.subTest(data=data), self.assertRaises(error):
                merge_layers([ConfigLayer("a", data)])  # type: ignore[dict-item]

    def test_non_json_values_raise(self) -> None:
        for value, error in (
            (float("nan"), ValueError),
            (float("inf"), ValueError),
            ({1, 2}, TypeError),
            (object(), TypeError),
            (b"bytes", TypeError),
            ([1, {"x": float("-inf")}], ValueError),
        ):
            with self.subTest(value=value), self.assertRaises(error):
                merge_layers([ConfigLayer("a", {"k": value})])


class TestParseLayer(unittest.TestCase):
    def test_parses_object(self) -> None:
        layer = parse_layer("file", '{"db": {"port": 5432}, "debug": false}')
        self.assertEqual(layer, ConfigLayer("file", {"db": {"port": 5432}, "debug": False}))

    def test_parsed_layers_merge(self) -> None:
        result = merge_layers([parse_layer("a", '{"x": 1}'), parse_layer("b", '{"x": 2, "y": [1]}')])
        self.assertEqual(result.config, {"x": 2, "y": [1]})
        self.assertEqual(dict(result.provenance), {"x": "b", "y": "b"})

    def test_rejects_malformed_json(self) -> None:
        for text in ("", "{", "[1, 2]", "3", '{"a": NaN}', '{"a": Infinity}', '{"a": 1, "a": 2}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_layer("bad", text)

    def test_rejects_non_text(self) -> None:
        with self.assertRaises(TypeError):
            parse_layer("bad", b"{}")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
