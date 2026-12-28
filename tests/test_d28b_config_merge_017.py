import unittest

from repo_ready.d28b_config_merge_017 import (
    ConfigLayer,
    ConfigMergeError,
    MergeResult,
    format_path,
    merge_layers,
    parse_layer,
    validate_schema_keys,
)


class TestFormatPath(unittest.TestCase):
    def test_root_and_nested(self) -> None:
        self.assertEqual(format_path(()), "<root>")
        self.assertEqual(format_path(("a", "b", "c")), "a.b.c")


class TestConfigLayer(unittest.TestCase):
    def test_copies_and_sorts_data(self) -> None:
        source = {"b": 1, "a": {"y": [1, {"k": 2}], "x": None}}
        layer = ConfigLayer("base", source)
        source["a"]["y"].append(3)
        self.assertEqual(layer.data, {"a": {"x": None, "y": [1, {"k": 2}]}, "b": 1})
        self.assertEqual(list(layer.data), ["a", "b"])

    def test_accepts_empty_and_boundary_values(self) -> None:
        data = {"zero": 0, "false": False, "none": None, "empty": "", "big": 2**80, "neg": -1.5}
        self.assertEqual(ConfigLayer("edge", data).data, dict(sorted(data.items())))
        self.assertEqual(ConfigLayer("empty", {}).data, {})

    def test_rejects_bad_names(self) -> None:
        for name in ("", "   ", None, 3):
            with self.subTest(name=name):
                with self.assertRaises(ConfigMergeError):
                    ConfigLayer(name, {})  # type: ignore[arg-type]

    def test_rejects_non_object_data(self) -> None:
        for data in ([], "x", None, 1):
            with self.subTest(data=data):
                with self.assertRaisesRegex(ConfigMergeError, "expected an object"):
                    ConfigLayer("bad", data)  # type: ignore[arg-type]

    def test_rejects_non_string_keys(self) -> None:
        with self.assertRaisesRegex(ConfigMergeError, r"layer 'bad': a: object key 1"):
            ConfigLayer("bad", {"a": {1: "x"}})

    def test_rejects_non_json_values(self) -> None:
        cases = [
            ({"a": (1, 2)}, "a: unsupported value type tuple"),
            ({"a": [1, {2}]}, r"a\.\[1\]: unsupported value type set"),
            ({"a": float("nan")}, "non-finite"),
            ({"a": {"b": float("inf")}}, r"a\.b: non-finite"),
        ]
        for data, pattern in cases:
            with self.subTest(pattern=pattern):
                with self.assertRaisesRegex(ConfigMergeError, pattern):
                    ConfigLayer("bad", data)


class TestMergeLayers(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(merge_layers([]), MergeResult(config={}, provenance={}))
        result = merge_layers([ConfigLayer("a", {}), ConfigLayer("b", {})])
        self.assertEqual(result.config, {})
        self.assertEqual(result.provenance, {})

    def test_deep_merge_with_provenance(self) -> None:
        defaults = ConfigLayer(
            "defaults",
            {"db": {"host": "localhost", "port": 5432}, "debug": False, "tags": ["a"]},
        )
        user = ConfigLayer("user", {"db": {"port": 6543, "name": "app"}, "tags": ["b", "c"]})
        result = merge_layers([defaults, user])
        self.assertEqual(
            result.config,
            {
                "db": {"host": "localhost", "name": "app", "port": 6543},
                "debug": False,
                "tags": ["b", "c"],
            },
        )
        self.assertEqual(
            result.provenance,
            {
                ("db", "host"): "defaults",
                ("db", "name"): "user",
                ("db", "port"): "user",
                ("debug",): "defaults",
                ("tags",): "user",
            },
        )
        self.assertEqual(result.source_of(["db", "port"]), "user")

    def test_output_order_is_sorted_and_independent_of_input_order(self) -> None:
        first = merge_layers([ConfigLayer("a", {"z": 1, "m": {"y": 1, "b": 2}})])
        second = merge_layers([ConfigLayer("a", {"m": {"b": 2, "y": 1}, "z": 1})])
        self.assertEqual(list(first.config), ["m", "z"])
        self.assertEqual(list(first.config["m"]), ["b", "y"])
        self.assertEqual(list(first.provenance), list(second.provenance))
        self.assertEqual(list(first.provenance), [("m", "b"), ("m", "y"), ("z",)])

    def test_falsy_values_override(self) -> None:
        result = merge_layers(
            [ConfigLayer("a", {"x": 5, "y": "on", "z": True}),
             ConfigLayer("b", {"x": 0, "y": None, "z": False})]
        )
        self.assertEqual(result.config, {"x": 0, "y": None, "z": False})
        self.assertEqual(set(result.provenance.values()), {"b"})

    def test_scalar_replaces_object_and_drops_its_provenance(self) -> None:
        result = merge_layers(
            [ConfigLayer("a", {"db": {"host": "h", "port": 1}}), ConfigLayer("b", {"db": None})]
        )
        self.assertEqual(result.config, {"db": None})
        self.assertEqual(result.provenance, {("db",): "b"})

    def test_object_replaces_scalar(self) -> None:
        result = merge_layers(
            [ConfigLayer("a", {"db": "sqlite"}), ConfigLayer("b", {"db": {"host": "h"}})]
        )
        self.assertEqual(result.config, {"db": {"host": "h"}})
        self.assertEqual(result.provenance, {("db", "host"): "b"})

    def test_empty_object_handling(self) -> None:
        result = merge_layers(
            [ConfigLayer("a", {"opts": {}, "keep": {"k": 1}}), ConfigLayer("b", {"keep": {}})]
        )
        self.assertEqual(result.config, {"keep": {"k": 1}, "opts": {}})
        self.assertEqual(result.provenance, {("keep", "k"): "a", ("opts",): "a"})

        filled = merge_layers(
            [ConfigLayer("a", {"opts": {}}), ConfigLayer("b", {"opts": {"x": 1}})]
        )
        self.assertEqual(filled.provenance, {("opts", "x"): "b"})

    def test_result_is_detached_from_layers(self) -> None:
        layer = ConfigLayer("a", {"list": [1], "obj": {"k": 1}})
        result = merge_layers([layer])
        result.config["list"].append(2)
        result.config["obj"]["k"] = 9
        self.assertEqual(layer.data, {"list": [1], "obj": {"k": 1}})

    def test_three_layers_last_wins(self) -> None:
        layers = [ConfigLayer(name, {"v": index}) for index, name in enumerate("abc")]
        result = merge_layers(layers)
        self.assertEqual(result.config, {"v": 2})
        self.assertEqual(result.source_of(("v",)), "c")

    def test_source_of_unknown_path(self) -> None:
        result = merge_layers([ConfigLayer("a", {"x": {"y": 1}})])
        with self.assertRaises(KeyError):
            result.source_of(["x"])
        with self.assertRaises(KeyError):
            result.source_of([])

    def test_rejects_invalid_layer_collections(self) -> None:
        with self.assertRaisesRegex(ConfigMergeError, "must be a sequence"):
            merge_layers("abc")  # type: ignore[arg-type]
        with self.assertRaisesRegex(ConfigMergeError, "must be a sequence"):
            merge_layers(layer for layer in [ConfigLayer("a", {})])  # type: ignore[arg-type]
        with self.assertRaisesRegex(ConfigMergeError, r"layers\[1\]: expected a ConfigLayer"):
            merge_layers([ConfigLayer("a", {}), {"x": 1}])  # type: ignore[list-item]

    def test_rejects_duplicate_layer_names(self) -> None:
        with self.assertRaisesRegex(ConfigMergeError, "duplicate layer name 'a'"):
            merge_layers([ConfigLayer("a", {}), ConfigLayer("a", {})])


class TestSchemaValidation(unittest.TestCase):
    SCHEMA = {"db": {"host": None, "port": None}, "debug": None}

    def test_allowed_keys_merge(self) -> None:
        result = merge_layers(
            [ConfigLayer("a", {"db": {"host": "h"}}), ConfigLayer("b", {"debug": {"any": [1]}})],
            schema=self.SCHEMA,
        )
        self.assertEqual(result.config, {"db": {"host": "h"}, "debug": {"any": [1]}})

    def test_unknown_top_level_key(self) -> None:
        with self.assertRaisesRegex(
            ConfigMergeError, "layer 'b': colour: key is not allowed by the schema"
        ):
            merge_layers(
                [ConfigLayer("a", {"debug": True}), ConfigLayer("b", {"colour": "red"})],
                schema=self.SCHEMA,
            )

    def test_unknown_nested_key_reported_in_sorted_order(self) -> None:
        layer = ConfigLayer("a", {"db": {"zone": 1, "name": "x"}})
        with self.assertRaisesRegex(ConfigMergeError, r"db\.name: key is not allowed"):
            validate_schema_keys(layer, self.SCHEMA)

    def test_schema_object_expected(self) -> None:
        with self.assertRaisesRegex(ConfigMergeError, "db: schema expects an object, got str"):
            validate_schema_keys(ConfigLayer("a", {"db": "sqlite"}), self.SCHEMA)

    def test_empty_schema_rejects_everything_but_empty_layers(self) -> None:
        self.assertEqual(merge_layers([ConfigLayer("a", {})], schema={}).config, {})
        with self.assertRaises(ConfigMergeError):
            merge_layers([ConfigLayer("a", {"x": 1})], schema={})

    def test_malformed_schema(self) -> None:
        for schema in ([], {"a": 1}, {1: None}, {"a": {"b": "x"}}):
            with self.subTest(schema=schema):
                with self.assertRaisesRegex(ConfigMergeError, "schema"):
                    merge_layers([], schema=schema)  # type: ignore[arg-type]

    def test_validate_requires_layer(self) -> None:
        with self.assertRaisesRegex(ConfigMergeError, "expected a ConfigLayer"):
            validate_schema_keys({"db": {}}, self.SCHEMA)  # type: ignore[arg-type]


class TestParseLayer(unittest.TestCase):
    def test_parses_object(self) -> None:
        layer = parse_layer("file", '{"b": [1, 2.5], "a": {"c": null}}')
        self.assertEqual(layer, ConfigLayer("file", {"a": {"c": None}, "b": [1, 2.5]}))

    def test_rejects_malformed_json(self) -> None:
        cases = [
            ("{", "invalid JSON"),
            ("", "invalid JSON"),
            ("[1]", "expected an object"),
            ('{"a": 1, "a": 2}', "duplicate object key 'a'"),
            ('{"a": NaN}', "non-finite number NaN"),
            ('{"a": -Infinity}', "non-finite number -Infinity"),
        ]
        for text, pattern in cases:
            with self.subTest(text=text):
                with self.assertRaisesRegex(ConfigMergeError, pattern):
                    parse_layer("file", text)

    def test_rejects_non_text(self) -> None:
        with self.assertRaisesRegex(ConfigMergeError, "text must be a str"):
            parse_layer("file", b"{}")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
