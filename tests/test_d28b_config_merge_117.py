import unittest

from repo_ready.d28b_config_merge_117 import (
    ConfigLayer,
    ConfigMergeError,
    MergeResult,
    merge_layers,
    unknown_keys,
)


class TestConfigLayer(unittest.TestCase):
    def test_from_json_decodes_object(self) -> None:
        layer = ConfigLayer.from_json("base", '{"a": {"b": 1}}')
        self.assertEqual(layer.name, "base")
        self.assertEqual(layer.data, {"a": {"b": 1}})

    def test_data_is_snapshotted(self) -> None:
        data = {"a": {"b": 1}}
        layer = ConfigLayer("base", data)
        data["a"]["b"] = object()
        self.assertEqual(layer.data, {"a": {"b": 1}})

    def test_invalid_names(self) -> None:
        for name in ("", "   ", None, 3):
            with self.subTest(name=name):
                with self.assertRaises(ConfigMergeError):
                    ConfigLayer(name, {})  # type: ignore[arg-type]

    def test_non_object_data(self) -> None:
        for data in ([], "x", 1, None):
            with self.subTest(data=data):
                with self.assertRaises(ConfigMergeError):
                    ConfigLayer("base", data)  # type: ignore[arg-type]

    def test_malformed_json(self) -> None:
        with self.assertRaisesRegex(ConfigMergeError, "not valid JSON"):
            ConfigLayer.from_json("base", "{not json")
        with self.assertRaisesRegex(ConfigMergeError, "JSON object"):
            ConfigLayer.from_json("base", "[1, 2]")
        with self.assertRaises(ConfigMergeError):
            ConfigLayer.from_json("base", b"{}")  # type: ignore[arg-type]

    def test_invalid_keys(self) -> None:
        for data in ({"": 1}, {"a.b": 1}, {1: "x"}, {"a": {"b.c": 1}}):
            with self.subTest(data=data):
                with self.assertRaisesRegex(ConfigMergeError, "key"):
                    ConfigLayer("base", data)  # type: ignore[arg-type]

    def test_invalid_values(self) -> None:
        bad_values = (float("nan"), float("inf"), (1, 2), {1, 2}, b"x", object())
        for value in bad_values:
            with self.subTest(value=value):
                with self.assertRaises(ConfigMergeError):
                    ConfigLayer("base", {"a": [value]})

    def test_error_reports_location(self) -> None:
        with self.assertRaisesRegex(ConfigMergeError, r"'a\.b\[1\]'"):
            ConfigLayer("base", {"a": {"b": [1, float("nan")]}})

    def test_json_scalars_accepted(self) -> None:
        data = {"n": None, "t": True, "i": -0, "f": 1.5, "s": "", "l": [], "o": {}}
        self.assertEqual(ConfigLayer("base", data).data, data)


class TestMergeLayers(unittest.TestCase):
    def test_empty_layers(self) -> None:
        self.assertEqual(merge_layers([]), MergeResult(config={}, provenance={}))

    def test_single_empty_layer(self) -> None:
        result = merge_layers([ConfigLayer("base", {})])
        self.assertEqual(result.config, {})
        self.assertEqual(result.provenance, {})

    def test_deep_merge_with_provenance(self) -> None:
        base = ConfigLayer("base", {"db": {"host": "localhost", "port": 5432}, "debug": False})
        prod = ConfigLayer("prod", {"db": {"host": "db.internal"}, "workers": 4})
        result = merge_layers([base, prod])
        self.assertEqual(
            result.config,
            {"db": {"host": "db.internal", "port": 5432}, "debug": False, "workers": 4},
        )
        self.assertEqual(
            result.provenance,
            {"db.host": "prod", "db.port": "base", "debug": "base", "workers": "prod"},
        )
        self.assertEqual(result.source_of("db.port"), "base")

    def test_scalar_replaces_object_and_drops_nested_provenance(self) -> None:
        base = ConfigLayer("base", {"db": {"host": "h", "port": 1}})
        over = ConfigLayer("over", {"db": None})
        result = merge_layers([base, over])
        self.assertEqual(result.config, {"db": None})
        self.assertEqual(result.provenance, {"db": "over"})

    def test_object_replaces_scalar(self) -> None:
        base = ConfigLayer("base", {"db": "sqlite"})
        over = ConfigLayer("over", {"db": {"host": "h"}})
        result = merge_layers([base, over])
        self.assertEqual(result.config, {"db": {"host": "h"}})
        self.assertEqual(result.provenance, {"db.host": "over"})

    def test_lists_replace_not_concatenate(self) -> None:
        base = ConfigLayer("base", {"tags": ["a", "b"]})
        over = ConfigLayer("over", {"tags": ["c"]})
        result = merge_layers([base, over])
        self.assertEqual(result.config, {"tags": ["c"]})
        self.assertEqual(result.provenance, {"tags": "over"})

    def test_empty_object_is_leaf_then_noop(self) -> None:
        first = merge_layers([ConfigLayer("base", {"opts": {}})])
        self.assertEqual(first.config, {"opts": {}})
        self.assertEqual(first.provenance, {"opts": "base"})

        second = merge_layers(
            [ConfigLayer("base", {"opts": {"x": 1}}), ConfigLayer("over", {"opts": {}})]
        )
        self.assertEqual(second.config, {"opts": {"x": 1}})
        self.assertEqual(second.provenance, {"opts.x": "base"})

    def test_filling_empty_object_replaces_leaf_provenance(self) -> None:
        result = merge_layers(
            [ConfigLayer("base", {"opts": {}}), ConfigLayer("over", {"opts": {"x": 1}})]
        )
        self.assertEqual(result.config, {"opts": {"x": 1}})
        self.assertEqual(result.provenance, {"opts.x": "over"})

    def test_later_layer_wins_across_many_layers(self) -> None:
        layers = [ConfigLayer(f"l{i}", {"level": i, f"only{i}": True}) for i in range(5)]
        result = merge_layers(layers)
        self.assertEqual(result.config["level"], 4)
        self.assertEqual(result.provenance["level"], "l4")
        self.assertEqual(result.provenance["only0"], "l0")

    def test_deterministic_sorted_output(self) -> None:
        a = ConfigLayer("a", {"z": 1, "m": {"y": 2, "b": 3}})
        b = ConfigLayer("b", {"c": 4, "m": {"a": 5}})
        result = merge_layers([a, b])
        self.assertEqual(list(result.config), ["c", "m", "z"])
        self.assertEqual(list(result.config["m"]), ["a", "b", "y"])
        self.assertEqual(list(result.provenance), ["c", "m.a", "m.b", "m.y", "z"])
        self.assertEqual(merge_layers([a, b]), result)

    def test_inputs_not_mutated_and_outputs_independent(self) -> None:
        base = ConfigLayer("base", {"db": {"opts": [1, {"k": "v"}]}})
        over = ConfigLayer("over", {"db": {"port": 1}})
        result = merge_layers([base, over])
        result.config["db"]["opts"][1]["k"] = "changed"
        self.assertEqual(base.data, {"db": {"opts": [1, {"k": "v"}]}})
        self.assertEqual(over.data, {"db": {"port": 1}})
        self.assertEqual(merge_layers([base, over]).config["db"]["opts"][1], {"k": "v"})

    def test_invalid_layers_argument(self) -> None:
        for layers in (None, "base", {"base": {}}, [{"a": 1}]):
            with self.subTest(layers=layers):
                with self.assertRaisesRegex(ConfigMergeError, "sequence of ConfigLayer"):
                    merge_layers(layers)  # type: ignore[arg-type]

    def test_duplicate_layer_names(self) -> None:
        with self.assertRaisesRegex(ConfigMergeError, "duplicate layer name 'base'"):
            merge_layers([ConfigLayer("base", {}), ConfigLayer("base", {})])

    def test_source_of_unknown_path(self) -> None:
        result = merge_layers([ConfigLayer("base", {"db": {"host": "h"}})])
        with self.assertRaisesRegex(ConfigMergeError, "no leaf value"):
            result.source_of("db")


class TestSchemaValidation(unittest.TestCase):
    SCHEMA = ("db.host", "db.port", "features", "debug")

    def test_allowed_keys_pass(self) -> None:
        layers = [
            ConfigLayer("base", {"db": {"host": "h", "port": 1}, "debug": True}),
            ConfigLayer("over", {"features": {"beta": {"x": 1}}}),
        ]
        result = merge_layers(layers, allowed_keys=self.SCHEMA)
        self.assertEqual(result.provenance["features.beta.x"], "over")

    def test_ancestor_of_schema_path_allowed_as_empty_object(self) -> None:
        result = merge_layers([ConfigLayer("base", {"db": {}})], allowed_keys=self.SCHEMA)
        self.assertEqual(result.config, {"db": {}})

    def test_unknown_keys_rejected_with_layer_name(self) -> None:
        layers = [
            ConfigLayer("base", {"db": {"host": "h"}}),
            ConfigLayer("over", {"db": {"user": "u"}, "zeta": 1, "alpha": 2}),
        ]
        with self.assertRaisesRegex(
            ConfigMergeError, r"layer 'over' has unknown keys: alpha, db\.user, zeta$"
        ):
            merge_layers(layers, allowed_keys=self.SCHEMA)

    def test_empty_schema_rejects_everything_but_empty_config(self) -> None:
        self.assertEqual(merge_layers([ConfigLayer("base", {})], allowed_keys=[]).config, {})
        with self.assertRaises(ConfigMergeError):
            merge_layers([ConfigLayer("base", {"a": 1})], allowed_keys=[])

    def test_unknown_keys_function(self) -> None:
        data = {"db": {"host": "h", "pass": "hunter2"}, "x": [1]}
        self.assertEqual(unknown_keys(data, self.SCHEMA), ("db.pass", "x"))
        self.assertEqual(unknown_keys({}, self.SCHEMA), ())

    def test_prefix_is_not_a_path_segment_match(self) -> None:
        self.assertEqual(unknown_keys({"debugger": 1}, ["debug"]), ("debugger",))

    def test_invalid_schema(self) -> None:
        for schema in ("db.host", None, ["", "a"], ["a..b"], [".a"], [1]):
            with self.subTest(schema=schema):
                with self.assertRaises(ConfigMergeError):
                    unknown_keys({}, schema)  # type: ignore[arg-type]

    def test_unknown_keys_requires_object(self) -> None:
        with self.assertRaisesRegex(ConfigMergeError, "JSON object"):
            unknown_keys([], ["a"])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
