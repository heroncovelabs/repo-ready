import copy
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28b_config_merge_067 import ConfigLayer, MergeResult, merge_config_layers

DEFAULTS = ConfigLayer(
    "defaults",
    {"server": {"host": "localhost", "port": 8080}, "debug": False, "tags": ["a"]},
)
PROJECT = ConfigLayer("project", {"server": {"port": 9000}, "tags": ["b", "c"]})
USER = ConfigLayer("user", {"debug": True, "server": {"tls": {"enabled": True}}})

SCHEMA = {
    "server": {"host": None, "port": None, "tls": {"enabled": None}},
    "debug": None,
    "tags": None,
}


class TestMergeConfigLayers(unittest.TestCase):
    def test_deep_merge_with_provenance(self) -> None:
        result = merge_config_layers([DEFAULTS, PROJECT, USER])
        self.assertEqual(
            result.config,
            {
                "debug": True,
                "server": {"host": "localhost", "port": 9000, "tls": {"enabled": True}},
                "tags": ["b", "c"],
            },
        )
        self.assertEqual(
            result.provenance,
            {
                "debug": "user",
                "server.host": "defaults",
                "server.port": "project",
                "server.tls.enabled": "user",
                "tags": "project",
            },
        )
        self.assertEqual(result.source_of("server.port"), "project")
        with self.assertRaises(KeyError):
            result.source_of("server")

    def test_empty_inputs(self) -> None:
        self.assertEqual(merge_config_layers([]), MergeResult(config={}, provenance={}))
        self.assertEqual(merge_config_layers([ConfigLayer("a", {})]).config, {})
        self.assertEqual(merge_config_layers([], schema={}).config, {})

    def test_single_layer_is_copied(self) -> None:
        values = {"x": {"y": [1, {"z": 2}]}}
        result = merge_config_layers([ConfigLayer("only", values)])
        self.assertEqual(result.config, values)
        result.config["x"]["y"][1]["z"] = 99
        self.assertEqual(values["x"]["y"][1]["z"], 2)

    def test_inputs_not_mutated(self) -> None:
        before = copy.deepcopy([DEFAULTS.values, PROJECT.values, USER.values])
        merge_config_layers([DEFAULTS, PROJECT, USER])
        self.assertEqual([DEFAULTS.values, PROJECT.values, USER.values], before)

    def test_scalar_replaces_section_and_drops_provenance(self) -> None:
        result = merge_config_layers([DEFAULTS, ConfigLayer("flat", {"server": "off"})])
        self.assertEqual(result.config["server"], "off")
        self.assertEqual(result.provenance["server"], "flat")
        self.assertNotIn("server.host", result.provenance)

    def test_section_replaces_scalar(self) -> None:
        layers = [ConfigLayer("a", {"db": "sqlite"}), ConfigLayer("b", {"db": {"url": "pg"}})]
        result = merge_config_layers(layers)
        self.assertEqual(result.config, {"db": {"url": "pg"}})
        self.assertEqual(result.provenance, {"db.url": "b"})

    def test_empty_object_is_leaf_until_filled(self) -> None:
        layers = [ConfigLayer("a", {"opts": {}}), ConfigLayer("b", {"opts": {"k": 1}})]
        self.assertEqual(merge_config_layers(layers[:1]).provenance, {"opts": "a"})
        result = merge_config_layers(layers)
        self.assertEqual(result.config, {"opts": {"k": 1}})
        self.assertEqual(result.provenance, {"opts.k": "b"})

    def test_empty_object_does_not_clear_section(self) -> None:
        result = merge_config_layers([DEFAULTS, ConfigLayer("empty", {"server": {}})])
        self.assertEqual(result.config["server"], {"host": "localhost", "port": 8080})
        self.assertEqual(result.provenance["server.port"], "defaults")

    def test_null_overrides_value(self) -> None:
        result = merge_config_layers([DEFAULTS, ConfigLayer("unset", {"debug": None})])
        self.assertIsNone(result.config["debug"])
        self.assertEqual(result.provenance["debug"], "unset")

    def test_boundary_scalar_values(self) -> None:
        values = {"zero": 0, "neg": -1.5, "big": 2**63, "empty": "", "list": [], "flag": False}
        self.assertEqual(merge_config_layers([ConfigLayer("a", values)]).config, values)

    def test_deterministic_sorted_output(self) -> None:
        layer = ConfigLayer("a", {"b": 1, "a": {"z": 1, "y": 2}, "c": [{"k2": 1, "k1": 2}]})
        result = merge_config_layers([layer])
        self.assertEqual(list(result.config), ["a", "b", "c"])
        self.assertEqual(list(result.config["a"]), ["y", "z"])
        self.assertEqual(list(result.config["c"][0]), ["k1", "k2"])
        self.assertEqual(list(result.provenance), ["a.y", "a.z", "b", "c"])
        self.assertEqual(result, merge_config_layers([layer]))

    def test_later_layer_wins_order_matters(self) -> None:
        a = ConfigLayer("a", {"k": 1})
        b = ConfigLayer("b", {"k": 2})
        self.assertEqual(merge_config_layers([a, b]).config, {"k": 2})
        self.assertEqual(merge_config_layers([b, a]).provenance, {"k": "a"})

    def test_accepts_tuple_of_layers(self) -> None:
        self.assertEqual(merge_config_layers((DEFAULTS,)).config["debug"], False)

    def test_schema_accepts_known_keys(self) -> None:
        result = merge_config_layers([DEFAULTS, PROJECT, USER], schema=SCHEMA)
        self.assertEqual(result, merge_config_layers([DEFAULTS, PROJECT, USER]))

    def test_schema_leaf_accepts_any_json_value(self) -> None:
        result = merge_config_layers([ConfigLayer("a", {"extra": {"free": [1]}})], schema={"extra": None})
        self.assertEqual(result.config, {"extra": {"free": [1]}})

    def test_schema_rejects_unknown_key(self) -> None:
        with self.assertRaisesRegex(ValueError, r"layer 'u'.*'server\.tls\.mode'"):
            merge_config_layers([ConfigLayer("u", {"server": {"tls": {"mode": "x"}}})], schema=SCHEMA)
        with self.assertRaisesRegex(ValueError, "unknown config key 'colour'"):
            merge_config_layers([ConfigLayer("u", {"colour": "red"})], schema=SCHEMA)

    def test_schema_rejects_scalar_for_section(self) -> None:
        with self.assertRaisesRegex(ValueError, "'server' must be an object"):
            merge_config_layers([ConfigLayer("u", {"server": 1})], schema=SCHEMA)


class TestInvalidInputs(unittest.TestCase):
    def test_invalid_layer_name(self) -> None:
        for bad in ("", "   "):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ConfigLayer(bad, {})
        with self.assertRaises(TypeError):
            ConfigLayer(1, {})  # type: ignore[arg-type]

    def test_values_must_be_mapping(self) -> None:
        for bad in ([], "x", None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                ConfigLayer("a", bad)  # type: ignore[arg-type]

    def test_layers_must_be_sequence_of_config_layers(self) -> None:
        for bad in ("abc", None, {"a": {}}, [{"a": 1}]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                merge_config_layers(bad)  # type: ignore[arg-type]

    def test_duplicate_layer_names(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate layer name 'a'"):
            merge_config_layers([ConfigLayer("a", {}), ConfigLayer("a", {})])

    def test_invalid_keys(self) -> None:
        for values, error in (
            ({"": 1}, ValueError),
            ({"a.b": 1}, ValueError),
            ({"ok": {"x.y": 1}}, ValueError),
            ({1: "x"}, TypeError),
            ({"ok": [{2: 1}]}, TypeError),
        ):
            with self.subTest(values=values), self.assertRaises(error):
                merge_config_layers([ConfigLayer("a", values)])

    def test_non_json_values(self) -> None:
        for value in ({1, 2}, (1, 2), b"x", object(), [1, {3}]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                merge_config_layers([ConfigLayer("a", {"k": value})])

    def test_non_finite_floats(self) -> None:
        for value in (float("nan"), float("inf"), [float("-inf")]):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "finite"):
                merge_config_layers([ConfigLayer("a", {"k": value})])

    def test_invalid_schema(self) -> None:
        for schema, error in (([], TypeError), ({"a.b": None}, ValueError), ({"a": {1: None}}, TypeError)):
            with self.subTest(schema=schema), self.assertRaises(error):
                merge_config_layers([], schema=schema)  # type: ignore[arg-type]

    def test_schema_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            merge_config_layers([], SCHEMA)  # type: ignore[misc]

    def test_dataclasses_are_frozen(self) -> None:
        result = merge_config_layers([DEFAULTS])
        with self.assertRaises(FrozenInstanceError):
            result.config = {}  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            DEFAULTS.name = "x"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
