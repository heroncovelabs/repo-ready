import unittest

from repo_ready.d28b_config_merge_097 import (
    ConfigLayer,
    MergeResult,
    SchemaError,
    merge_layers,
)


def _merge(*layers: tuple[str, dict], **kwargs) -> MergeResult:
    return merge_layers([ConfigLayer(name, data) for name, data in layers], **kwargs)


class TestMergeLayers(unittest.TestCase):
    def test_no_layers_gives_empty_result(self) -> None:
        result = merge_layers([])
        self.assertEqual(result.config, {})
        self.assertEqual(result.provenance, {})

    def test_single_layer_is_copied(self) -> None:
        data = {"db": {"host": "localhost", "port": 5432}, "tags": ["a"]}
        result = _merge(("defaults", data))
        self.assertEqual(result.config, data)
        self.assertIsNot(result.config["db"], data["db"])
        self.assertIsNot(result.config["tags"], data["tags"])
        self.assertEqual(
            result.provenance,
            {"db.host": "defaults", "db.port": "defaults", "tags": "defaults"},
        )

    def test_nested_mappings_merge_and_later_layers_win(self) -> None:
        result = _merge(
            ("defaults", {"db": {"host": "localhost", "port": 5432}, "debug": False}),
            ("user", {"db": {"port": 6543}}),
            ("env", {"debug": True}),
        )
        self.assertEqual(
            result.config,
            {"db": {"host": "localhost", "port": 6543}, "debug": True},
        )
        self.assertEqual(
            result.provenance,
            {"db.host": "defaults", "db.port": "user", "debug": "env"},
        )
        self.assertEqual(result.source_of("db.port"), "user")

    def test_lists_are_replaced_not_concatenated(self) -> None:
        result = _merge(("a", {"x": [1, 2]}), ("b", {"x": [3]}))
        self.assertEqual(result.config, {"x": [3]})
        self.assertEqual(result.provenance, {"x": "b"})

    def test_scalar_replaces_mapping(self) -> None:
        result = _merge(("a", {"x": {"y": 1, "z": 2}}), ("b", {"x": None}))
        self.assertEqual(result.config, {"x": None})
        self.assertEqual(result.provenance, {"x": "b"})

    def test_mapping_replaces_scalar(self) -> None:
        result = _merge(("a", {"x": 1}), ("b", {"x": {"y": 2}}))
        self.assertEqual(result.config, {"x": {"y": 2}})
        self.assertEqual(result.provenance, {"x.y": "b"})

    def test_empty_mapping_is_a_leaf(self) -> None:
        result = _merge(("a", {"x": {}}), ("b", {"x": {}}))
        self.assertEqual(result.config, {"x": {}})
        self.assertEqual(result.provenance, {"x": "a"})

    def test_empty_mapping_does_not_clear_existing(self) -> None:
        result = _merge(("a", {"x": {"y": 1}}), ("b", {"x": {}}))
        self.assertEqual(result.config, {"x": {"y": 1}})
        self.assertEqual(result.provenance, {"x.y": "a"})

    def test_empty_layer_changes_nothing(self) -> None:
        result = _merge(("a", {"x": 1}), ("b", {}))
        self.assertEqual(result.config, {"x": 1})
        self.assertEqual(result.provenance, {"x": "a"})

    def test_inputs_are_not_mutated(self) -> None:
        base = {"db": {"host": "h"}}
        override = {"db": {"port": 1}}
        result = _merge(("a", base), ("b", override))
        result.config["db"]["host"] = "changed"
        self.assertEqual(base, {"db": {"host": "h"}})
        self.assertEqual(override, {"db": {"port": 1}})

    def test_mappings_inside_lists_are_copied(self) -> None:
        data = {"servers": [{"name": "a"}]}
        result = _merge(("a", data))
        self.assertEqual(result.config, data)
        self.assertIsNot(result.config["servers"][0], data["servers"][0])

    def test_boundary_scalar_values(self) -> None:
        values = {
            "zero": 0,
            "neg": -1,
            "big": 10**30,
            "flag": False,
            "f": 1e308,
            "s": "",
        }
        result = _merge(("a", values))
        self.assertEqual(result.config, values)
        self.assertIs(result.config["flag"], False)

    def test_deterministic_ordering(self) -> None:
        result = _merge(("a", {"b": 1, "a": {"z": 1, "y": 2}}), ("c", {"c": 3, "b": 4}))
        self.assertEqual(list(result.config), ["b", "a", "c"])
        self.assertEqual(list(result.provenance), ["a.y", "a.z", "b", "c"])
        again = _merge(("a", {"b": 1, "a": {"z": 1, "y": 2}}), ("c", {"c": 3, "b": 4}))
        self.assertEqual(result, again)

    def test_accepts_tuple_of_layers(self) -> None:
        result = merge_layers((ConfigLayer("a", {"x": 1}),))
        self.assertEqual(result.config, {"x": 1})

    def test_source_of_unknown_path(self) -> None:
        result = _merge(("a", {"x": {"y": 1}}))
        with self.assertRaises(KeyError):
            result.source_of("x")


class TestSchemaValidation(unittest.TestCase):
    def test_known_keys_pass(self) -> None:
        result = _merge(
            ("a", {"db": {"host": "h"}, "debug": True}),
            schema_keys=["db.host", "debug"],
        )
        self.assertEqual(result.config, {"db": {"host": "h"}, "debug": True})

    def test_schema_prefix_admits_subtree(self) -> None:
        result = _merge(
            ("a", {"db": {"host": "h", "opts": {"ssl": True}}}),
            schema_keys=["db"],
        )
        self.assertEqual(result.provenance, {"db.host": "a", "db.opts.ssl": "a"})

    def test_unknown_keys_are_reported_sorted(self) -> None:
        with self.assertRaises(SchemaError) as ctx:
            _merge(
                ("a", {"zeta": 1, "db": {"host": "h", "user": "u"}}),
                ("b", {"alpha": {}, "zeta": 2}),
                schema_keys=["db.host"],
            )
        self.assertEqual(ctx.exception.unknown_keys, ("alpha", "db.user", "zeta"))
        self.assertIn("alpha, db.user, zeta", str(ctx.exception))
        self.assertIsInstance(ctx.exception, ValueError)

    def test_scalar_at_container_path_is_unknown(self) -> None:
        with self.assertRaises(SchemaError) as ctx:
            _merge(("a", {"db": 5}), schema_keys=["db.host"])
        self.assertEqual(ctx.exception.unknown_keys, ("db",))

    def test_empty_schema_rejects_any_key(self) -> None:
        self.assertEqual(_merge(("a", {}), schema_keys=[]).config, {})
        with self.assertRaises(SchemaError):
            _merge(("a", {"x": 1}), schema_keys=[])

    def test_malformed_schema_keys(self) -> None:
        for bad in ("", "a..b", ".a", "a."):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                _merge(("a", {}), schema_keys=[bad])
        with self.assertRaises(TypeError):
            _merge(("a", {}), schema_keys=[1])
        with self.assertRaises(TypeError):
            _merge(("a", {}), schema_keys="db")


class TestInvalidInput(unittest.TestCase):
    def test_layer_name_validation(self) -> None:
        with self.assertRaises(TypeError):
            ConfigLayer(1, {})
        for bad in ("", "   "):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ConfigLayer(bad, {})

    def test_layer_data_must_be_mapping(self) -> None:
        for bad in ([], "x", None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                ConfigLayer("a", bad)

    def test_layers_must_be_sequence_of_layers(self) -> None:
        for bad in ("abc", None, {"a": {}}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                merge_layers(bad)
        with self.assertRaises(TypeError):
            merge_layers([{"x": 1}])

    def test_duplicate_layer_names(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate layer name"):
            _merge(("a", {}), ("a", {}))

    def test_malformed_keys(self) -> None:
        for bad in ("", "a.b"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                _merge(("a", {"x": {bad: 1}}))
        with self.assertRaisesRegex(TypeError, "non-string key"):
            _merge(("a", {1: "x"}))
        with self.assertRaises(TypeError):
            _merge(("a", {"x": [{2: "y"}]}))

    def test_non_finite_floats(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "non-finite"):
                    _merge(("a", {"x": [bad]}))

    def test_unsupported_value_types(self) -> None:
        for bad in ((1, 2), {1, 2}, b"x", object()):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(TypeError, "unsupported"):
                    _merge(("a", {"x": bad}))


if __name__ == "__main__":
    unittest.main()
