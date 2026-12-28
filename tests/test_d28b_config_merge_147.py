import unittest

from repo_ready.d28b_config_merge_147 import (
    MAX_DEPTH,
    ConfigLayer,
    MergedConfig,
    load_layer_json,
    merge_layers,
)


def layer(name, data):
    return ConfigLayer(name=name, data=data)


class TestHappyPaths(unittest.TestCase):
    def test_later_layers_override_scalars(self):
        result = merge_layers(
            [layer("base", {"port": 80}), layer("env", {"port": 8080})]
        )
        self.assertEqual(result.values, {"port": 8080})
        self.assertEqual(result.provenance, {"port": "env"})

    def test_nested_objects_merge_key_by_key(self):
        result = merge_layers(
            [
                layer("base", {"db": {"host": "a", "port": 5432}}),
                layer("local", {"db": {"port": 6543}, "debug": True}),
            ]
        )
        self.assertEqual(
            result.values, {"db": {"host": "a", "port": 6543}, "debug": True}
        )
        self.assertEqual(
            result.provenance,
            {"db.host": "base", "db.port": "local", "debug": "local"},
        )

    def test_lists_replace_rather_than_concatenate(self):
        result = merge_layers(
            [layer("a", {"tags": [1, 2]}), layer("b", {"tags": [3]})]
        )
        self.assertEqual(result.values, {"tags": [3]})
        self.assertEqual(result.provenance, {"tags": "b"})

    def test_provenance_tracks_first_layer_when_untouched(self):
        result = merge_layers(
            [layer("base", {"x": {"y": 1}}), layer("top", {"z": 2})]
        )
        self.assertEqual(result.source_of("x.y"), "base")
        self.assertEqual(result.source_of("z"), "top")

    def test_scalar_replaced_by_object_and_back(self):
        result = merge_layers(
            [
                layer("a", {"k": 1}),
                layer("b", {"k": {"deep": "x"}}),
            ]
        )
        self.assertEqual(result.values, {"k": {"deep": "x"}})
        self.assertEqual(result.provenance, {"k.deep": "b"})
        result = merge_layers(
            [layer("a", {"k": {"deep": "x"}}), layer("b", {"k": 2})]
        )
        self.assertEqual(result.values, {"k": 2})
        self.assertEqual(result.provenance, {"k": "b"})

    def test_null_replaces_object(self):
        result = merge_layers([layer("a", {"k": {"v": 1}}), layer("b", {"k": None})])
        self.assertEqual(result.values, {"k": None})
        self.assertEqual(result.provenance, {"k": "b"})

    def test_empty_object_replaces_and_is_a_leaf(self):
        result = merge_layers([layer("a", {"k": {"v": 1}}), layer("b", {"k": {}})])
        self.assertEqual(result.values, {"k": {}})
        self.assertEqual(result.provenance, {"k": "b"})
        result = merge_layers([layer("a", {"k": {}}), layer("b", {"k": {"v": 1}})])
        self.assertEqual(result.values, {"k": {"v": 1}})
        self.assertEqual(result.provenance, {"k.v": "b"})

    def test_inputs_are_not_mutated_or_aliased(self):
        data = {"nested": {"items": [1]}}
        source = layer("a", data)
        data["nested"]["items"].append(2)
        result = merge_layers([source])
        self.assertEqual(result.values, {"nested": {"items": [1]}})
        result.values["nested"]["items"].append(9)
        self.assertEqual(merge_layers([source]).values, {"nested": {"items": [1]}})

    def test_output_keys_are_sorted(self):
        result = merge_layers([layer("a", {"b": 1, "a": {"z": 1, "y": 2}})])
        self.assertEqual(list(result.values), ["a", "b"])
        self.assertEqual(list(result.values["a"]), ["y", "z"])
        self.assertEqual(list(result.provenance), ["a.y", "a.z", "b"])

    def test_layers_recorded_in_order(self):
        result = merge_layers([layer("z", {}), layer("a", {})])
        self.assertEqual(result.layers, ("z", "a"))
        self.assertIsInstance(result, MergedConfig)

    def test_deterministic_across_runs(self):
        layers = [layer("a", {"q": 1, "p": {"s": 2}}), layer("b", {"p": {"r": 3}})]
        self.assertEqual(merge_layers(layers), merge_layers(layers))

    def test_schema_accepts_valid_layers(self):
        schema = {"db.port": int, "db.host": str, "tags": (list, type(None))}
        result = merge_layers(
            [layer("a", {"db": {"host": "h", "port": 1}, "tags": None})], schema
        )
        self.assertEqual(result.values, {"db": {"host": "h", "port": 1}, "tags": None})


class TestEdgeCases(unittest.TestCase):
    def test_no_layers_gives_empty_result(self):
        result = merge_layers([])
        self.assertEqual(result.values, {})
        self.assertEqual(result.provenance, {})
        self.assertEqual(result.layers, ())

    def test_tuple_of_layers_accepted(self):
        result = merge_layers((layer("a", {"k": 1}),))
        self.assertEqual(result.values, {"k": 1})

    def test_empty_layer_data(self):
        result = merge_layers([layer("a", {}), layer("b", {"k": 1})])
        self.assertEqual(result.values, {"k": 1})
        self.assertEqual(result.provenance, {"k": "b"})

    def test_default_layer_data_is_empty(self):
        self.assertEqual(ConfigLayer("a").data, {})

    def test_empty_schema_rejects_any_key(self):
        with self.assertRaises(ValueError):
            merge_layers([layer("a", {"k": 1})], {})
        self.assertEqual(merge_layers([layer("a", {})], {}).values, {})

    def test_bool_is_not_an_int(self):
        with self.assertRaises(TypeError):
            merge_layers([layer("a", {"n": True})], {"n": int})
        self.assertEqual(
            merge_layers([layer("a", {"n": True})], {"n": (bool, int)}).values,
            {"n": True},
        )

    def test_int_is_not_a_float_in_schema(self):
        with self.assertRaises(TypeError):
            merge_layers([layer("a", {"r": 1})], {"r": float})

    def test_boundary_large_int_and_float(self):
        big = 10**400
        result = merge_layers([layer("a", {"big": big, "f": 1e308})])
        self.assertEqual(result.values["big"], big)
        self.assertEqual(result.values["f"], 1e308)

    def test_nesting_at_limit_is_accepted(self):
        data = leaf = {}
        for _ in range(MAX_DEPTH - 1):
            leaf["n"] = {}
            leaf = leaf["n"]
        leaf["v"] = 1
        merge_layers([layer("a", data)])

    def test_nesting_beyond_limit_rejected(self):
        data = leaf = {}
        for _ in range(MAX_DEPTH + 5):
            leaf["n"] = {}
            leaf = leaf["n"]
        with self.assertRaises(ValueError):
            layer("a", data)

    def test_source_of_unknown_path_raises_key_error(self):
        result = merge_layers([layer("a", {"k": 1})])
        with self.assertRaises(KeyError):
            result.source_of("missing")
        with self.assertRaises(KeyError):
            result.source_of("k.nested")

    def test_load_layer_json_happy_path(self):
        loaded = load_layer_json("file", '{"a": {"b": [1, "x", null]}}')
        self.assertEqual(loaded.name, "file")
        self.assertEqual(loaded.data, {"a": {"b": [1, "x", None]}})

    def test_load_layer_json_round_trip_merge(self):
        result = merge_layers(
            [load_layer_json("base", '{"a": 1}'), load_layer_json("x", '{"a": 2}')]
        )
        self.assertEqual(result.values, {"a": 2})


class TestInvalidInputs(unittest.TestCase):
    def test_layers_must_be_sequence(self):
        with self.assertRaises(TypeError):
            merge_layers(layer("a", {}))
        with self.assertRaises(TypeError):
            merge_layers(None)
        with self.assertRaises(TypeError):
            merge_layers("abc")

    def test_layer_items_must_be_config_layers(self):
        with self.assertRaises(TypeError):
            merge_layers([{"name": "a", "data": {}}])
        with self.assertRaises(TypeError):
            merge_layers([None])

    def test_duplicate_layer_names_rejected(self):
        with self.assertRaises(ValueError):
            merge_layers([layer("a", {}), layer("a", {"k": 1})])

    def test_layer_name_must_be_nonempty_str(self):
        with self.assertRaises(TypeError):
            ConfigLayer(name=1, data={})
        with self.assertRaises(ValueError):
            ConfigLayer(name="", data={})
        with self.assertRaises(ValueError):
            ConfigLayer(name="   ", data={})

    def test_layer_data_must_be_mapping(self):
        with self.assertRaises(TypeError):
            ConfigLayer(name="a", data=[("k", 1)])
        with self.assertRaises(TypeError):
            ConfigLayer(name="a", data=None)
        with self.assertRaises(TypeError):
            ConfigLayer(name="a", data="{}")

    def test_non_str_keys_rejected(self):
        with self.assertRaises(TypeError):
            ConfigLayer(name="a", data={1: "x"})
        with self.assertRaises(TypeError):
            ConfigLayer(name="a", data={("k",): "x"})

    def test_empty_and_dotted_keys_rejected(self):
        with self.assertRaises(ValueError):
            ConfigLayer(name="a", data={"": 1})
        with self.assertRaises(ValueError):
            ConfigLayer(name="a", data={"a.b": 1})
        with self.assertRaises(ValueError):
            ConfigLayer(name="a", data={"outer": {"in.ner": 1}})

    def test_unsupported_value_types_rejected(self):
        for bad in [(1, 2), {1, 2}, b"raw", object(), complex(1, 2)]:
            with self.subTest(value=bad):
                with self.assertRaises(TypeError):
                    ConfigLayer(name="a", data={"k": bad})

    def test_unsupported_value_inside_list_rejected(self):
        with self.assertRaises(TypeError):
            ConfigLayer(name="a", data={"k": [1, {2}]})

    def test_non_finite_floats_rejected(self):
        for bad in [float("nan"), float("inf"), float("-inf")]:
            with self.subTest(value=bad):
                with self.assertRaises(ValueError):
                    ConfigLayer(name="a", data={"k": bad})

    def test_self_referencing_object_rejected(self):
        cyclic = {}
        cyclic["self"] = cyclic
        with self.assertRaises(ValueError):
            ConfigLayer(name="a", data=cyclic)

    def test_schema_must_be_mapping(self):
        with self.assertRaises(TypeError):
            merge_layers([], ["k"])
        with self.assertRaises(TypeError):
            merge_layers([], "k")

    def test_schema_keys_and_types_validated(self):
        with self.assertRaises(TypeError):
            merge_layers([], {1: int})
        with self.assertRaises(ValueError):
            merge_layers([], {"": int})
        with self.assertRaises(ValueError):
            merge_layers([], {"a..b": int})
        with self.assertRaises(ValueError):
            merge_layers([], {"a": ()})
        with self.assertRaises(TypeError):
            merge_layers([], {"a": "int"})
        with self.assertRaises(TypeError):
            merge_layers([], {"a": (int, 3)})

    def test_unknown_key_rejected_by_schema(self):
        with self.assertRaises(ValueError):
            merge_layers([layer("a", {"typo": 1})], {"port": int})

    def test_unknown_nested_key_rejected_by_schema(self):
        with self.assertRaises(ValueError):
            merge_layers([layer("a", {"db": {"prot": 1}})], {"db.port": int})

    def test_wrong_type_rejected_by_schema(self):
        with self.assertRaises(TypeError):
            merge_layers([layer("a", {"port": "80"})], {"port": int})

    def test_object_where_scalar_expected_rejected(self):
        with self.assertRaises(ValueError):
            merge_layers([layer("a", {"db": {"port": 1}})], {"db": int})

    def test_invalid_layer_caught_even_if_later_layer_overrides(self):
        with self.assertRaises(ValueError):
            merge_layers(
                [layer("a", {"bogus": 1}), layer("b", {"port": 1})],
                {"port": int},
            )

    def test_load_layer_json_rejects_bad_input(self):
        with self.assertRaises(TypeError):
            load_layer_json("a", b"{}")
        with self.assertRaises(TypeError):
            load_layer_json("a", None)
        with self.assertRaises(ValueError):
            load_layer_json("a", "{not json")
        with self.assertRaises(ValueError):
            load_layer_json("a", "[1, 2]")
        with self.assertRaises(ValueError):
            load_layer_json("a", '{"k": NaN}')
        with self.assertRaises(ValueError):
            load_layer_json("a", '{"k": Infinity}')

    def test_load_layer_json_validates_name(self):
        with self.assertRaises(ValueError):
            load_layer_json("", "{}")
        with self.assertRaises(TypeError):
            load_layer_json(None, "{}")

    def test_source_of_rejects_non_str_path(self):
        result = merge_layers([layer("a", {"k": 1})])
        with self.assertRaises(TypeError):
            result.source_of(None)
        with self.assertRaises(TypeError):
            result.source_of(("k",))


if __name__ == "__main__":
    unittest.main()
