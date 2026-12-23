import math
import unittest
from collections import OrderedDict

from repo_ready.json_flatten_dot_codec_a23p2 import (
    KeyCollisionError,
    flatten,
    unflatten,
)


class FlattenTestCase(unittest.TestCase):
    def test_nested_objects_and_arrays(self) -> None:
        data = {"a": {"b": 1, "c": [10, {"d": "x"}]}, "e": None}
        self.assertEqual(
            flatten(data),
            {"a.b": 1, "a.c.0": 10, "a.c.1.d": "x", "e": None},
        )

    def test_scalar_leaf_types(self) -> None:
        data = {"n": None, "t": True, "f": False, "i": -3, "x": 1.5, "s": "hi"}
        self.assertEqual(flatten(data), data)

    def test_key_order_is_depth_first_input_order(self) -> None:
        data = {"z": {"b": 1, "a": 2}, "m": [3, 4], "a": 5}
        self.assertEqual(list(flatten(data)), ["z.b", "z.a", "m.0", "m.1", "a"])

    def test_empty_root(self) -> None:
        self.assertEqual(flatten({}), {})

    def test_empty_containers_are_leaves(self) -> None:
        self.assertEqual(flatten({"a": {}, "b": [], "c": [[]]}), {"a": {}, "b": [], "c.0": []})

    def test_empty_container_leaves_are_fresh_copies(self) -> None:
        inner: dict = {}
        flat = flatten({"a": inner})
        self.assertIsNot(flat["a"], inner)

    def test_dots_and_backslashes_in_keys_are_escaped(self) -> None:
        self.assertEqual(flatten({"a.b": {"c\\d": 1}}), {"a\\.b.c\\\\d": 1})

    def test_digit_keys_are_escaped(self) -> None:
        self.assertEqual(flatten({"0": {"12": 1, "01": 2}}), {"\\0.\\12": 1, "\\0.\\01": 2})

    def test_non_ascii_digit_keys_are_not_escaped(self) -> None:
        self.assertEqual(flatten({"١": 1, "²": 2}), {"١": 1, "²": 2})

    def test_empty_keys(self) -> None:
        self.assertEqual(flatten({"": 1, "a": {"": 2}, "b": {"": {"": 3}}}), {"": 1, "a.": 2, "b..": 3})

    def test_accepts_any_mapping(self) -> None:
        self.assertEqual(flatten(OrderedDict([("a", OrderedDict([("b", 1)]))])), {"a.b": 1})

    def test_does_not_mutate_input(self) -> None:
        data = {"a": [1, {"b": 2}]}
        flatten(data)
        self.assertEqual(data, {"a": [1, {"b": 2}]})

    def test_shared_non_cyclic_subtree_is_allowed(self) -> None:
        shared = {"x": 1}
        self.assertEqual(flatten({"a": shared, "b": shared}), {"a.x": 1, "b.x": 1})

    def test_rejects_non_mapping_root(self) -> None:
        for root in ([1], "a", 1, None, ("a", 1)):
            with self.subTest(root=root):
                with self.assertRaises(TypeError):
                    flatten(root)  # type: ignore[arg-type]

    def test_rejects_non_str_keys(self) -> None:
        with self.assertRaisesRegex(TypeError, "path 'a'"):
            flatten({"a": {1: "x"}})  # type: ignore[dict-item]

    def test_rejects_unsupported_values(self) -> None:
        for value in ((1, 2), {1, 2}, b"x", object(), 1j):
            with self.subTest(value=value):
                with self.assertRaisesRegex(TypeError, "path 'a.0'"):
                    flatten({"a": [value]})

    def test_rejects_non_finite_floats(self) -> None:
        for value in (math.nan, math.inf, -math.inf):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "non-finite"):
                    flatten({"a": value})

    def test_rejects_cycles(self) -> None:
        data: dict = {"a": []}
        data["a"].append(data)
        with self.assertRaisesRegex(ValueError, "cyclic"):
            flatten(data)


class UnflattenTestCase(unittest.TestCase):
    def test_nested_objects_and_arrays(self) -> None:
        flat = {"a.b": 1, "a.c.0": 10, "a.c.1.d": "x", "e": None}
        self.assertEqual(unflatten(flat), {"a": {"b": 1, "c": [10, {"d": "x"}]}, "e": None})

    def test_empty_input(self) -> None:
        self.assertEqual(unflatten({}), {})

    def test_arrays_are_built_in_index_order(self) -> None:
        self.assertEqual(unflatten({"a.2": "c", "a.0": "a", "a.1": "b"}), {"a": ["a", "b", "c"]})

    def test_objects_keep_first_appearance_order(self) -> None:
        result = unflatten({"z.b": 1, "m": 2, "z.a": 3})
        self.assertEqual(list(result), ["z", "m"])
        self.assertEqual(list(result["z"]), ["b", "a"])

    def test_escapes_are_decoded(self) -> None:
        self.assertEqual(unflatten({"a\\.b.c\\\\d": 1}), {"a.b": {"c\\d": 1}})

    def test_escaped_digits_are_object_keys(self) -> None:
        self.assertEqual(unflatten({"a.\\0": 1, "a.\\12": 2}), {"a": {"0": 1, "12": 2}})

    def test_escape_of_ordinary_character_is_literal(self) -> None:
        self.assertEqual(unflatten({"\\a": 1}), {"a": 1})

    def test_empty_segments(self) -> None:
        self.assertEqual(unflatten({"": 1, "a.": 2, "b..": 3}), {"": 1, "a": {"": 2}, "b": {"": {"": 3}}})

    def test_empty_container_values(self) -> None:
        result = unflatten({"a": {}, "b.0": []})
        self.assertEqual(result, {"a": {}, "b": [[]]})

    def test_empty_container_values_are_fresh_copies(self) -> None:
        value: list = []
        self.assertIsNot(unflatten({"a": value})["a"], value)

    def test_rejects_non_mapping_input(self) -> None:
        for flat in ([("a", 1)], "a", None):
            with self.subTest(flat=flat):
                with self.assertRaises(TypeError):
                    unflatten(flat)  # type: ignore[arg-type]

    def test_rejects_non_str_keys(self) -> None:
        with self.assertRaises(TypeError):
            unflatten({1: "x"})  # type: ignore[dict-item]

    def test_rejects_unsupported_values(self) -> None:
        with self.assertRaisesRegex(TypeError, "path 'a'"):
            unflatten({"a": (1,)})

    def test_rejects_non_finite_floats(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-finite"):
            unflatten({"a": math.inf})

    def test_rejects_non_empty_container_values(self) -> None:
        for value in ({"b": 1}, [1]):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "empty object/array"):
                    unflatten({"a": value})

    def test_rejects_dangling_escape(self) -> None:
        with self.assertRaisesRegex(ValueError, "dangling escape"):
            unflatten({"a\\": 1})

    def test_rejects_non_canonical_index(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-canonical"):
            unflatten({"a.01": 1})

    def test_rejects_top_level_index(self) -> None:
        with self.assertRaisesRegex(ValueError, "root is an object"):
            unflatten({"0": 1})

    def test_rejects_missing_array_index(self) -> None:
        with self.assertRaisesRegex(ValueError, r"array at path 'a\.b' is missing index 1"):
            unflatten({"a.b.0": 1, "a.b.2": 3})

    def test_rejects_array_not_starting_at_zero(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing index 0"):
            unflatten({"a.1": 1})


class CollisionTestCase(unittest.TestCase):
    def assert_collision(self, flat: dict) -> None:
        with self.assertRaises(KeyCollisionError):
            unflatten(flat)

    def test_collision_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(KeyCollisionError, ValueError))

    def test_leaf_then_child(self) -> None:
        self.assert_collision({"a": 1, "a.b": 2})

    def test_child_then_leaf(self) -> None:
        self.assert_collision({"a.b": 2, "a": 1})

    def test_empty_container_leaf_then_child(self) -> None:
        self.assert_collision({"a": {}, "a.b": 1})
        self.assert_collision({"a": [], "a.0": 1})

    def test_array_and_object_children(self) -> None:
        self.assert_collision({"a.0": 1, "a.b": 2})
        self.assert_collision({"a.b": 2, "a.0": 1})

    def test_index_and_escaped_digit_key(self) -> None:
        self.assert_collision({"a.0": 1, "a.\\0": 2})

    def test_equivalent_spellings_of_same_path(self) -> None:
        self.assert_collision({"a.b": 1, "a.\\b": 2})

    def test_empty_key_and_nested_empty_key(self) -> None:
        self.assert_collision({"": 1, ".": 2})

    def test_message_names_both_keys(self) -> None:
        with self.assertRaisesRegex(KeyCollisionError, r"'a\.b'.*'a'"):
            unflatten({"a": 1, "a.b": 2})


class RoundTripTestCase(unittest.TestCase):
    CASES = [
        {},
        {"a": 1},
        {"a": {"b": {"c": [1, 2, {"d": [None, True, 1.25]}]}}},
        {"a.b": {"c.d": 1}, "a": {"b": {"c": {"d": 2}}}},
        {"0": [0, {"1": "one"}], "00": {"\\": "\\."}},
        {"": {"": [{"": ""}]}, ".": ".", "..": "\\\\"},
        {"empty": {}, "list": [], "nested": [[], {}, [[{}]]]},
        {"\\0": {"\\.": [{"x\\": 1}]}, "trailing\\": 2},
        {"unicode é": {"١": [-0.0, 10**30, "☃"]}},
    ]

    def test_round_trip(self) -> None:
        for data in self.CASES:
            with self.subTest(data=data):
                flat = flatten(data)
                self.assertEqual(unflatten(flat), data)
                self.assertEqual(flatten(unflatten(flat)), flat)

    def test_flatten_produces_unique_keys(self) -> None:
        data = {"a.b": 1, "a": {"b": 2}, "0": 3, "a\\": {"b": 4}}
        flat = flatten(data)
        self.assertEqual(len(flat), 4)
        self.assertEqual(unflatten(flat), data)

    def test_output_is_deterministic(self) -> None:
        data = {"b": [{"y": 1, "x": 2}], "a": {"q": None}}
        self.assertEqual(list(flatten(data).items()), list(flatten(data).items()))
        self.assertEqual(repr(unflatten(flatten(data))), repr(data))


if __name__ == "__main__":
    unittest.main()
