import json
import unittest
from collections import OrderedDict

from repo_ready.json_flatten_dot_codec_a23p1 import (
    FlattenError,
    escape_key,
    flatten,
    unflatten,
)


class FlattenTestCase(unittest.TestCase):
    def test_nested_objects_and_lists(self) -> None:
        doc = {"a": {"b": 1, "c": [10, {"d": "x"}]}, "e": None}
        self.assertEqual(
            flatten(doc),
            {"a.b": 1, "a.c.0": 10, "a.c.1.d": "x", "e": None},
        )

    def test_output_follows_document_order(self) -> None:
        doc = {"z": 1, "a": {"y": 2, "b": 3}, "m": [4, 5]}
        self.assertEqual(list(flatten(doc)), ["z", "a.y", "a.b", "m.0", "m.1"])

    def test_scalar_leaf_types_are_preserved(self) -> None:
        doc = {"s": "text", "i": -3, "f": 1.5, "t": True, "n": None, "z": 0}
        self.assertEqual(flatten(doc), doc)
        self.assertIs(flatten(doc)["t"], True)

    def test_empty_document(self) -> None:
        self.assertEqual(flatten({}), {})

    def test_empty_containers_are_leaves(self) -> None:
        self.assertEqual(
            flatten({"a": {}, "b": [], "c": [{}, []]}),
            {"a": {}, "b": [], "c.0": {}, "c.1": []},
        )

    def test_empty_container_leaves_are_copies(self) -> None:
        inner: dict = {}
        flat = flatten({"a": inner})
        self.assertIsNot(flat["a"], inner)

    def test_nested_lists(self) -> None:
        self.assertEqual(flatten({"m": [[1, 2], [3]]}), {"m.0.0": 1, "m.0.1": 2, "m.1.0": 3})

    def test_keys_with_separator_and_escape_are_escaped(self) -> None:
        doc = {"a.b": 1, "c\\d": 2, "e": {"f.": 3}}
        self.assertEqual(flatten(doc), {"a\\.b": 1, "c\\\\d": 2, "e.f\\.": 3})

    def test_digit_keys_are_escaped(self) -> None:
        self.assertEqual(
            flatten({"0": "a", "12": {"007": "b"}, "1a": "c"}),
            {"\\0": "a", "\\12.\\007": "b", "1a": "c"},
        )

    def test_empty_keys(self) -> None:
        self.assertEqual(flatten({"": 1}), {"": 1})
        self.assertEqual(flatten({"a": {"": {"": 2}}}), {"a..": 2})

    def test_unicode_keys_and_digits(self) -> None:
        self.assertEqual(flatten({"²": 1, "ключ": {"值": 2}}), {"²": 1, "ключ.值": 2})

    def test_mapping_subclass_is_accepted(self) -> None:
        self.assertEqual(flatten(OrderedDict([("b", 1), ("a", 2)])), {"b": 1, "a": 2})

    def test_input_is_not_mutated(self) -> None:
        doc = {"a": [1, {"b": 2}]}
        snapshot = json.dumps(doc)
        flatten(doc)
        self.assertEqual(json.dumps(doc), snapshot)

    def test_shared_non_cyclic_subtree_is_allowed(self) -> None:
        shared = {"x": 1}
        self.assertEqual(flatten({"a": shared, "b": shared}), {"a.x": 1, "b.x": 1})


class FlattenErrorTestCase(unittest.TestCase):
    def test_top_level_must_be_object(self) -> None:
        for value in ([1, 2], "x", 3, None, (1,)):
            with self.subTest(value=value):
                with self.assertRaisesRegex(FlattenError, "top-level value must be a JSON object"):
                    flatten(value)  # type: ignore[arg-type]

    def test_non_string_keys_are_rejected(self) -> None:
        with self.assertRaisesRegex(FlattenError, "object keys must be str.*top level"):
            flatten({1: "a"})  # type: ignore[dict-item]
        with self.assertRaisesRegex(FlattenError, "object keys must be str.*path 'a.0'"):
            flatten({"a": [{None: 1}]})  # type: ignore[dict-item]

    def test_unsupported_leaf_types_are_rejected(self) -> None:
        for value in ((1, 2), {1, 2}, b"x", object()):
            with self.subTest(value=value):
                with self.assertRaisesRegex(FlattenError, "unsupported value type .* at 'a.b'"):
                    flatten({"a": {"b": value}})

    def test_non_finite_floats_are_rejected(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaisesRegex(FlattenError, "non-finite float"):
                    flatten({"a": value})

    def test_cycles_are_rejected(self) -> None:
        doc: dict = {"a": {}}
        doc["a"]["self"] = doc
        with self.assertRaisesRegex(FlattenError, "cyclic container at path 'a.self'"):
            flatten(doc)
        items: list = [1]
        items.append(items)
        with self.assertRaisesRegex(FlattenError, "cyclic container at path 'l.1'"):
            flatten({"l": items})

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(FlattenError, ValueError))


class UnflattenTestCase(unittest.TestCase):
    def test_rebuilds_nested_structure(self) -> None:
        flat = {"a.b": 1, "a.c.0": 10, "a.c.1.d": "x", "e": None}
        self.assertEqual(unflatten(flat), {"a": {"b": 1, "c": [10, {"d": "x"}]}, "e": None})

    def test_list_indices_may_arrive_out_of_order(self) -> None:
        self.assertEqual(unflatten({"l.2": "c", "l.0": "a", "l.1": "b"}), {"l": ["a", "b", "c"]})

    def test_multi_digit_indices_sort_numerically(self) -> None:
        flat = {f"l.{i}": i for i in reversed(range(12))}
        self.assertEqual(unflatten(flat), {"l": list(range(12))})

    def test_object_order_follows_first_appearance(self) -> None:
        result = unflatten({"z": 1, "a.y": 2, "m": 3, "a.b": 4})
        self.assertEqual(list(result), ["z", "a", "m"])
        self.assertEqual(list(result["a"]), ["y", "b"])

    def test_empty_mapping(self) -> None:
        self.assertEqual(unflatten({}), {})

    def test_empty_container_leaves(self) -> None:
        self.assertEqual(unflatten({"a": {}, "b.0": []}), {"a": {}, "b": [[]]})

    def test_escaped_keys(self) -> None:
        flat = {"a\\.b": 1, "c\\\\d": 2, "\\0": 3, "\\12.\\007": 4, "a..": 5, "": 6}
        self.assertEqual(
            unflatten(flat),
            {"a.b": 1, "c\\d": 2, "0": 3, "12": {"007": 4}, "a": {"": {"": 5}}, "": 6},
        )

    def test_trailing_separator_is_empty_key(self) -> None:
        self.assertEqual(unflatten({"a.": 1}), {"a": {"": 1}})

    def test_result_does_not_share_empty_containers(self) -> None:
        inner: list = []
        self.assertIsNot(unflatten({"a": inner})["a"], inner)


class UnflattenErrorTestCase(unittest.TestCase):
    def assert_rejected(self, flat: dict, pattern: str) -> None:
        with self.assertRaisesRegex(FlattenError, pattern):
            unflatten(flat)

    def test_input_must_be_mapping(self) -> None:
        with self.assertRaisesRegex(FlattenError, "flat mapping must be a dict"):
            unflatten([("a", 1)])  # type: ignore[arg-type]

    def test_non_string_flat_keys(self) -> None:
        self.assert_rejected({1: "a"}, "flat keys must be str")

    def test_leaf_then_child_collision(self) -> None:
        self.assert_rejected({"a": 1, "a.b": 2}, "'a.b' nests below the leaf 'a'")

    def test_child_then_leaf_collision(self) -> None:
        self.assert_rejected({"a.b": 2, "a": 1}, "'a' is already defined")

    def test_empty_container_leaf_collision(self) -> None:
        self.assert_rejected({"a": {}, "a.b": 1}, "nests below the leaf 'a'")
        self.assert_rejected({"a.0": 1, "a": []}, "'a' is already defined")

    def test_object_and_list_segments_collide(self) -> None:
        self.assert_rejected({"a.0": 1, "a.b": 2}, "collision at 'a'.*dict segment where a list")
        self.assert_rejected({"a.b": 1, "a.0": 2}, "collision at 'a'.*list segment where a dict")

    def test_top_level_index_is_rejected(self) -> None:
        self.assert_rejected({"0": 1}, "collision at top level.*list segment")

    def test_non_canonical_digit_escape_is_rejected(self) -> None:
        self.assert_rejected({"\\12": 1, "\\1\\2": 2}, "invalid escape")

    def test_list_index_gaps(self) -> None:
        self.assert_rejected({"l.0": 1, "l.2": 3}, "list at 'l' is missing index 1")
        self.assert_rejected({"l.1": 1}, "missing index 0")

    def test_leading_zero_index(self) -> None:
        self.assert_rejected({"l.01": 1}, "leading zeros")

    def test_malformed_escapes(self) -> None:
        self.assert_rejected({"a\\": 1}, "trailing escape")
        self.assert_rejected({"a\\x": 1}, "invalid escape sequence")
        self.assert_rejected({"a\\0": 1}, "invalid escape sequence")
        self.assert_rejected({"\\0a": 1}, "digit escape is only valid for all-digit keys")

    def test_invalid_leaf_values(self) -> None:
        self.assert_rejected({"a": {"b": 1}}, "must be a leaf, got a non-empty dict")
        self.assert_rejected({"a": [1]}, "must be a leaf, got a non-empty list")
        self.assert_rejected({"a": float("nan")}, "non-finite float")
        self.assert_rejected({"a": (1,)}, "unsupported value type tuple")


class EscapeKeyTestCase(unittest.TestCase):
    def test_escape_key(self) -> None:
        cases = {
            "plain": "plain",
            "": "",
            "a.b": "a\\.b",
            "a\\b": "a\\\\b",
            "0": "\\0",
            "0.5": "0\\.5",
            "-1": "-1",
        }
        for key, expected in cases.items():
            with self.subTest(key=key):
                self.assertEqual(escape_key(key), expected)


class RoundTripTestCase(unittest.TestCase):
    DOCUMENTS = [
        {},
        {"a": 1},
        {"a": {"b": {"c": [1, 2, {"d": [[], {}]}]}}},
        {"": {"": [""]}, ".": {"..": "\\"}, "\\.": {"\\\\": 0}},
        {"0": {"1": [{"2": "x"}]}, "00": 1, "01": [True, False, None]},
        {"list": [[[[1]]], [2.5, -0.0]], "uni": {"ключ.值": "v"}},
        {"x": list(range(15))},
    ]

    def test_document_round_trip(self) -> None:
        for doc in self.DOCUMENTS:
            with self.subTest(doc=doc):
                restored = unflatten(flatten(doc))
                self.assertEqual(restored, doc)
                self.assertEqual(json.dumps(restored), json.dumps(doc))

    def test_flat_round_trip(self) -> None:
        for doc in self.DOCUMENTS:
            with self.subTest(doc=doc):
                flat = flatten(doc)
                self.assertEqual(flatten(unflatten(flat)), flat)

    def test_flatten_is_deterministic(self) -> None:
        for doc in self.DOCUMENTS:
            with self.subTest(doc=doc):
                self.assertEqual(list(flatten(doc).items()), list(flatten(doc).items()))


if __name__ == "__main__":
    unittest.main()
