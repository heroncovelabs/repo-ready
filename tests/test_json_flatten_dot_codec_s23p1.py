import json
import unittest
from collections import OrderedDict

from repo_ready.json_flatten_dot_codec_s23p1 import flatten_json, unflatten_json


class FlattenTests(unittest.TestCase):
    def test_nested_dicts_and_lists(self) -> None:
        doc = {"a": {"b": 1, "c": [True, None, {"d": "x"}]}, "e": 2.5}
        self.assertEqual(
            flatten_json(doc),
            {"a.b": 1, "a.c.0": True, "a.c.1": None, "a.c.2.d": "x", "e": 2.5},
        )

    def test_root_list(self) -> None:
        self.assertEqual(flatten_json([1, [2, 3], {"k": "v"}]), {"0": 1, "1.0": 2, "1.1": 3, "2.k": "v"})

    def test_output_follows_document_order(self) -> None:
        self.assertEqual(list(flatten_json({"z": 1, "a": {"y": 2, "b": 3}})), ["z", "a.y", "a.b"])

    def test_empty_root_dict(self) -> None:
        self.assertEqual(flatten_json({}), {})

    def test_empty_containers_are_leaves(self) -> None:
        flat = flatten_json({"a": {}, "b": [], "c": [{}, []]})
        self.assertEqual(flat, {"a": {}, "b": [], "c.0": {}, "c.1": []})

    def test_empty_container_leaves_are_fresh_objects(self) -> None:
        inner: dict = {}
        flat = flatten_json({"a": inner})
        self.assertIsNot(flat["a"], inner)

    def test_keys_with_dots_and_backslashes_are_escaped(self) -> None:
        flat = flatten_json({"a.b": 1, "c\\d": 2, "e\\.": 3})
        self.assertEqual(flat, {"a\\.b": 1, "c\\\\d": 2, "e\\\\\\.": 3})

    def test_digit_keys_are_escaped(self) -> None:
        self.assertEqual(flatten_json({"0": 1, "12": {"007": 2}}), {"\\0": 1, "\\12.\\007": 2})

    def test_mixed_digit_keys_are_not_escaped(self) -> None:
        self.assertEqual(flatten_json({"1a": 1, "-1": 2, "1.5": 3}), {"1a": 1, "-1": 2, "1\\.5": 3})

    def test_empty_keys(self) -> None:
        self.assertEqual(flatten_json({"": {"": 1, "a": 2}}), {".": 1, ".a": 2})
        self.assertEqual(flatten_json({"": 1}), {"": 1})

    def test_unicode_keys_and_values(self) -> None:
        self.assertEqual(flatten_json({"naïve": {"ключ": "値"}}), {"naïve.ключ": "値"})

    def test_bool_and_numeric_leaves_keep_types(self) -> None:
        flat = flatten_json({"t": True, "i": 1, "f": 1.0, "s": "1"})
        self.assertIs(flat["t"], True)
        self.assertIs(type(flat["i"]), int)
        self.assertIs(type(flat["f"]), float)

    def test_does_not_mutate_input(self) -> None:
        doc = {"a": [{"b": 1}]}
        snapshot = json.dumps(doc)
        flatten_json(doc)
        self.assertEqual(json.dumps(doc), snapshot)

    def test_shared_subtrees_are_allowed(self) -> None:
        shared = {"x": 1}
        self.assertEqual(flatten_json({"a": shared, "b": shared}), {"a.x": 1, "b.x": 1})

    def test_rejects_non_container_root(self) -> None:
        for root in (1, "s", None, 1.5, True, (1, 2)):
            with self.subTest(root=root), self.assertRaises(TypeError):
                flatten_json(root)  # type: ignore[arg-type]

    def test_rejects_empty_root_list(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty root list"):
            flatten_json([])

    def test_rejects_non_string_keys(self) -> None:
        with self.assertRaisesRegex(TypeError, "must be str"):
            flatten_json({"a": {1: "x"}})

    def test_rejects_unsupported_values(self) -> None:
        for value in ((1,), {1}, object(), b"x"):
            with self.subTest(value=value), self.assertRaisesRegex(TypeError, "unsupported JSON value at 'a.0'"):
                flatten_json({"a": [value]})

    def test_rejects_non_finite_floats(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "non-finite"):
                flatten_json({"a": value})

    def test_rejects_cycles(self) -> None:
        doc: dict = {"a": {}}
        doc["a"]["self"] = doc
        with self.assertRaisesRegex(ValueError, "cycle"):
            flatten_json(doc)
        loop: list = [1]
        loop.append(loop)
        with self.assertRaisesRegex(ValueError, "cycle"):
            flatten_json(loop)


class UnflattenTests(unittest.TestCase):
    def test_rebuilds_nested_structure(self) -> None:
        flat = {"a.b": 1, "a.c.0": True, "a.c.1": None, "a.c.2.d": "x", "e": 2.5}
        self.assertEqual(unflatten_json(flat), {"a": {"b": 1, "c": [True, None, {"d": "x"}]}, "e": 2.5})

    def test_root_list(self) -> None:
        self.assertEqual(unflatten_json({"1": "b", "0": "a"}), ["a", "b"])

    def test_list_order_follows_indices(self) -> None:
        flat = {"a.10": 10, **{f"a.{i}": i for i in range(10)}}
        self.assertEqual(unflatten_json(flat), {"a": list(range(11))})

    def test_dict_order_follows_first_appearance(self) -> None:
        self.assertEqual(list(unflatten_json({"z.x": 1, "a": 2, "z.y": 3})), ["z", "a"])

    def test_empty_mapping(self) -> None:
        self.assertEqual(unflatten_json({}), {})

    def test_accepts_any_mapping(self) -> None:
        self.assertEqual(unflatten_json(OrderedDict([("a.0", 1)])), {"a": [1]})

    def test_escaped_segments(self) -> None:
        flat = {"a\\.b": 1, "c\\\\d": 2, "\\0": 3, ".": 4}
        self.assertEqual(unflatten_json(flat), {"a.b": 1, "c\\d": 2, "0": 3, "": {"": 4}})

    def test_empty_container_leaves(self) -> None:
        self.assertEqual(unflatten_json({"a": {}, "b.0": []}), {"a": {}, "b": [[]]})

    def test_rejects_non_mapping(self) -> None:
        for flat in ([("a", 1)], "a", None):
            with self.subTest(flat=flat), self.assertRaises(TypeError):
                unflatten_json(flat)  # type: ignore[arg-type]

    def test_rejects_non_string_keys(self) -> None:
        with self.assertRaisesRegex(TypeError, "flat keys must be str"):
            unflatten_json({1: "x"})  # type: ignore[dict-item]

    def test_rejects_non_leaf_values(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be a leaf"):
            unflatten_json({"a": {"b": 1}})
        with self.assertRaisesRegex(ValueError, "must be a leaf"):
            unflatten_json({"a": [1]})

    def test_rejects_invalid_leaf_values(self) -> None:
        with self.assertRaises(TypeError):
            unflatten_json({"a": object()})
        with self.assertRaises(ValueError):
            unflatten_json({"a": float("nan")})

    def test_leaf_then_child_collision(self) -> None:
        with self.assertRaisesRegex(ValueError, r"key collision: 'a\.b' conflicts with 'a'"):
            unflatten_json({"a": 1, "a.b": 2})

    def test_child_then_leaf_collision(self) -> None:
        with self.assertRaisesRegex(ValueError, r"key collision: 'a' conflicts with 'a\.b'"):
            unflatten_json({"a.b": 2, "a": 1})

    def test_empty_container_leaf_collision(self) -> None:
        with self.assertRaisesRegex(ValueError, "key collision"):
            unflatten_json({"a": {}, "a.b": 1})
        with self.assertRaisesRegex(ValueError, "key collision"):
            unflatten_json({"a.0": 1, "a": []})

    def test_list_versus_dict_collision(self) -> None:
        with self.assertRaisesRegex(ValueError, r"'a\.x' conflicts with 'a\.0'"):
            unflatten_json({"a.0": 1, "a.x": 2})
        with self.assertRaisesRegex(ValueError, "key collision"):
            unflatten_json({"a.x.y": 1, "a.0": 2})

    def test_root_kind_collision(self) -> None:
        with self.assertRaisesRegex(ValueError, r"'b' conflicts with '0'"):
            unflatten_json({"0": 1, "b": 2})

    def test_rejects_gaps_in_list_indices(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing index 1"):
            unflatten_json({"a.0": 1, "a.2": 2})
        with self.assertRaisesRegex(ValueError, "missing index 0"):
            unflatten_json({"1": 1})

    def test_rejects_leading_zero_index(self) -> None:
        with self.assertRaisesRegex(ValueError, "leading zeros"):
            unflatten_json({"a.01": 1})

    def test_rejects_dangling_escape(self) -> None:
        with self.assertRaisesRegex(ValueError, "dangling escape"):
            unflatten_json({"a\\": 1})

    def test_rejects_non_canonical_segments(self) -> None:
        for path in ("\\a", "a\\b", "1\\2", "\\0\\0", "\\-1"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "non-canonical"):
                unflatten_json({path: 1})


class RoundTripTests(unittest.TestCase):
    DOCUMENTS = [
        {},
        {"a": 1},
        [0],
        {"a": {"b": {"c": [1, 2, {"d": None}]}}},
        [[[]], [{}], {"": [{"": ""}]}],
        {"0": [1], "01": {"1": [{"2": 3}]}, "1.5": True},
        {"a.b": {"c\\": {"\\.": {".": "dots"}}}},
        {"": {}, ".": [], "\\": "", "x": [False, 0, 0.0, -1.25e-7, "s"]},
        {"emoji 🎉": {"ключ": ["値", None]}},
        {"list": [{"a": [1, {"b": []}]}, [[[2]]]]},
    ]

    def test_round_trip_is_lossless(self) -> None:
        for doc in self.DOCUMENTS:
            with self.subTest(doc=doc):
                flat = flatten_json(doc)
                self.assertEqual(json.dumps(unflatten_json(flat)), json.dumps(doc))
                self.assertEqual(flatten_json(unflatten_json(flat)), flat)

    def test_flatten_is_deterministic(self) -> None:
        doc = {"b": [1, {"c": 2}], "a": {"0": None}}
        self.assertEqual(list(flatten_json(doc).items()), list(flatten_json(doc).items()))

    def test_distinct_keys_never_collide(self) -> None:
        doc = {"a.b": 1, "a": {"b": 2}, "0": 3, "x": ["y"], "x.0": 4, "c\\": {"d": 5}, "c\\.d": 6}
        flat = flatten_json(doc)
        self.assertEqual(len(flat), 7)
        self.assertEqual(unflatten_json(flat), doc)


if __name__ == "__main__":
    unittest.main()
