import json
import unittest
from collections import OrderedDict

from repo_ready.json_flatten_dot_codec_c23p1 import FlattenError, flatten, unflatten

NESTED = {
    "name": "repo",
    "meta": {"stars": 3, "ratio": 0.5, "active": True, "owner": None},
    "tags": ["ci", "lint"],
    "jobs": [{"id": 1, "steps": [{"run": "make"}]}, {"id": 2, "steps": []}],
    "extra": {},
}

NESTED_FLAT = {
    "extra": {},
    "jobs.0.id": 1,
    "jobs.0.steps.0.run": "make",
    "jobs.1.id": 2,
    "jobs.1.steps": [],
    "meta.active": True,
    "meta.owner": None,
    "meta.ratio": 0.5,
    "meta.stars": 3,
    "name": "repo",
    "tags.0": "ci",
    "tags.1": "lint",
}


class FlattenTestCase(unittest.TestCase):
    def test_flattens_nested_objects_and_lists(self) -> None:
        self.assertEqual(flatten(NESTED), NESTED_FLAT)

    def test_output_order_is_sorted_and_independent_of_input_order(self) -> None:
        reordered = OrderedDict(reversed(list(NESTED.items())))
        self.assertEqual(list(flatten(reordered)), list(NESTED_FLAT))
        self.assertEqual(list(flatten(NESTED)), list(NESTED_FLAT))

    def test_list_items_keep_index_order(self) -> None:
        flat = flatten({"a": [3, 2, 1, 0, 9, 8, 7, 6, 5, 4, 10]})
        self.assertEqual(list(flat), [f"a.{index}" for index in range(11)])
        self.assertEqual(flat["a.10"], 10)

    def test_empty_root_flattens_to_empty_dict(self) -> None:
        self.assertEqual(flatten({}), {})

    def test_empty_containers_are_kept_as_leaves(self) -> None:
        self.assertEqual(flatten({"a": {}, "b": [], "c": [[], {}]}), {"a": {}, "b": [], "c.0": [], "c.1": {}})

    def test_custom_separator(self) -> None:
        self.assertEqual(flatten({"a.b": {"c": [1]}}, sep="/"), {"a.b/c/0": 1})
        self.assertEqual(flatten({"a": {"b": 1}}, sep="::"), {"a::b": 1})

    def test_does_not_mutate_input(self) -> None:
        data = json.loads(json.dumps(NESTED))
        flatten(data)
        self.assertEqual(data, NESTED)

    def test_rejects_non_object_root(self) -> None:
        for root in ([1, 2], "text", 1, None):
            with self.subTest(root=root), self.assertRaisesRegex(FlattenError, "root must be a JSON object"):
                flatten(root)  # type: ignore[arg-type]

    def test_rejects_invalid_keys(self) -> None:
        cases = {
            "empty object key": {"a": {"": 1}},
            "contains separator": {"a.b": 1},
            "ambiguous with a list index": {"a": {"0": 1}},
            "keys must be strings": {"a": {1: "x"}},
        }
        for message, data in cases.items():
            with self.subTest(message=message), self.assertRaisesRegex(FlattenError, message):
                flatten(data)

    def test_rejects_unsupported_values(self) -> None:
        for value in ((1, 2), {1, 2}, b"raw", object()):
            with self.subTest(value=value), self.assertRaisesRegex(FlattenError, "unsupported value type"):
                flatten({"a": [value]})

    def test_rejects_non_finite_floats(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value), self.assertRaisesRegex(FlattenError, "non-finite float at 'a.b'"):
                flatten({"a": {"b": value}})

    def test_rejects_invalid_separator(self) -> None:
        for sep in ("", "1", "a0", None):
            with self.subTest(sep=sep), self.assertRaisesRegex(FlattenError, "separator"):
                flatten({"a": 1}, sep=sep)  # type: ignore[arg-type]


class UnflattenTestCase(unittest.TestCase):
    def test_unflattens_to_nested_structure(self) -> None:
        self.assertEqual(unflatten(NESTED_FLAT), NESTED)

    def test_input_order_does_not_matter(self) -> None:
        shuffled = dict(reversed(list(NESTED_FLAT.items())))
        result = unflatten(shuffled)
        self.assertEqual(result, NESTED)
        self.assertEqual(json.dumps(result), json.dumps(unflatten(NESTED_FLAT)))
        self.assertEqual(list(result), sorted(NESTED))

    def test_list_indices_given_out_of_order(self) -> None:
        self.assertEqual(unflatten({"a.2": "c", "a.10": "k", **{f"a.{i}": i for i in range(10) if i != 2}})["a"][2], "c")
        self.assertEqual(unflatten({"a.1": "y", "a.0": "x"}), {"a": ["x", "y"]})

    def test_empty_input_and_empty_containers(self) -> None:
        self.assertEqual(unflatten({}), {})
        self.assertEqual(unflatten({"a": {}, "b": [], "c.0": []}), {"a": {}, "b": [], "c": [[]]})

    def test_round_trip_is_lossless(self) -> None:
        samples = [
            NESTED,
            {},
            {"a": [[1, [2, [3]]], {"b": [{}]}]},
            {"x": "", "y": False, "z": 0, "w": -1.25, "v": None},
            {"unicode": {"ключ": "значение", "emoji": "☃"}},
            {"deep": {"a": {"b": {"c": {"d": {"e": [0]}}}}}},
        ]
        for data in samples:
            with self.subTest(data=data):
                self.assertEqual(unflatten(flatten(data)), data)
                self.assertEqual(unflatten(flatten(data, sep="/"), sep="/"), data)

    def test_flatten_of_unflatten_is_identity(self) -> None:
        self.assertEqual(flatten(unflatten(NESTED_FLAT)), NESTED_FLAT)

    def test_custom_separator(self) -> None:
        self.assertEqual(unflatten({"a.b/c/0": 1}, sep="/"), {"a.b": {"c": [1]}})

    def test_does_not_mutate_input(self) -> None:
        flat = dict(NESTED_FLAT)
        result = unflatten(flat)
        result["extra"]["added"] = 1
        self.assertEqual(flat, NESTED_FLAT)

    def test_rejects_leaf_and_prefix_collision(self) -> None:
        for flat in ({"a": 1, "a.b": 2}, {"a.b": 2, "a": 1}, {"a": {}, "a.b": 1}, {"a.0": 1, "a.0.b": 2}):
            with self.subTest(flat=flat), self.assertRaisesRegex(FlattenError, "key collision"):
                unflatten(flat)

    def test_rejects_mixed_index_and_key_segments(self) -> None:
        with self.assertRaisesRegex(FlattenError, "mixed list indices and object keys under 'a'"):
            unflatten({"a.0": 1, "a.b": 2})

    def test_rejects_index_segments_at_root(self) -> None:
        with self.assertRaisesRegex(FlattenError, "top-level segments are list indices"):
            unflatten({"0": 1})

    def test_rejects_non_contiguous_indices(self) -> None:
        for flat in ({"a.1": 1}, {"a.0": 1, "a.2": 2}):
            with self.subTest(flat=flat), self.assertRaisesRegex(FlattenError, "not contiguous"):
                unflatten(flat)

    def test_rejects_non_canonical_indices(self) -> None:
        with self.assertRaisesRegex(FlattenError, "non-canonical list index '01'"):
            unflatten({"a.01": 1})

    def test_rejects_empty_segments(self) -> None:
        for key in ("", "a.", ".a", "a..b"):
            with self.subTest(key=key), self.assertRaisesRegex(FlattenError, "empty path segment"):
                unflatten({key: 1})

    def test_rejects_invalid_values(self) -> None:
        cases = {
            "non-empty container": {"a": {"b": 1}},
            "non-empty container at 'b'": {"b": [1]},
            "non-finite float": {"a": float("nan")},
            "unsupported value type tuple": {"a": (1,)},
        }
        for message, flat in cases.items():
            with self.subTest(message=message), self.assertRaisesRegex(FlattenError, message):
                unflatten(flat)

    def test_rejects_invalid_input_types(self) -> None:
        with self.assertRaisesRegex(FlattenError, "flat input must be a mapping"):
            unflatten([("a", 1)])  # type: ignore[arg-type]
        with self.assertRaisesRegex(FlattenError, "flat keys must be strings"):
            unflatten({1: "a"})  # type: ignore[dict-item]
        with self.assertRaisesRegex(FlattenError, "separator"):
            unflatten({"a": 1}, sep="")

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(FlattenError, ValueError))


if __name__ == "__main__":
    unittest.main()
