import copy
import unittest

from repo_ready.dict_deep_merge_policy_a23p2_d23m2_082 import (
    MergeError,
    deep_merge,
    merge_all,
)


class TestDeepMerge(unittest.TestCase):
    def test_nested_merge(self) -> None:
        r = deep_merge({"a": {"x": 1, "y": 2}, "b": 1}, {"a": {"y": 3, "z": 4}, "c": 5})
        self.assertEqual(r, {"a": {"x": 1, "y": 3, "z": 4}, "b": 1, "c": 5})
        self.assertEqual(list(r), ["a", "b", "c"])

    def test_list_policies(self) -> None:
        b = {"l": [1, 2, 2]}
        o = {"l": [2, 3, 3]}
        self.assertEqual(deep_merge(b, o)["l"], [2, 3, 3])
        self.assertEqual(deep_merge(b, o, "replace")["l"], [2, 3, 3])
        self.assertEqual(deep_merge(b, o, "concat")["l"], [1, 2, 2, 2, 3, 3])
        self.assertEqual(deep_merge(b, o, "unique")["l"], [1, 2, 3])

    def test_unique_unhashable_and_types(self) -> None:
        r = deep_merge({"l": [{"a": 1}, 1]}, {"l": [{"a": 1}, True, [1]]}, "unique")
        self.assertEqual(r["l"], [{"a": 1}, 1, True, [1]])

    def test_type_mismatch_overrides(self) -> None:
        self.assertEqual(deep_merge({"a": {"x": 1}}, {"a": [1]}), {"a": [1]})
        self.assertEqual(deep_merge({"a": [1]}, {"a": 2}), {"a": 2})
        self.assertEqual(deep_merge({"a": 1}, {"a": None}), {"a": None})

    def test_no_mutation_or_aliasing(self) -> None:
        b = {"a": {"l": [1]}, "k": [[1]]}
        o = {"a": {"l": [2]}, "n": {"m": [3]}}
        b0, o0 = copy.deepcopy(b), copy.deepcopy(o)
        for p in ("replace", "concat", "unique"):
            r = deep_merge(b, o, p)
            r["a"]["l"].append(9)
            r["k"][0].append(9)
            r["n"]["m"].append(9)
        self.assertEqual(b, b0)
        self.assertEqual(o, o0)

    def test_empty(self) -> None:
        self.assertEqual(deep_merge({}, {}), {})
        self.assertEqual(deep_merge({"a": 1}, {}), {"a": 1})

    def test_deterministic(self) -> None:
        a = deep_merge({"a": [1]}, {"a": [1, 2]}, "unique")
        self.assertEqual(a, deep_merge({"a": [1]}, {"a": [1, 2]}, "unique"))

    def test_errors(self) -> None:
        with self.assertRaises(MergeError):
            deep_merge([], {})  # type: ignore[arg-type]
        with self.assertRaises(MergeError):
            deep_merge({}, None)  # type: ignore[arg-type]
        with self.assertRaises(MergeError):
            deep_merge({}, {}, "bogus")
        with self.assertRaises(MergeError):
            deep_merge({}, {}, None)  # type: ignore[arg-type]

    def test_merge_all(self) -> None:
        self.assertEqual(merge_all([]), {})
        r = merge_all([{"l": [1]}, {"l": [2]}, {"l": [1, 3]}], "unique")
        self.assertEqual(r, {"l": [1, 2, 3]})
        with self.assertRaises(MergeError):
            merge_all("abc")  # type: ignore[arg-type]
        with self.assertRaises(MergeError):
            merge_all([{}, 3])  # type: ignore[list-item]
        with self.assertRaises(MergeError):
            merge_all([{}], "nope")


if __name__ == "__main__":
    unittest.main()
