import copy
import unittest

from repo_ready.dict_deep_merge_policy_m23p1 import MergePolicyError, deep_merge


class TestDeepMerge(unittest.TestCase):
    def test_nested_merge(self) -> None:
        r = deep_merge({"a": {"x": 1, "y": 2}, "b": 1}, {"a": {"y": 3, "z": 4}, "c": 5})
        self.assertEqual(r, {"a": {"x": 1, "y": 3, "z": 4}, "b": 1, "c": 5})
        self.assertEqual(list(r), ["a", "b", "c"])

    def test_replace_default(self) -> None:
        self.assertEqual(deep_merge({"l": [1, 2]}, {"l": [3]}), {"l": [3]})

    def test_concat(self) -> None:
        r = deep_merge({"l": [1, 2]}, {"l": [2, 3]}, list_policy="concat")
        self.assertEqual(r, {"l": [1, 2, 2, 3]})

    def test_unique(self) -> None:
        r = deep_merge({"l": [1, {"a": 1}, 1]}, {"l": [{"a": 1}, 2]}, list_policy="unique")
        self.assertEqual(r, {"l": [1, {"a": 1}, 2]})

    def test_unique_distinguishes_bool_and_int(self) -> None:
        r = deep_merge({"l": [1]}, {"l": [True]}, list_policy="unique")
        self.assertEqual(r["l"], [1, True])

    def test_path_policy(self) -> None:
        base = {"a": {"l": [1]}, "l": [1]}
        over = {"a": {"l": [2]}, "l": [2]}
        r = deep_merge(base, over, path_policies={"a.l": "concat"})
        self.assertEqual(r, {"a": {"l": [1, 2]}, "l": [2]})

    def test_type_conflicts_override_wins(self) -> None:
        self.assertEqual(deep_merge({"a": {"x": 1}}, {"a": 5}), {"a": 5})
        self.assertEqual(deep_merge({"a": 5}, {"a": {"x": 1}}), {"a": {"x": 1}})
        self.assertEqual(deep_merge({"a": [1]}, {"a": None}, list_policy="concat"), {"a": None})

    def test_no_mutation_or_aliasing(self) -> None:
        base = {"a": {"l": [1]}, "k": [[1]]}
        over = {"a": {"l": [2]}, "n": {"m": [3]}}
        b0, o0 = copy.deepcopy(base), copy.deepcopy(over)
        r = deep_merge(base, over, list_policy="concat")
        self.assertEqual(base, b0)
        self.assertEqual(over, o0)
        r["k"][0].append(9)
        r["n"]["m"].append(9)
        r["a"]["l"].append(9)
        self.assertEqual(base, b0)
        self.assertEqual(over, o0)

    def test_empty(self) -> None:
        self.assertEqual(deep_merge({}, {}), {})
        self.assertEqual(deep_merge({"a": 1}, {}), {"a": 1})

    def test_deterministic(self) -> None:
        a = deep_merge({"l": [1]}, {"l": [1, 2]}, list_policy="unique")
        b = deep_merge({"l": [1]}, {"l": [1, 2]}, list_policy="unique")
        self.assertEqual(a, b)

    def test_errors(self) -> None:
        with self.assertRaises(MergePolicyError):
            deep_merge({}, {}, list_policy="bogus")
        with self.assertRaises(MergePolicyError):
            deep_merge({}, {}, list_policy=None)  # type: ignore[arg-type]
        with self.assertRaises(MergePolicyError):
            deep_merge([], {})  # type: ignore[arg-type]
        with self.assertRaises(MergePolicyError):
            deep_merge({}, None)  # type: ignore[arg-type]
        with self.assertRaises(MergePolicyError):
            deep_merge({}, {}, path_policies={"a": "nope"})
        with self.assertRaises(MergePolicyError):
            deep_merge({}, {}, path_policies={"": "concat"})
        with self.assertRaises(MergePolicyError):
            deep_merge({}, {}, path_policies=[])  # type: ignore[arg-type]
        with self.assertRaises(MergePolicyError):
            deep_merge({1: 1}, {})  # type: ignore[dict-item]
        with self.assertRaises(MergePolicyError):
            deep_merge({}, {"a": {1: 2}})  # type: ignore[dict-item]


if __name__ == "__main__":
    unittest.main()
