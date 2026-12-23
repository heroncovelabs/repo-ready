import copy
import unittest

from repo_ready.dict_deep_merge_policy_s23p1 import MergePolicyError, deep_merge


class TestDeepMerge(unittest.TestCase):
    def test_nested_merge(self) -> None:
        r = deep_merge({"a": {"x": 1, "y": 2}, "b": 1}, {"a": {"y": 3, "z": 4}})
        self.assertEqual(r, {"a": {"x": 1, "y": 3, "z": 4}, "b": 1})

    def test_default_replace(self) -> None:
        self.assertEqual(deep_merge({"l": [1, 2]}, {"l": [3]}), {"l": [3]})

    def test_concat(self) -> None:
        r = deep_merge({"l": [1, 2]}, {"l": [2, 3]}, "concat")
        self.assertEqual(r, {"l": [1, 2, 2, 3]})

    def test_unique(self) -> None:
        r = deep_merge({"l": [1, 2, 2]}, {"l": [2, 3, {"a": 1}, {"a": 1}]}, "unique")
        self.assertEqual(r, {"l": [1, 2, 3, {"a": 1}]})

    def test_unique_distinguishes_bool_and_int(self) -> None:
        r = deep_merge({"l": [1]}, {"l": [True]}, "unique")
        self.assertEqual(r["l"], [1, True])

    def test_type_mismatch_overrides(self) -> None:
        self.assertEqual(deep_merge({"a": {"x": 1}}, {"a": [1]}), {"a": [1]})
        self.assertEqual(deep_merge({"a": [1]}, {"a": 5}, "concat"), {"a": 5})
        self.assertEqual(deep_merge({"a": 1}, {"a": None}), {"a": None})

    def test_no_mutation_or_aliasing(self) -> None:
        base = {"a": {"l": [1]}, "k": [[1]]}
        over = {"a": {"l": [2]}, "n": {"m": [3]}}
        b0, o0 = copy.deepcopy(base), copy.deepcopy(over)
        r = deep_merge(base, over, "concat")
        self.assertEqual(base, b0)
        self.assertEqual(over, o0)
        r["a"]["l"].append(9)
        r["k"][0].append(9)
        r["n"]["m"].append(9)
        self.assertEqual(base, b0)
        self.assertEqual(over, o0)

    def test_empty_inputs(self) -> None:
        self.assertEqual(deep_merge({}, {}), {})
        self.assertEqual(deep_merge({"a": 1}, {}), {"a": 1})
        self.assertEqual(deep_merge({}, {"a": 1}), {"a": 1})

    def test_deterministic_key_order(self) -> None:
        r = deep_merge({"b": 1, "a": 2}, {"c": 3, "a": 4})
        self.assertEqual(list(r), ["b", "a", "c"])

    def test_invalid_policy(self) -> None:
        for bad in ("merge", "", None, 1):
            with self.assertRaises(MergePolicyError):
                deep_merge({}, {}, bad)  # type: ignore[arg-type]

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(MergePolicyError):
            deep_merge([], {})  # type: ignore[arg-type]
        with self.assertRaises(MergePolicyError):
            deep_merge({}, None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
