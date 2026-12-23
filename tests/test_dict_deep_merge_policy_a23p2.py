import copy
import unittest
from types import MappingProxyType

from repo_ready.dict_deep_merge_policy_a23p2 import LIST_POLICIES, deep_merge


class TestMappingMerge(unittest.TestCase):
    def test_nested_mappings_merge_recursively(self) -> None:
        base = {"a": {"b": {"c": 1, "d": 2}}, "keep": 3}
        override = {"a": {"b": {"d": 4, "e": 5}}, "new": 6}
        self.assertEqual(
            deep_merge(base, override),
            {"a": {"b": {"c": 1, "d": 4, "e": 5}}, "keep": 3, "new": 6},
        )

    def test_key_order_is_base_then_new_override_keys(self) -> None:
        result = deep_merge({"z": 1, "a": 2}, {"m": 3, "a": 4, "b": 5})
        self.assertEqual(list(result), ["z", "a", "m", "b"])

    def test_override_wins_on_type_mismatch_and_none(self) -> None:
        cases = [
            ({"a": 1}, 2),
            (1, {"a": 1}),
            ([1], {"a": 1}),
            ({"a": 1}, [1]),
            ({"a": 1}, None),
            ([1], "text"),
            ((1,), [2]),
            ((1,), (2,)),
            ({1}, {2}),
        ]
        for before, after in cases:
            for policy in LIST_POLICIES:
                with self.subTest(before=before, after=after, policy=policy):
                    result = deep_merge({"k": before}, {"k": after}, list_policy=policy)
                    self.assertEqual(result, {"k": after})

    def test_empty_inputs(self) -> None:
        self.assertEqual(deep_merge({}, {}), {})
        self.assertEqual(deep_merge({"a": 1}, {}), {"a": 1})
        self.assertEqual(deep_merge({}, {"a": 1}), {"a": 1})
        self.assertEqual(deep_merge({"a": {"b": 1}}, {"a": {}}), {"a": {"b": 1}})

    def test_non_dict_mappings_become_plain_dicts(self) -> None:
        base = MappingProxyType({"a": MappingProxyType({"b": 1})})
        override = {"a": {"c": 2}, "d": [MappingProxyType({"e": 3})]}
        result = deep_merge(base, override)
        self.assertEqual(result, {"a": {"b": 1, "c": 2}, "d": [{"e": 3}]})
        self.assertIs(type(result["a"]), dict)
        self.assertIs(type(result["d"][0]), dict)


class TestListPolicies(unittest.TestCase):
    def setUp(self) -> None:
        self.base = {"a": {"items": [1, 2, 2]}}
        self.override = {"a": {"items": [3, 1, 3]}}

    def merged_items(self, policy: str) -> list:
        return deep_merge(self.base, self.override, list_policy=policy)["a"]["items"]

    def test_default_is_replace(self) -> None:
        self.assertEqual(deep_merge(self.base, self.override), {"a": {"items": [3, 1, 3]}})

    def test_replace(self) -> None:
        self.assertEqual(self.merged_items("replace"), [3, 1, 3])

    def test_concat(self) -> None:
        self.assertEqual(self.merged_items("concat"), [1, 2, 2, 3, 1, 3])

    def test_unique_keeps_first_occurrences(self) -> None:
        self.assertEqual(self.merged_items("unique"), [1, 2, 3])

    def test_unique_handles_unhashable_items(self) -> None:
        base = {"k": [{"a": [1]}, [2], {3}]}
        override = {"k": [{"a": [1]}, [2], {3}, {"a": [4]}]}
        result = deep_merge(base, override, list_policy="unique")
        self.assertEqual(result["k"], [{"a": [1]}, [2], {3}, {"a": [4]}])

    def test_unique_distinguishes_types_at_any_depth(self) -> None:
        base = {"k": [1, {"a": 1}, [0], (1,)]}
        override = {"k": [True, 1.0, "1", {"a": True}, [False], (True,)]}
        result = deep_merge(base, override, list_policy="unique")
        self.assertEqual(
            [repr(item) for item in result["k"]],
            [repr(item) for item in base["k"] + override["k"]],
        )

    def test_one_sided_list_is_copied_with_duplicates(self) -> None:
        for policy in LIST_POLICIES:
            with self.subTest(policy=policy):
                result = deep_merge({"a": [1, 1]}, {"b": [2, 2]}, list_policy=policy)
                self.assertEqual(result, {"a": [1, 1], "b": [2, 2]})


class TestIsolation(unittest.TestCase):
    def test_inputs_are_not_mutated_and_result_shares_no_state(self) -> None:
        for policy in LIST_POLICIES:
            with self.subTest(policy=policy):
                base = {"m": {"l": [{"x": [1]}], "only_base": {"s": {1}}}}
                override = {"m": {"l": [{"y": [2]}]}, "only_override": ([3],)}
                base_before = copy.deepcopy(base)
                override_before = copy.deepcopy(override)

                result = deep_merge(base, override, list_policy=policy)
                self.assertEqual(base, base_before)
                self.assertEqual(override, override_before)

                for item in result["m"]["l"]:
                    for value in item.values():
                        value.append(99)
                    item.clear()
                result["m"]["l"].append(99)
                result["m"]["only_base"]["s"].add(99)
                result["only_override"][0].append(99)
                self.assertEqual(base, base_before)
                self.assertEqual(override, override_before)

    def test_repeated_references_are_copied_independently(self) -> None:
        shared = [1]
        result = deep_merge({"a": shared}, {"b": shared})
        self.assertIsNot(result["a"], result["b"])


class TestValidation(unittest.TestCase):
    def test_non_mapping_inputs_raise_type_error(self) -> None:
        for bad in (None, [], [("a", 1)], "a", 1):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    deep_merge(bad, {})
                with self.assertRaises(TypeError):
                    deep_merge({}, bad)

    def test_unknown_policy_raises_value_error(self) -> None:
        for bad in ("append", "Replace", None, ["concat"]):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    deep_merge({}, {}, list_policy=bad)


if __name__ == "__main__":
    unittest.main()
