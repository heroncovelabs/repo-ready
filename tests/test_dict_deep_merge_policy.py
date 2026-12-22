import copy
import unittest
from collections import OrderedDict
from types import MappingProxyType

from repo_ready.dict_deep_merge_policy import LIST_POLICIES, deep_merge, deep_merge_all


class TestDeepMerge(unittest.TestCase):
    def test_disjoint_keys_are_combined(self) -> None:
        self.assertEqual(deep_merge({"a": 1}, {"b": 2}), {"a": 1, "b": 2})

    def test_scalar_override_wins(self) -> None:
        self.assertEqual(deep_merge({"a": 1, "b": 2}, {"a": 9}), {"a": 9, "b": 2})

    def test_nested_mappings_merge_recursively(self) -> None:
        base = {"db": {"host": "localhost", "opts": {"timeout": 5, "ssl": False}}}
        override = {"db": {"opts": {"ssl": True}, "port": 5432}}
        self.assertEqual(
            deep_merge(base, override),
            {"db": {"host": "localhost", "opts": {"timeout": 5, "ssl": True}, "port": 5432}},
        )

    def test_empty_inputs(self) -> None:
        self.assertEqual(deep_merge({}, {}), {})
        self.assertEqual(deep_merge({"a": [1]}, {}), {"a": [1]})
        self.assertEqual(deep_merge({}, {"a": {"b": 1}}), {"a": {"b": 1}})

    def test_none_override_replaces_value(self) -> None:
        self.assertEqual(deep_merge({"a": {"b": 1}}, {"a": None}), {"a": None})

    def test_type_mismatch_override_wins(self) -> None:
        for policy in LIST_POLICIES:
            with self.subTest(policy=policy):
                self.assertEqual(
                    deep_merge({"a": {"x": 1}, "b": [1]}, {"a": [2], "b": {"y": 2}}, list_policy=policy),
                    {"a": [2], "b": {"y": 2}},
                )
                self.assertEqual(deep_merge({"a": [1]}, {"a": 3}, list_policy=policy), {"a": 3})

    def test_tuples_are_not_merged_as_lists(self) -> None:
        self.assertEqual(deep_merge({"a": (1, 2)}, {"a": (3,)}, list_policy="concat"), {"a": (3,)})

    def test_key_order_is_deterministic(self) -> None:
        result = deep_merge({"b": 1, "a": 2}, {"c": 3, "a": 4, "d": 5})
        self.assertEqual(list(result), ["b", "a", "c", "d"])

    def test_non_string_keys_supported(self) -> None:
        self.assertEqual(deep_merge({1: {2: "x"}}, {1: {3: "y"}}), {1: {2: "x", 3: "y"}})

    def test_accepts_any_mapping_and_returns_plain_dicts(self) -> None:
        base = MappingProxyType({"a": OrderedDict(x=1)})
        override = OrderedDict(a=MappingProxyType({"y": 2}), b=OrderedDict(z=3))
        result = deep_merge(base, override)
        self.assertEqual(result, {"a": {"x": 1, "y": 2}, "b": {"z": 3}})
        self.assertIs(type(result), dict)
        self.assertIs(type(result["a"]), dict)
        self.assertIs(type(result["b"]), dict)


class TestListPolicies(unittest.TestCase):
    def test_default_policy_is_replace(self) -> None:
        self.assertEqual(deep_merge({"a": [1, 2]}, {"a": [3]}), {"a": [3]})

    def test_replace(self) -> None:
        self.assertEqual(deep_merge({"a": [1, 2]}, {"a": []}, list_policy="replace"), {"a": []})

    def test_concat_keeps_duplicates_and_order(self) -> None:
        self.assertEqual(
            deep_merge({"a": [1, 2]}, {"a": [2, 3]}, list_policy="concat"),
            {"a": [1, 2, 2, 3]},
        )

    def test_unique_drops_later_duplicates(self) -> None:
        self.assertEqual(
            deep_merge({"a": [3, 1, 3]}, {"a": [2, 1, 4, 2]}, list_policy="unique"),
            {"a": [3, 1, 2, 4]},
        )

    def test_unique_handles_unhashable_items(self) -> None:
        result = deep_merge(
            {"a": [{"k": 1}, [1, 2]]},
            {"a": [{"k": 1}, [1, 2], {"k": 2}]},
            list_policy="unique",
        )
        self.assertEqual(result, {"a": [{"k": 1}, [1, 2], {"k": 2}]})

    def test_unique_distinguishes_equal_values_of_different_types(self) -> None:
        result = deep_merge({"a": [1, True]}, {"a": [1.0, 1, True, "1"]}, list_policy="unique")
        self.assertEqual(result["a"], [1, True, 1.0, "1"])
        self.assertEqual([type(item) for item in result["a"]], [int, bool, float, str])

    def test_policy_applies_to_nested_lists(self) -> None:
        base = {"x": {"y": {"tags": ["a", "b"]}}}
        override = {"x": {"y": {"tags": ["b", "c"]}}}
        expected = {
            "replace": ["b", "c"],
            "concat": ["a", "b", "b", "c"],
            "unique": ["a", "b", "c"],
        }
        for policy, tags in expected.items():
            with self.subTest(policy=policy):
                self.assertEqual(deep_merge(base, override, list_policy=policy), {"x": {"y": {"tags": tags}}})

    def test_lists_inside_lists_are_not_merged_element_wise(self) -> None:
        self.assertEqual(
            deep_merge({"a": [[1]]}, {"a": [[2]]}, list_policy="concat"),
            {"a": [[1], [2]]},
        )


class TestNoMutationOrAliasing(unittest.TestCase):
    def test_inputs_are_not_mutated(self) -> None:
        base = {"a": {"b": [1, {"c": 2}]}, "s": {1, 2}}
        override = {"a": {"b": [3], "d": {"e": [4]}}, "s": {3}}
        base_snapshot = copy.deepcopy(base)
        override_snapshot = copy.deepcopy(override)
        for policy in LIST_POLICIES:
            with self.subTest(policy=policy):
                deep_merge(base, override, list_policy=policy)
                self.assertEqual(base, base_snapshot)
                self.assertEqual(override, override_snapshot)

    def test_result_shares_no_mutable_state_with_inputs(self) -> None:
        base = {"keep": {"list": [{"x": 1}]}, "only_base": [1]}
        override = {"new": {"list": [2]}, "set": {1}, "keep": {"list": [{"y": 2}]}}
        for policy in LIST_POLICIES:
            with self.subTest(policy=policy):
                result = deep_merge(base, override, list_policy=policy)
                result["only_base"].append(99)
                result["new"]["list"].append(99)
                result["set"].add(99)
                for item in result["keep"]["list"]:
                    item["mutated"] = True
                self.assertEqual(base, {"keep": {"list": [{"x": 1}]}, "only_base": [1]})
                self.assertEqual(override, {"new": {"list": [2]}, "set": {1}, "keep": {"list": [{"y": 2}]}})

    def test_repeated_calls_give_equal_results(self) -> None:
        base = {"a": [1, 2], "b": {"c": [3]}}
        override = {"a": [2, 3], "b": {"c": [3, 4], "d": 5}}
        first = deep_merge(base, override, list_policy="unique")
        second = deep_merge(base, override, list_policy="unique")
        self.assertEqual(first, second)
        self.assertEqual(list(first), list(second))


class TestDeepMergeAll(unittest.TestCase):
    def test_empty_iterable_returns_empty_dict(self) -> None:
        self.assertEqual(deep_merge_all([]), {})

    def test_single_mapping_is_copied(self) -> None:
        source = {"a": {"b": [1]}}
        result = deep_merge_all([source])
        self.assertEqual(result, source)
        result["a"]["b"].append(2)
        self.assertEqual(source, {"a": {"b": [1]}})

    def test_later_mappings_take_precedence(self) -> None:
        layers = [{"a": 1, "l": [1]}, {"a": 2, "b": {"c": 1}, "l": [2]}, {"b": {"d": 2}, "l": [1, 3]}]
        self.assertEqual(
            deep_merge_all(layers, list_policy="unique"),
            {"a": 2, "l": [1, 2, 3], "b": {"c": 1, "d": 2}},
        )
        self.assertEqual(deep_merge_all(layers, list_policy="concat")["l"], [1, 2, 1, 3])
        self.assertEqual(deep_merge_all(layers)["l"], [1, 3])

    def test_accepts_generator(self) -> None:
        self.assertEqual(deep_merge_all({"k": i} for i in range(3)), {"k": 2})


class TestInvalidInput(unittest.TestCase):
    def test_non_mapping_arguments_raise_type_error(self) -> None:
        for bad in (None, [], [("a", 1)], "abc", 1):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(TypeError, "base must be a mapping"):
                    deep_merge(bad, {})  # type: ignore[arg-type]
                with self.assertRaisesRegex(TypeError, "override must be a mapping"):
                    deep_merge({}, bad)  # type: ignore[arg-type]

    def test_unknown_policy_raises_value_error(self) -> None:
        for bad in ("", "append", "REPLACE", "merge"):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "unknown list_policy"):
                    deep_merge({}, {}, list_policy=bad)
                with self.assertRaisesRegex(ValueError, "unknown list_policy"):
                    deep_merge_all([], list_policy=bad)

    def test_non_string_policy_raises_type_error(self) -> None:
        for bad in (None, 1, ["concat"]):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(TypeError, "list_policy must be a str"):
                    deep_merge({}, {}, list_policy=bad)  # type: ignore[arg-type]

    def test_invalid_policy_checked_before_mappings(self) -> None:
        with self.assertRaises(ValueError):
            deep_merge(None, None, list_policy="bogus")  # type: ignore[arg-type]

    def test_merge_all_rejects_non_mapping_items(self) -> None:
        with self.assertRaisesRegex(TypeError, r"mappings\[1\] must be a mapping"):
            deep_merge_all([{"a": 1}, ["a"]])  # type: ignore[list-item]

    def test_merge_all_rejects_mapping_or_string_container(self) -> None:
        for bad in ({"a": 1}, "ab", b"ab"):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(TypeError, "iterable of mappings"):
                    deep_merge_all(bad)  # type: ignore[arg-type]

    def test_merge_all_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            deep_merge_all(5)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
