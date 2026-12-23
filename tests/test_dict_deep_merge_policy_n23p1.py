import copy
import unittest
from collections import namedtuple
from types import MappingProxyType

from repo_ready.dict_deep_merge_policy_n23p1 import LIST_POLICIES, deep_merge


class TestMappings(unittest.TestCase):
    def test_nested_mappings_merge_recursively(self) -> None:
        base = {"a": {"b": {"c": 1, "d": 2}}, "e": 3}
        override = {"a": {"b": {"d": 4, "f": 5}}}
        self.assertEqual(
            deep_merge(base, override),
            {"a": {"b": {"c": 1, "d": 4, "f": 5}}, "e": 3},
        )

    def test_empty_inputs(self) -> None:
        self.assertEqual(deep_merge({}, {}), {})
        self.assertEqual(deep_merge({"a": 1}, {}), {"a": 1})
        self.assertEqual(deep_merge({}, {"a": 1}), {"a": 1})
        self.assertEqual(deep_merge({"a": {"b": 1}}, {"a": {}}), {"a": {"b": 1}})

    def test_key_order_is_base_then_new_override_keys(self) -> None:
        result = deep_merge({"z": 1, "a": 2}, {"m": 3, "a": 4, "b": 5})
        self.assertEqual(list(result), ["z", "a", "m", "b"])

    def test_mismatched_types_take_override(self) -> None:
        cases = [
            ({"x": 1}, [1]),
            ([1], {"x": 1}),
            ({"x": 1}, None),
            (None, {"x": 1}),
            ([1], "text"),
            ((1,), (2,)),
            ([1], (2,)),
        ]
        for old, new in cases:
            for policy in LIST_POLICIES:
                with self.subTest(old=old, new=new, policy=policy):
                    self.assertEqual(deep_merge({"k": old}, {"k": new}, policy), {"k": new})

    def test_non_string_keys_are_preserved(self) -> None:
        self.assertEqual(
            deep_merge({1: {None: "a"}}, {1: {(2, 3): "b"}}),
            {1: {None: "a", (2, 3): "b"}},
        )

    def test_read_only_mappings_become_dicts(self) -> None:
        base = MappingProxyType({"a": MappingProxyType({"b": 1})})
        override = {"c": [MappingProxyType({"d": 2})]}
        result = deep_merge(base, override)
        self.assertEqual(result, {"a": {"b": 1}, "c": [{"d": 2}]})
        self.assertIs(type(result["a"]), dict)
        self.assertIs(type(result["c"][0]), dict)


    def test_mappings_inside_tuples_become_dicts(self) -> None:
        inner = MappingProxyType({"b": [1]})
        result = deep_merge({"a": (inner, [(inner,)])}, {})
        self.assertEqual(result, {"a": ({"b": [1]}, [({"b": [1]},)])})
        self.assertIs(type(result["a"]), tuple)
        self.assertIs(type(result["a"][0]), dict)
        self.assertIs(type(result["a"][1][0][0]), dict)
        result["a"][0]["b"].append(2)
        self.assertEqual(inner["b"], [1])

    def test_named_tuples_keep_their_type(self) -> None:
        Point = namedtuple("Point", "x y")
        source = Point(MappingProxyType({"a": 1}), [2])
        result = deep_merge({}, {"p": source})["p"]
        self.assertIs(type(result), Point)
        self.assertIs(type(result.x), dict)
        self.assertEqual(result, Point({"a": 1}, [2]))
        self.assertIsNot(result.y, source.y)


class TestListPolicies(unittest.TestCase):
    def test_available_policies(self) -> None:
        self.assertEqual(LIST_POLICIES, ("replace", "concat", "unique"))

    def test_default_is_replace(self) -> None:
        self.assertEqual(deep_merge({"a": [1, 2]}, {"a": [3]}), {"a": [3]})

    def test_replace(self) -> None:
        self.assertEqual(deep_merge({"a": [1, 2]}, {"a": []}, "replace"), {"a": []})

    def test_concat_keeps_order_and_duplicates(self) -> None:
        self.assertEqual(
            deep_merge({"a": [2, 1, 2]}, {"a": [1, 3]}, "concat"),
            {"a": [2, 1, 2, 1, 3]},
        )

    def test_unique_keeps_first_occurrence(self) -> None:
        self.assertEqual(
            deep_merge({"a": [2, 1, 2]}, {"a": [3, 1, 3]}, "unique"),
            {"a": [2, 1, 3]},
        )

    def test_unique_handles_unhashable_items(self) -> None:
        base = {"a": [{"x": 1}, [1]]}
        override = {"a": [[1], {"x": 1}, {"x": 2}]}
        self.assertEqual(
            deep_merge(base, override, "unique"),
            {"a": [{"x": 1}, [1], {"x": 2}]},
        )

    def test_unique_uses_equality(self) -> None:
        result = deep_merge({"a": [1]}, {"a": [True, 1.0, "1"]}, "unique")
        self.assertEqual(result, {"a": [1, "1"]})
        self.assertIs(type(result["a"][0]), int)

    def test_policy_applies_at_depth(self) -> None:
        base = {"a": {"b": [1]}}
        override = {"a": {"b": [1, 2]}}
        self.assertEqual(deep_merge(base, override, "concat"), {"a": {"b": [1, 1, 2]}})
        self.assertEqual(deep_merge(base, override, "unique"), {"a": {"b": [1, 2]}})

    def test_one_sided_lists_are_unchanged(self) -> None:
        self.assertEqual(
            deep_merge({"a": [1, 1]}, {"b": [2, 2]}, "unique"),
            {"a": [1, 1], "b": [2, 2]},
        )

    def test_mappings_inside_lists_are_not_merged(self) -> None:
        self.assertEqual(
            deep_merge({"a": [{"x": 1}]}, {"a": [{"y": 2}]}, "concat"),
            {"a": [{"x": 1}, {"y": 2}]},
        )


class TestImmutability(unittest.TestCase):
    def test_inputs_are_not_mutated_or_aliased(self) -> None:
        base = {"m": {"l": [{"v": 1}]}, "only_base": [[1]], "s": {1}}
        override = {"m": {"l": [{"v": 2}]}, "only_override": {"n": [2]}}
        for policy in LIST_POLICIES:
            with self.subTest(policy=policy):
                base_before = copy.deepcopy(base)
                override_before = copy.deepcopy(override)
                result = deep_merge(base, override, policy)
                self.assertEqual(base, base_before)
                self.assertEqual(override, override_before)
                for item in result["m"]["l"]:
                    item["v"] = 99
                result["m"]["l"].append(0)
                result["only_base"][0].append(0)
                result["only_override"]["n"].append(0)
                result["s"].add(0)
                self.assertEqual(base, base_before)
                self.assertEqual(override, override_before)

    def test_same_object_as_both_inputs(self) -> None:
        data = {"a": [1], "b": {"c": [2]}}
        self.assertEqual(
            deep_merge(data, data, "concat"),
            {"a": [1, 1], "b": {"c": [2, 2]}},
        )
        self.assertEqual(data, {"a": [1], "b": {"c": [2]}})

    def test_repeated_non_cyclic_references_are_allowed(self) -> None:
        shared = [1]
        self.assertEqual(deep_merge({"a": shared, "b": shared}, {}), {"a": [1], "b": [1]})


class TestInvalidInput(unittest.TestCase):
    def test_non_mapping_inputs(self) -> None:
        for bad in (None, [], "text", 1):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(TypeError, "base must be a mapping"):
                    deep_merge(bad, {})
                with self.assertRaisesRegex(TypeError, "override must be a mapping"):
                    deep_merge({}, bad)

    def test_unknown_policy(self) -> None:
        for bad in ("", "append", "Replace"):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "unknown list_policy"):
                    deep_merge({}, {}, bad)

    def test_non_string_policy(self) -> None:
        for bad in (None, 1, ["concat"]):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(TypeError, "list_policy must be a string"):
                    deep_merge({}, {}, bad)

    def test_self_referencing_containers(self) -> None:
        mapping: dict = {}
        mapping["self"] = mapping
        items: list = []
        items.append(items)
        for base, override in (
            (mapping, {}),
            ({}, mapping),
            (mapping, mapping),
            ({"a": items}, {}),
            ({"a": [1]}, {"a": items}),
        ):
            for policy in LIST_POLICIES:
                with self.subTest(policy=policy):
                    with self.assertRaisesRegex(ValueError, "self-referencing"):
                        deep_merge(base, override, policy)


if __name__ == "__main__":
    unittest.main()
