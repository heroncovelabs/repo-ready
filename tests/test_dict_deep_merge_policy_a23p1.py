import copy
import unittest

from repo_ready.dict_deep_merge_policy_a23p1 import (
    CONCAT,
    DEFAULT_LIST_POLICY,
    REPLACE,
    UNIQUE,
    deep_merge,
)


class TestReplacePolicy(unittest.TestCase):
    def test_default_policy_is_replace(self) -> None:
        self.assertEqual(DEFAULT_LIST_POLICY, REPLACE)
        self.assertEqual(deep_merge({"l": [1, 2]}, {"l": [3]}), {"l": [3]})

    def test_nested_mappings_merge_recursively(self) -> None:
        base = {"a": {"x": 1, "y": {"deep": 1, "keep": True}}}
        override = {"a": {"y": {"deep": 2}, "z": 3}}
        self.assertEqual(
            deep_merge(base, override, list_policy=REPLACE),
            {"a": {"x": 1, "y": {"deep": 2, "keep": True}, "z": 3}},
        )

    def test_keys_from_each_side_are_kept(self) -> None:
        self.assertEqual(
            deep_merge({"a": 1}, {"b": 2}),
            {"a": 1, "b": 2},
        )

    def test_scalar_override_replaces_value(self) -> None:
        self.assertEqual(deep_merge({"a": 1, "b": "x"}, {"a": 2}), {"a": 2, "b": "x"})

    def test_mapping_replaced_by_scalar(self) -> None:
        self.assertEqual(deep_merge({"a": {"x": 1}}, {"a": 5}), {"a": 5})

    def test_scalar_replaced_by_mapping(self) -> None:
        self.assertEqual(deep_merge({"a": 1}, {"a": {"x": 1}}), {"a": {"x": 1}})

    def test_list_replaced_by_scalar_and_scalar_by_list(self) -> None:
        self.assertEqual(deep_merge({"l": [1]}, {"l": "s"}), {"l": "s"})
        self.assertEqual(deep_merge({"l": "s"}, {"l": [1]}), {"l": [1]})

    def test_mapping_and_list_do_not_merge(self) -> None:
        self.assertEqual(deep_merge({"a": {"x": 1}}, {"a": [1, 2]}), {"a": [1, 2]})
        self.assertEqual(deep_merge({"a": [1, 2]}, {"a": {"x": 1}}), {"a": {"x": 1}})

    def test_replace_list_with_empty_list(self) -> None:
        self.assertEqual(deep_merge({"l": [1, 2]}, {"l": []}), {"l": []})

    def test_tuple_is_treated_as_scalar(self) -> None:
        self.assertEqual(deep_merge({"t": (1, 2)}, {"t": [3]}), {"t": [3]})
        self.assertEqual(deep_merge({"t": [1]}, {"t": (3,)}), {"t": (3,)})


class TestConcatPolicy(unittest.TestCase):
    def test_concat_appends_override_items(self) -> None:
        self.assertEqual(
            deep_merge({"l": [1, 2]}, {"l": [2, 3]}, list_policy=CONCAT),
            {"l": [1, 2, 2, 3]},
        )

    def test_concat_with_empty_sides(self) -> None:
        self.assertEqual(deep_merge({"l": []}, {"l": []}, list_policy=CONCAT), {"l": []})
        self.assertEqual(deep_merge({"l": []}, {"l": [1]}, list_policy=CONCAT), {"l": [1]})
        self.assertEqual(deep_merge({"l": [1]}, {"l": []}, list_policy=CONCAT), {"l": [1]})

    def test_concat_applies_in_nested_mappings(self) -> None:
        base = {"a": {"tags": ["x"]}, "other": [1]}
        override = {"a": {"tags": ["y"]}, "other": [2]}
        self.assertEqual(
            deep_merge(base, override, list_policy=CONCAT),
            {"a": {"tags": ["x", "y"]}, "other": [1, 2]},
        )

    def test_concat_keeps_duplicates_and_order(self) -> None:
        self.assertEqual(
            deep_merge({"l": ["b", "a"]}, {"l": ["a", "c"]}, list_policy=CONCAT),
            {"l": ["b", "a", "a", "c"]},
        )

    def test_list_only_on_one_side_is_copied(self) -> None:
        self.assertEqual(
            deep_merge({"only_base": [1]}, {"only_over": [2]}, list_policy=CONCAT),
            {"only_base": [1], "only_over": [2]},
        )


class TestUniquePolicy(unittest.TestCase):
    def test_unique_drops_repeats_keeping_first(self) -> None:
        self.assertEqual(
            deep_merge({"l": [1, 2, 2]}, {"l": [2, 3, 1]}, list_policy=UNIQUE),
            {"l": [1, 2, 3]},
        )

    def test_unique_dedupes_within_base_too(self) -> None:
        self.assertEqual(deep_merge({"l": [1, 1]}, {"l": []}, list_policy=UNIQUE), {"l": [1]})

    def test_unique_with_empty_lists(self) -> None:
        self.assertEqual(deep_merge({"l": []}, {"l": []}, list_policy=UNIQUE), {"l": []})
        self.assertEqual(deep_merge({"l": []}, {"l": [1, 1]}, list_policy=UNIQUE), {"l": [1]})

    def test_unique_supports_unhashable_items(self) -> None:
        self.assertEqual(
            deep_merge({"l": [{"a": 1}]}, {"l": [{"a": 1}, {"a": 2}]}, list_policy=UNIQUE),
            {"l": [{"a": 1}, {"a": 2}]},
        )
        self.assertEqual(
            deep_merge({"l": [[1], [1]]}, {"l": [[2]]}, list_policy=UNIQUE),
            {"l": [[1], [2]]},
        )

    def test_unique_nested(self) -> None:
        self.assertEqual(
            deep_merge({"a": {"l": ["x"]}}, {"a": {"l": ["x", "y"]}}, list_policy=UNIQUE),
            {"a": {"l": ["x", "y"]}},
        )


class TestNonMutationAndCopies(unittest.TestCase):
    def _inputs(self):
        base = {"a": {"x": [1, {"k": 1}], "m": {"n": 1}}, "l": [1, 2]}
        override = {"a": {"x": [{"k": 2}], "m": {"o": 2}}, "l": [2, 3]}
        return base, override

    def test_inputs_unchanged_for_every_policy(self) -> None:
        for policy in (REPLACE, CONCAT, UNIQUE):
            base, override = self._inputs()
            base_before = copy.deepcopy(base)
            override_before = copy.deepcopy(override)
            deep_merge(base, override, list_policy=policy)
            self.assertEqual(base, base_before)
            self.assertEqual(override, override_before)

    def test_result_shares_no_mutable_objects_with_inputs(self) -> None:
        base = {"a": {"m": {"n": 1}}, "l": [[1]]}
        override = {"b": {"p": [2]}, "l": [[2]]}
        result = deep_merge(base, override, list_policy=REPLACE)
        self.assertIsNot(result["a"], base["a"])
        self.assertIsNot(result["a"]["m"], base["a"]["m"])
        self.assertIsNot(result["b"], override["b"])
        self.assertIsNot(result["b"]["p"], override["b"]["p"])
        self.assertIsNot(result["l"], override["l"])
        self.assertIsNot(result["l"][0], override["l"][0])

    def test_mutating_result_does_not_affect_inputs(self) -> None:
        base = {"a": {"l": [1]}}
        override = {"b": {"l": [2]}}
        result = deep_merge(base, override, list_policy=CONCAT)
        result["a"]["l"].append(99)
        result["b"]["l"].append(99)
        self.assertEqual(base, {"a": {"l": [1]}})
        self.assertEqual(override, {"b": {"l": [2]}})

    def test_empty_override_returns_equal_copy(self) -> None:
        base = {"a": {"l": [1]}}
        result = deep_merge(base, {})
        self.assertEqual(result, base)
        self.assertIsNot(result["a"], base["a"])

    def test_both_empty(self) -> None:
        self.assertEqual(deep_merge({}, {}), {})

    def test_result_is_a_plain_dict(self) -> None:
        self.assertIs(type(deep_merge({}, {"a": 1})), dict)


class TestWorkedExample(unittest.TestCase):
    def test_realistic_config_merge(self) -> None:
        base = {
            "lint": {"select": ["E", "F"], "ignore": ["E501"], "strict": False},
            "paths": ["src"],
        }
        override = {
            "lint": {"select": ["F", "W"], "ignore": ["E501", "W291"], "strict": True},
            "paths": ["tests"],
        }
        self.assertEqual(
            deep_merge(base, override, list_policy=CONCAT),
            {
                "lint": {
                    "select": ["E", "F", "F", "W"],
                    "ignore": ["E501", "E501", "W291"],
                    "strict": True,
                },
                "paths": ["src", "tests"],
            },
        )
        self.assertEqual(
            deep_merge(base, override, list_policy=UNIQUE)["lint"]["select"],
            ["E", "F", "W"],
        )
        self.assertEqual(
            deep_merge(base, override)["lint"]["select"],
            ["F", "W"],
        )


class TestErrors(unittest.TestCase):
    def test_base_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            deep_merge([("a", 1)], {})  # type: ignore[arg-type]

    def test_override_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            deep_merge({}, None)  # type: ignore[arg-type]

    def test_non_string_top_level_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            deep_merge({1: "a"}, {})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            deep_merge({}, {2: "b"})  # type: ignore[dict-item]

    def test_non_string_nested_key_rejected(self) -> None:
        with self.assertRaises(TypeError) as ctx:
            deep_merge({"a": {"ok": 1}}, {"a": {(1, 2): 3}})  # type: ignore[dict-item]
        self.assertIn("at a", str(ctx.exception))

    def test_unknown_policy_rejected(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            deep_merge({}, {}, list_policy="append")
        self.assertIn("'append'", str(ctx.exception))

    def test_policy_is_case_sensitive(self) -> None:
        with self.assertRaises(ValueError):
            deep_merge({}, {}, list_policy="Concat")

    def test_empty_policy_rejected(self) -> None:
        with self.assertRaises(ValueError):
            deep_merge({}, {}, list_policy="")

    def test_non_string_policy_rejected(self) -> None:
        with self.assertRaises(TypeError):
            deep_merge({}, {}, list_policy=None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
