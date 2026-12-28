import dataclasses
import math
import sys
import unittest

from repo_ready.d28a_manifest_diff_131 import (
    FieldChange,
    ManifestDiff,
    ManifestDiffError,
    diff_manifests,
)


class TestHappyPaths(unittest.TestCase):
    def test_reports_added_removed_and_changed(self) -> None:
        before = {"version": "1.0.0", "channel": "stable", "old": 1}
        after = {"version": "1.1.0", "channel": "stable", "new": "x"}
        result = diff_manifests(before, after)
        self.assertEqual(
            result.changes,
            (
                FieldChange("new", "added", None, "x"),
                FieldChange("old", "removed", 1, None),
                FieldChange("version", "changed", "1.0.0", "1.1.0"),
            ),
        )

    def test_identical_manifests_give_empty_diff(self) -> None:
        manifest = {"a": 1, "b": {"c": [1, 2]}}
        result = diff_manifests(manifest, dict(manifest))
        self.assertTrue(result.is_empty)
        self.assertEqual(result, ManifestDiff())

    def test_views_split_by_status(self) -> None:
        result = diff_manifests({"a": 1, "b": 1}, {"b": 2, "c": 3})
        self.assertEqual([c.name for c in result.added], ["c"])
        self.assertEqual([c.name for c in result.removed], ["a"])
        self.assertEqual([c.name for c in result.changed], ["b"])
        self.assertFalse(result.is_empty)

    def test_nested_values_compared_structurally(self) -> None:
        before = {"deps": {"x": ["1", "2"]}}
        after = {"deps": {"x": ["1", "3"]}}
        result = diff_manifests(before, after)
        self.assertEqual(
            result.changes,
            (FieldChange("deps", "changed", before["deps"], after["deps"]),),
        )

    def test_tuples_and_lists_with_same_items_are_equal(self) -> None:
        self.assertFalse(diff_manifests({"a": [1, 2]}, {"a": (1, 2)}).is_empty)
        self.assertTrue(diff_manifests({"a": (1, 2)}, {"a": (1, 2)}).is_empty)

    def test_none_value_is_distinct_from_missing(self) -> None:
        result = diff_manifests({}, {"a": None})
        self.assertEqual(result.changes, (FieldChange("a", "added", None, None),))
        result = diff_manifests({"a": None}, {})
        self.assertEqual(result.changes, (FieldChange("a", "removed", None, None),))

    def test_inputs_are_not_mutated(self) -> None:
        before = {"a": [1]}
        after = {"a": [2], "b": 1}
        diff_manifests(before, after)
        self.assertEqual(before, {"a": [1]})
        self.assertEqual(after, {"a": [2], "b": 1})


class TestEdgeCases(unittest.TestCase):
    def test_both_empty(self) -> None:
        self.assertTrue(diff_manifests({}, {}).is_empty)

    def test_empty_before_all_added(self) -> None:
        result = diff_manifests({}, {"b": 1, "a": 2})
        self.assertEqual([c.status for c in result.changes], ["added", "added"])

    def test_empty_after_all_removed(self) -> None:
        result = diff_manifests({"b": 1, "a": 2}, {})
        self.assertEqual([c.status for c in result.changes], ["removed", "removed"])

    def test_output_sorted_by_name_regardless_of_insertion_order(self) -> None:
        before = {"z": 1, "m": 1, "a": 1}
        after = {"a": 2, "q": 1, "z": 2, "m": 1}
        names = [c.name for c in diff_manifests(before, after).changes]
        self.assertEqual(names, ["a", "q", "z"])
        reversed_before = dict(reversed(list(before.items())))
        reversed_after = dict(reversed(list(after.items())))
        self.assertEqual(
            diff_manifests(reversed_before, reversed_after),
            diff_manifests(before, after),
        )

    def test_sorting_is_by_code_point(self) -> None:
        names = [c.name for c in diff_manifests({}, {"b": 1, "B": 1, "a": 1}).changes]
        self.assertEqual(names, ["B", "a", "b"])

    def test_type_mismatch_is_a_change(self) -> None:
        self.assertEqual(
            diff_manifests({"a": 1}, {"a": True}).changes,
            (FieldChange("a", "changed", 1, True),),
        )
        self.assertEqual(
            diff_manifests({"a": 1}, {"a": 1.0}).changes,
            (FieldChange("a", "changed", 1, 1.0),),
        )
        self.assertEqual(
            diff_manifests({"a": "1"}, {"a": 1}).changes,
            (FieldChange("a", "changed", "1", 1),),
        )

    def test_nested_type_mismatch_is_a_change(self) -> None:
        result = diff_manifests({"a": [1]}, {"a": [True]})
        self.assertEqual(len(result.changed), 1)

    def test_nested_key_set_difference_is_a_change(self) -> None:
        result = diff_manifests({"a": {"x": 1}}, {"a": {"x": 1, "y": None}})
        self.assertEqual(len(result.changed), 1)

    def test_nested_list_length_difference_is_a_change(self) -> None:
        result = diff_manifests({"a": [1]}, {"a": [1, 1]})
        self.assertEqual(len(result.changed), 1)

    def test_boundary_numbers(self) -> None:
        big = 2**80
        self.assertTrue(diff_manifests({"n": big}, {"n": 2**80}).is_empty)
        self.assertTrue(diff_manifests({"n": 0.0}, {"n": -0.0}).is_empty)
        self.assertTrue(
            diff_manifests({"n": sys.float_info.max}, {"n": sys.float_info.max}).is_empty
        )

    def test_empty_string_value_is_allowed(self) -> None:
        self.assertEqual(
            diff_manifests({"a": ""}, {"a": "x"}).changes,
            (FieldChange("a", "changed", "", "x"),),
        )

    def test_empty_nested_containers_are_allowed(self) -> None:
        self.assertTrue(diff_manifests({"a": {}, "b": []}, {"a": {}, "b": []}).is_empty)

    def test_result_is_frozen(self) -> None:
        result = diff_manifests({"a": 1}, {})
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.changes = ()  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.changes[0].name = "b"  # type: ignore[misc]


class TestInvalidInput(unittest.TestCase):
    def test_before_must_be_mapping(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "before manifest must be a mapping, got list"):
            diff_manifests([("a", 1)], {})  # type: ignore[arg-type]

    def test_after_must_be_mapping(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "after manifest must be a mapping, got NoneType"):
            diff_manifests({}, None)  # type: ignore[arg-type]

    def test_none_manifest_rejected(self) -> None:
        with self.assertRaises(ManifestDiffError):
            diff_manifests(None, {})  # type: ignore[arg-type]

    def test_non_string_key_rejected(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "keys must be strings, got int"):
            diff_manifests({1: "x"}, {})  # type: ignore[dict-item]

    def test_empty_key_rejected(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "keys must be non-empty"):
            diff_manifests({"": 1}, {})

    def test_whitespace_only_key_rejected(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "keys must be non-empty"):
            diff_manifests({}, {"   ": 1})

    def test_nan_rejected(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "finite number"):
            diff_manifests({"a": math.nan}, {})

    def test_infinity_rejected(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "finite number"):
            diff_manifests({}, {"a": math.inf})

    def test_unsupported_value_type_rejected(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "unsupported type set"):
            diff_manifests({"a": {1}}, {})

    def test_unsupported_value_type_reports_path(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, r"after\['deps'\]\[0\] has unsupported type object"):
            diff_manifests({}, {"deps": [object()]})

    def test_nested_non_string_key_rejected(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "nested mapping keys must be strings"):
            diff_manifests({"a": {2: "x"}}, {})  # type: ignore[dict-item]

    def test_nested_nan_rejected(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "finite number"):
            diff_manifests({"a": {"b": [math.nan]}}, {})

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(ManifestDiffError, ValueError))


if __name__ == "__main__":
    unittest.main()
