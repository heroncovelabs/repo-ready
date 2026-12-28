import math
import unittest

from repo_ready.d28a_manifest_diff_081 import (
    MAX_DEPTH,
    FieldChange,
    ManifestDiff,
    ManifestDiffError,
    diff_manifests,
)


class TestHappyPaths(unittest.TestCase):
    def test_added_removed_changed_are_classified(self) -> None:
        old = {"version": "1.0.0", "channel": "stable", "gone": 1}
        new = {"version": "1.1.0", "channel": "stable", "fresh": "x"}
        diff = diff_manifests(old, new)
        self.assertEqual(diff.added, (FieldChange("added", "fresh", None, "x"),))
        self.assertEqual(diff.removed, (FieldChange("removed", "gone", 1, None),))
        self.assertEqual(
            diff.changed, (FieldChange("changed", "version", "1.0.0", "1.1.0"),)
        )
        self.assertTrue(diff.has_changes)

    def test_identical_manifests_produce_no_changes(self) -> None:
        manifest = {"a": 1, "b": [1, 2], "c": {"d": "e"}}
        diff = diff_manifests(manifest, dict(manifest))
        self.assertEqual(diff, ManifestDiff())
        self.assertFalse(diff.has_changes)

    def test_unchanged_fields_are_not_reported(self) -> None:
        diff = diff_manifests({"a": 1, "b": 2}, {"a": 1, "b": 3})
        self.assertEqual([c.field for c in diff.changed], ["b"])
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_inputs_are_not_mutated(self) -> None:
        old = {"a": [1, 2], "b": {"c": 1}}
        new = {"a": [1, 3], "d": None}
        old_copy = {"a": [1, 2], "b": {"c": 1}}
        new_copy = {"a": [1, 3], "d": None}
        diff_manifests(old, new)
        self.assertEqual(old, old_copy)
        self.assertEqual(new, new_copy)

    def test_nested_values_compared_by_content(self) -> None:
        diff = diff_manifests(
            {"deps": {"x": [1, {"y": "a"}]}},
            {"deps": {"x": [1, {"y": "b"}]}},
        )
        self.assertEqual(len(diff.changed), 1)
        self.assertEqual(diff.changed[0].field, "deps")
        self.assertEqual(diff.changed[0].old, {"x": [1, {"y": "a"}]})
        self.assertEqual(diff.changed[0].new, {"x": [1, {"y": "b"}]})

    def test_list_and_tuple_with_same_items_are_different_types(self) -> None:
        diff = diff_manifests({"t": (1, 2)}, {"t": [1, 2]})
        self.assertEqual([c.kind for c in diff.changed], ["changed"])

    def test_as_dict_is_plain_data(self) -> None:
        diff = diff_manifests({"a": 1}, {"b": 2})
        self.assertEqual(
            diff.as_dict(),
            {
                "added": [{"field": "b", "old": None, "new": 2}],
                "removed": [{"field": "a", "old": 1, "new": None}],
                "changed": [],
            },
        )


class TestEmptyAndBoundary(unittest.TestCase):
    def test_both_empty(self) -> None:
        self.assertEqual(diff_manifests({}, {}), ManifestDiff())

    def test_empty_old_all_added(self) -> None:
        diff = diff_manifests({}, {"a": 1, "b": 2})
        self.assertEqual([c.field for c in diff.added], ["a", "b"])
        self.assertEqual(diff.removed, ())
        self.assertEqual(diff.changed, ())

    def test_empty_new_all_removed(self) -> None:
        diff = diff_manifests({"a": 1}, {})
        self.assertEqual([c.field for c in diff.removed], ["a"])
        self.assertEqual(diff.added, ())

    def test_none_value_is_distinct_from_missing(self) -> None:
        diff = diff_manifests({}, {"a": None})
        self.assertEqual(diff.added, (FieldChange("added", "a", None, None),))
        diff = diff_manifests({"a": None}, {"a": 0})
        self.assertEqual(diff.changed, (FieldChange("changed", "a", None, 0),))

    def test_bool_and_int_are_not_equal(self) -> None:
        diff = diff_manifests({"a": 1}, {"a": True})
        self.assertEqual(len(diff.changed), 1)

    def test_int_and_float_are_not_equal(self) -> None:
        diff = diff_manifests({"a": 1}, {"a": 1.0})
        self.assertEqual(len(diff.changed), 1)

    def test_empty_string_value_is_allowed(self) -> None:
        diff = diff_manifests({"a": ""}, {"a": "x"})
        self.assertEqual(diff.changed[0].old, "")

    def test_zero_and_negative_and_large_numbers(self) -> None:
        diff = diff_manifests(
            {"z": 0, "n": -1, "big": 10**30, "f": -0.5},
            {"z": 0, "n": -2, "big": 10**30, "f": -0.5},
        )
        self.assertEqual([c.field for c in diff.changed], ["n"])

    def test_nesting_at_max_depth_is_allowed(self) -> None:
        value: object = "leaf"
        for _ in range(MAX_DEPTH - 1):
            value = {"k": value}
        diff = diff_manifests({"deep": value}, {"deep": value})
        self.assertFalse(diff.has_changes)

    def test_nesting_beyond_max_depth_is_rejected(self) -> None:
        value: object = "leaf"
        for _ in range(MAX_DEPTH + 1):
            value = [value]
        with self.assertRaisesRegex(ManifestDiffError, "nesting deeper"):
            diff_manifests({"deep": value}, {})


class TestOrdering(unittest.TestCase):
    def test_buckets_sorted_by_field_name_regardless_of_insertion(self) -> None:
        old = {"zeta": 1, "alpha": 1, "mid": 1}
        new = {"omega": 2, "beta": 2, "kappa": 2}
        diff = diff_manifests(old, new)
        self.assertEqual([c.field for c in diff.added], ["beta", "kappa", "omega"])
        self.assertEqual([c.field for c in diff.removed], ["alpha", "mid", "zeta"])

    def test_changed_sorted_by_field(self) -> None:
        diff = diff_manifests({"b": 1, "a": 1, "c": 1}, {"b": 2, "a": 2, "c": 2})
        self.assertEqual([c.field for c in diff.changed], ["a", "b", "c"])

    def test_same_output_for_reversed_insertion_order(self) -> None:
        old1 = {"a": 1, "b": 2, "c": 3}
        old2 = {"c": 3, "b": 2, "a": 1}
        new1 = {"d": 4, "a": 9}
        new2 = {"a": 9, "d": 4}
        self.assertEqual(diff_manifests(old1, new1), diff_manifests(old2, new2))

    def test_entries_orders_all_changes_by_field(self) -> None:
        diff = diff_manifests({"b": 1, "c": 1}, {"a": 1, "b": 2})
        self.assertEqual(
            [(c.field, c.kind) for c in diff.entries()],
            [("a", "added"), ("b", "changed"), ("c", "removed")],
        )

    def test_repeated_calls_are_deterministic(self) -> None:
        old = {f"k{i}": i for i in range(50)}
        new = {f"k{i}": i + (i % 3 == 0) for i in range(0, 60, 1)}
        first = diff_manifests(old, new)
        for _ in range(3):
            self.assertEqual(diff_manifests(old, new), first)


class TestValidationErrors(unittest.TestCase):
    def test_old_must_be_mapping(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "old must be a mapping, got list"):
            diff_manifests([("a", 1)], {})  # type: ignore[arg-type]

    def test_new_must_be_mapping(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "new must be a mapping, got str"):
            diff_manifests({}, "a=1")  # type: ignore[arg-type]

    def test_none_manifest_rejected(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "old must be a mapping, got NoneType"):
            diff_manifests(None, {})  # type: ignore[arg-type]

    def test_non_str_top_level_key_rejected(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "old: field names must be str, got int"):
            diff_manifests({1: "x"}, {})  # type: ignore[dict-item]

    def test_empty_field_name_rejected(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "must be non-empty"):
            diff_manifests({"": 1}, {})

    def test_whitespace_only_field_name_rejected(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "must be non-empty"):
            diff_manifests({}, {"   ": 1})

    def test_non_str_nested_key_rejected_with_path(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "nested mapping keys must be str, got int"):
            diff_manifests({"a": {1: "x"}}, {})  # type: ignore[dict-item]

    def test_unsupported_value_type_rejected_with_path(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, r"new\['a'\]: unsupported value type set"):
            diff_manifests({}, {"a": {1, 2}})

    def test_unsupported_nested_type_reports_index(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, r"old\['a'\]\[1\]: unsupported value type object"):
            diff_manifests({"a": [1, object()]}, {})

    def test_nan_rejected(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "non-finite float"):
            diff_manifests({"a": math.nan}, {})

    def test_infinity_rejected_in_nested_value(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "non-finite float"):
            diff_manifests({}, {"a": {"b": [math.inf]}})

    def test_errors_are_value_errors(self) -> None:
        with self.assertRaises(ValueError):
            diff_manifests({"": 1}, {})

    def test_invalid_old_reported_before_invalid_new(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "^old"):
            diff_manifests({"": 1}, {1: 2})  # type: ignore[dict-item]


class TestApiSurface(unittest.TestCase):
    def test_field_change_is_frozen(self) -> None:
        change = FieldChange("added", "a", None, 1)
        with self.assertRaises(AttributeError):
            change.field = "b"  # type: ignore[misc]

    def test_manifest_diff_is_frozen(self) -> None:
        diff = ManifestDiff()
        with self.assertRaises(AttributeError):
            diff.added = ()  # type: ignore[misc]

    def test_has_changes_false_for_empty(self) -> None:
        self.assertFalse(ManifestDiff().has_changes)


if __name__ == "__main__":
    unittest.main()
