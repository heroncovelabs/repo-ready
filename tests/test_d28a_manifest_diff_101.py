import dataclasses
import unittest

from repo_ready.d28a_manifest_diff_101 import (
    MAX_DEPTH,
    MAX_FIELD_NAME_LENGTH,
    MAX_FIELDS,
    FieldChange,
    ManifestDiff,
    ManifestDiffError,
    diff_manifests,
)


class TestHappyPaths(unittest.TestCase):
    def test_added_removed_changed_are_reported(self) -> None:
        before = {"version": "1.0.0", "channel": "stable", "old": 1}
        after = {"version": "1.1.0", "channel": "stable", "new": "x"}
        result = diff_manifests(before, after)
        self.assertEqual(
            result.entries,
            (
                FieldChange("new", "added", None, "x"),
                FieldChange("old", "removed", 1, None),
                FieldChange("version", "changed", "1.0.0", "1.1.0"),
            ),
        )

    def test_identical_manifests_produce_empty_diff(self) -> None:
        manifest = {"a": 1, "b": [1, 2], "c": {"d": None}}
        result = diff_manifests(manifest, dict(manifest))
        self.assertEqual(result, ManifestDiff())
        self.assertTrue(result.is_empty)

    def test_of_kind_filters_in_sorted_order(self) -> None:
        result = diff_manifests({"b": 1, "a": 1}, {"c": 2, "b": 2})
        self.assertEqual([e.field for e in result.of_kind("removed")], ["a"])
        self.assertEqual([e.field for e in result.of_kind("changed")], ["b"])
        self.assertEqual([e.field for e in result.of_kind("added")], ["c"])

    def test_nested_value_change_is_one_changed_entry(self) -> None:
        before = {"deps": {"x": "1", "y": ["a"]}}
        after = {"deps": {"x": "1", "y": ["a", "b"]}}
        result = diff_manifests(before, after)
        self.assertEqual(len(result.entries), 1)
        self.assertEqual(result.entries[0].kind, "changed")
        self.assertEqual(result.entries[0].before, {"x": "1", "y": ["a"]})


class TestEdgeCases(unittest.TestCase):
    def test_both_empty(self) -> None:
        self.assertTrue(diff_manifests({}, {}).is_empty)

    def test_empty_to_populated_and_back(self) -> None:
        added = diff_manifests({}, {"a": 1})
        self.assertEqual(added.entries, (FieldChange("a", "added", None, 1),))
        removed = diff_manifests({"a": 1}, {})
        self.assertEqual(removed.entries, (FieldChange("a", "removed", 1, None),))

    def test_none_value_is_distinct_from_missing_field(self) -> None:
        result = diff_manifests({"a": None}, {})
        self.assertEqual(result.entries, (FieldChange("a", "removed", None, None),))
        result = diff_manifests({}, {"a": None})
        self.assertEqual(result.entries, (FieldChange("a", "added", None, None),))

    def test_bool_is_not_equal_to_int(self) -> None:
        result = diff_manifests({"a": True}, {"a": 1})
        self.assertEqual(result.entries[0].kind, "changed")

    def test_int_and_float_with_same_value_are_equal(self) -> None:
        self.assertTrue(diff_manifests({"a": 1}, {"a": 1.0}).is_empty)

    def test_list_and_tuple_with_same_items_are_equal(self) -> None:
        self.assertTrue(diff_manifests({"a": [1, 2]}, {"a": (1, 2)}).is_empty)

    def test_list_order_matters(self) -> None:
        result = diff_manifests({"a": [1, 2]}, {"a": [2, 1]})
        self.assertEqual(result.entries[0].kind, "changed")

    def test_mapping_key_order_does_not_matter(self) -> None:
        self.assertTrue(
            diff_manifests({"a": {"x": 1, "y": 2}}, {"a": {"y": 2, "x": 1}}).is_empty
        )

    def test_boundary_field_name_length_accepted(self) -> None:
        name = "k" * MAX_FIELD_NAME_LENGTH
        result = diff_manifests({}, {name: 1})
        self.assertEqual(result.entries[0].field, name)

    def test_boundary_field_count_accepted(self) -> None:
        big = {f"f{i:05d}": i for i in range(MAX_FIELDS)}
        result = diff_manifests(big, {})
        self.assertEqual(len(result.entries), MAX_FIELDS)

    def test_boundary_depth_accepted(self) -> None:
        value: object = 0
        for _ in range(MAX_DEPTH - 1):
            value = [value]
        self.assertTrue(diff_manifests({"a": value}, {"a": value}).is_empty)

    def test_result_is_deterministic_regardless_of_insertion_order(self) -> None:
        before = {"z": 1, "a": 1, "m": 1}
        after_a = {"m": 2, "z": 2, "a": 2}
        after_b = {"a": 2, "m": 2, "z": 2}
        self.assertEqual(diff_manifests(before, after_a), diff_manifests(before, after_b))
        self.assertEqual(
            [e.field for e in diff_manifests(before, after_a).entries], ["a", "m", "z"]
        )

    def test_inputs_are_not_mutated_and_results_are_copies(self) -> None:
        before = {"a": [1]}
        after = {"a": [2]}
        result = diff_manifests(before, after)
        self.assertEqual(before, {"a": [1]})
        self.assertEqual(after, {"a": [2]})
        result.entries[0].before.append(99)  # type: ignore[union-attr]
        self.assertEqual(before, {"a": [1]})


class TestInvalidInputs(unittest.TestCase):
    def assertRaisesMessage(self, fragment: str, before: object, after: object) -> None:
        with self.assertRaises(ManifestDiffError) as ctx:
            diff_manifests(before, after)  # type: ignore[arg-type]
        self.assertIn(fragment, str(ctx.exception))

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(ManifestDiffError, ValueError))

    def test_non_mapping_before_and_after(self) -> None:
        self.assertRaisesMessage("before manifest must be a mapping", [], {})
        self.assertRaisesMessage("after manifest must be a mapping", {}, None)
        self.assertRaisesMessage("after manifest must be a mapping", {}, "abc")

    def test_non_string_key(self) -> None:
        self.assertRaisesMessage("keys must be non-empty strings", {1: "x"}, {})

    def test_empty_key(self) -> None:
        self.assertRaisesMessage("keys must be non-empty strings", {}, {"": 1})

    def test_too_long_key(self) -> None:
        name = "k" * (MAX_FIELD_NAME_LENGTH + 1)
        self.assertRaisesMessage("field name exceeds", {}, {name: 1})

    def test_too_many_fields(self) -> None:
        big = {f"f{i}": i for i in range(MAX_FIELDS + 1)}
        self.assertRaisesMessage("the limit is", big, {})

    def test_unsupported_value_type(self) -> None:
        self.assertRaisesMessage("after.a: unsupported value type set", {}, {"a": {1}})
        self.assertRaisesMessage("before.a: unsupported value type object", {"a": object()}, {})

    def test_non_finite_float(self) -> None:
        self.assertRaisesMessage("non-finite float", {"a": float("nan")}, {})
        self.assertRaisesMessage("non-finite float", {}, {"a": float("inf")})

    def test_nested_bad_value_reports_path(self) -> None:
        self.assertRaisesMessage("after.a[1]: unsupported value type bytes", {}, {"a": [1, b"x"]})

    def test_nested_non_string_key(self) -> None:
        self.assertRaisesMessage("nested mapping keys must be strings", {}, {"a": {1: 2}})

    def test_depth_limit_exceeded(self) -> None:
        value: object = 0
        for _ in range(MAX_DEPTH):
            value = [value]
        self.assertRaisesMessage("nesting exceeds depth", {"a": value}, {})


class TestFieldChangeValidation(unittest.TestCase):
    def test_is_frozen(self) -> None:
        change = FieldChange("a", "added", None, 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            change.kind = "removed"  # type: ignore[misc]

    def test_rejects_empty_field_name(self) -> None:
        with self.assertRaises(ManifestDiffError):
            FieldChange("", "added", None, 1)

    def test_rejects_non_string_field_name(self) -> None:
        with self.assertRaises(ManifestDiffError):
            FieldChange(3, "added", None, 1)  # type: ignore[arg-type]

    def test_rejects_unknown_kind(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "kind must be one of"):
            FieldChange("a", "renamed", None, 1)  # type: ignore[arg-type]

    def test_of_kind_rejects_unknown_kind(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "kind must be one of"):
            ManifestDiff().of_kind("bogus")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
