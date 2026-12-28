import dataclasses
import unittest

from repo_ready.d28a_manifest_diff_191 import (
    FieldChange,
    ManifestDiff,
    ManifestDiffError,
    manifest_diff,
)


class TestHappyPaths(unittest.TestCase):
    def test_added_removed_and_changed(self) -> None:
        old = {"version": "1.0.0", "python": "3.11", "gone": True}
        new = {"version": "1.1.0", "python": "3.11", "extra": [1, 2]}
        diff = manifest_diff(old, new)
        self.assertEqual(
            diff.added, (FieldChange("added", "extra", None, [1, 2]),)
        )
        self.assertEqual(
            diff.removed, (FieldChange("removed", "gone", True, None),)
        )
        self.assertEqual(
            diff.changed,
            (FieldChange("changed", "version", "1.0.0", "1.1.0"),),
        )
        self.assertTrue(diff.has_changes)

    def test_identical_manifests_have_no_changes(self) -> None:
        manifest = {"a": 1, "b": {"nested": [1, 2]}}
        diff = manifest_diff(manifest, dict(manifest))
        self.assertEqual(diff, ManifestDiff())
        self.assertFalse(diff.has_changes)
        self.assertEqual(diff.entries(), ())

    def test_entries_lists_added_then_removed_then_changed(self) -> None:
        diff = manifest_diff({"b": 1, "c": 1}, {"a": 1, "c": 2})
        self.assertEqual(
            [(e.kind, e.name) for e in diff.entries()],
            [("added", "a"), ("removed", "b"), ("changed", "c")],
        )

    def test_changed_value_equal_but_different_type_is_changed(self) -> None:
        diff = manifest_diff({"n": 1}, {"n": 1.5})
        self.assertEqual(
            diff.changed, (FieldChange("changed", "n", 1, 1.5),)
        )

    def test_none_value_is_distinct_from_missing_field(self) -> None:
        diff = manifest_diff({"x": None}, {})
        self.assertEqual(diff.removed, (FieldChange("removed", "x", None, None),))
        diff = manifest_diff({}, {"x": None})
        self.assertEqual(diff.added, (FieldChange("added", "x", None, None),))
        self.assertEqual(diff.changed, ())

    def test_inputs_are_not_mutated(self) -> None:
        old = {"a": 1}
        new = {"a": 2, "b": 3}
        manifest_diff(old, new)
        self.assertEqual(old, {"a": 1})
        self.assertEqual(new, {"a": 2, "b": 3})


class TestEmptyAndBoundaryInputs(unittest.TestCase):
    def test_both_empty(self) -> None:
        diff = manifest_diff({}, {})
        self.assertEqual(diff, ManifestDiff())
        self.assertFalse(diff.has_changes)

    def test_old_empty_all_added(self) -> None:
        diff = manifest_diff({}, {"b": 1, "a": 2})
        self.assertEqual(
            [e.name for e in diff.added], ["a", "b"]
        )
        self.assertEqual(diff.removed, ())
        self.assertEqual(diff.changed, ())

    def test_new_empty_all_removed(self) -> None:
        diff = manifest_diff({"b": 1, "a": 2}, {})
        self.assertEqual([e.name for e in diff.removed], ["a", "b"])
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.changed, ())

    def test_single_character_and_unicode_names(self) -> None:
        diff = manifest_diff({"a": 1}, {"é": 1, "a": 2})
        self.assertEqual([e.name for e in diff.added], ["é"])
        self.assertEqual([e.name for e in diff.changed], ["a"])

    def test_falsy_values_are_compared_correctly(self) -> None:
        diff = manifest_diff({"a": None, "b": "", "c": []}, {"a": 0, "b": "", "c": []})
        self.assertEqual([e.name for e in diff.changed], ["a"])
        self.assertEqual(diff.changed[0].before, None)
        self.assertEqual(diff.changed[0].after, 0)


class TestDeterministicOrdering(unittest.TestCase):
    def test_output_independent_of_insertion_order(self) -> None:
        old1 = {"z": 1, "m": 2, "a": 3}
        old2 = {"a": 3, "m": 2, "z": 1}
        new1 = {"q": 1, "b": 2, "z": 9}
        new2 = {"z": 9, "b": 2, "q": 1}
        self.assertEqual(manifest_diff(old1, new1), manifest_diff(old2, new2))

    def test_each_category_sorted_by_name(self) -> None:
        diff = manifest_diff(
            {"r": 1, "c": 1, "m": 1}, {"z": 1, "b": 1, "y": 1, "c": 2, "m": 3}
        )
        self.assertEqual([e.name for e in diff.added], ["b", "y", "z"])
        self.assertEqual([e.name for e in diff.removed], ["r"])
        self.assertEqual([e.name for e in diff.changed], ["c", "m"])

    def test_sorting_is_by_code_point(self) -> None:
        diff = manifest_diff({}, {"b": 1, "B": 1, "a": 1})
        self.assertEqual([e.name for e in diff.added], ["B", "a", "b"])


class TestResultTypes(unittest.TestCase):
    def test_result_is_frozen_and_tuples(self) -> None:
        diff = manifest_diff({"a": 1}, {"a": 2})
        self.assertIsInstance(diff.changed, tuple)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            diff.changed = ()  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            diff.changed[0].name = "x"  # type: ignore[misc]

    def test_field_change_defaults(self) -> None:
        change = FieldChange("added", "k")
        self.assertIsNone(change.before)
        self.assertIsNone(change.after)

    def test_default_manifest_diff_is_empty(self) -> None:
        self.assertEqual(ManifestDiff().entries(), ())


class TestInvalidInputs(unittest.TestCase):
    def test_old_not_mapping_raises(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "old manifest must be a mapping, got list"):
            manifest_diff([("a", 1)], {})  # type: ignore[arg-type]

    def test_new_not_mapping_raises(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "new manifest must be a mapping, got str"):
            manifest_diff({}, "a=1")  # type: ignore[arg-type]

    def test_none_manifest_raises(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "old manifest must be a mapping, got NoneType"):
            manifest_diff(None, {})  # type: ignore[arg-type]

    def test_non_string_field_name_raises(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "non-string field name: 1"):
            manifest_diff({1: "x"}, {})  # type: ignore[dict-item]

    def test_non_string_field_name_in_new_raises(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "new manifest has a non-string"):
            manifest_diff({}, {None: "x"})  # type: ignore[dict-item]

    def test_empty_field_name_raises(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "empty field name"):
            manifest_diff({"": 1}, {})

    def test_whitespace_only_field_name_raises(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "surrounding whitespace"):
            manifest_diff({}, {" ": 1})

    def test_padded_field_name_raises(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "surrounding whitespace"):
            manifest_diff({" version": "1"}, {})

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(ManifestDiffError, ValueError))


if __name__ == "__main__":
    unittest.main()
