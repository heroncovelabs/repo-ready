import dataclasses
import unittest

from repo_ready.d28a_manifest_diff_031 import (
    FieldChange,
    ManifestDiff,
    diff_manifests,
)


class TestHappyPaths(unittest.TestCase):
    def test_added_removed_and_changed_fields(self) -> None:
        before = {"version": "1.0.0", "channel": "stable", "old": 1}
        after = {"version": "1.1.0", "channel": "stable", "new": 2}
        result = diff_manifests(before, after)
        self.assertEqual(
            result.added, (FieldChange("new", "added", None, 2),)
        )
        self.assertEqual(
            result.removed, (FieldChange("old", "removed", 1, None),)
        )
        self.assertEqual(
            result.changed, (FieldChange("version", "changed", "1.0.0", "1.1.0"),)
        )
        self.assertFalse(result.is_empty)

    def test_identical_manifests_are_empty(self) -> None:
        manifest = {"a": 1, "b": [1, 2], "c": {"d": None}}
        result = diff_manifests(manifest, dict(manifest))
        self.assertEqual(result, ManifestDiff())
        self.assertTrue(result.is_empty)
        self.assertEqual(result.entries, ())

    def test_nested_values_compared_by_equality(self) -> None:
        before = {"deps": {"x": "1"}}
        after = {"deps": {"x": "2"}}
        result = diff_manifests(before, after)
        self.assertEqual(
            [e.name for e in result.changed], ["deps"]
        )
        self.assertEqual(diff_manifests({"deps": {"x": "1"}}, {"deps": {"x": "1"}}).is_empty, True)

    def test_none_value_is_distinct_from_missing(self) -> None:
        result = diff_manifests({"a": None}, {})
        self.assertEqual(result.removed, (FieldChange("a", "removed", None, None),))
        result = diff_manifests({}, {"a": None})
        self.assertEqual(result.added, (FieldChange("a", "added", None, None),))
        self.assertEqual(diff_manifests({"a": None}, {"a": None}).is_empty, True)

    def test_value_change_to_none_is_changed(self) -> None:
        result = diff_manifests({"a": 1}, {"a": None})
        self.assertEqual(result.changed, (FieldChange("a", "changed", 1, None),))

    def test_entries_are_sorted_by_name_then_kind(self) -> None:
        before = {"b": 1, "c": 1, "e": 1}
        after = {"a": 1, "b": 2, "d": 1}
        result = diff_manifests(before, after)
        self.assertEqual(
            [(e.name, e.kind) for e in result.entries],
            [
                ("a", "added"),
                ("b", "changed"),
                ("c", "removed"),
                ("d", "added"),
                ("e", "removed"),
            ],
        )

    def test_categories_are_sorted_regardless_of_insertion_order(self) -> None:
        before = {"z": 1, "m": 1, "a": 1}
        after = {"a": 2, "m": 2, "z": 2}
        result = diff_manifests(before, after)
        self.assertEqual([e.name for e in result.changed], ["a", "m", "z"])
        forward = diff_manifests({"x": 1, "y": 1}, {})
        backward = diff_manifests({"y": 1, "x": 1}, {})
        self.assertEqual(forward, backward)
        self.assertEqual([e.name for e in forward.removed], ["x", "y"])

    def test_output_is_deterministic_across_calls(self) -> None:
        before = {"k%d" % i: i for i in range(20)}
        after = {"k%d" % i: i + (i % 3 == 0) for i in range(5, 30)}
        self.assertEqual(diff_manifests(before, after), diff_manifests(before, after))

    def test_inputs_are_not_mutated(self) -> None:
        before = {"a": [1], "b": 1}
        after = {"a": [2], "c": 3}
        before_copy = {"a": [1], "b": 1}
        after_copy = {"a": [2], "c": 3}
        diff_manifests(before, after)
        self.assertEqual(before, before_copy)
        self.assertEqual(after, after_copy)

    def test_empty_manifests(self) -> None:
        self.assertTrue(diff_manifests({}, {}).is_empty)
        result = diff_manifests({}, {"a": 1})
        self.assertEqual(result.added, (FieldChange("a", "added", None, 1),))
        result = diff_manifests({"a": 1}, {})
        self.assertEqual(result.removed, (FieldChange("a", "removed", 1, None),))

    def test_nan_value_is_not_reported_as_changed(self) -> None:
        nan = float("nan")
        self.assertTrue(diff_manifests({"x": nan}, {"x": float("nan")}).is_empty)
        self.assertEqual(
            len(diff_manifests({"x": nan}, {"x": 1.0}).changed), 1
        )

    def test_boundary_values_compare_correctly(self) -> None:
        # 0, False and 0.0 are equal in Python; the diff follows == semantics.
        self.assertTrue(diff_manifests({"a": 0}, {"a": False}).is_empty)
        self.assertEqual(len(diff_manifests({"a": 0}, {"a": ""}).changed), 1)
        long_name = "f" * 10_000
        result = diff_manifests({long_name: 1}, {})
        self.assertEqual(result.removed[0].name, long_name)

    def test_unicode_field_names_sort_by_code_point(self) -> None:
        result = diff_manifests({}, {"é": 1, "z": 1, "A": 1})
        self.assertEqual([e.name for e in result.added], ["A", "z", "é"])

    def test_result_and_entries_are_immutable(self) -> None:
        result = diff_manifests({"a": 1}, {"a": 2})
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.added = ()  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.changed[0].after = 3  # type: ignore[misc]
        self.assertIsInstance(result.changed, tuple)


class TestInvalidInputs(unittest.TestCase):
    def test_before_not_mapping_raises_type_error(self) -> None:
        with self.assertRaises(TypeError) as ctx:
            diff_manifests(["a"], {})
        self.assertIn("before manifest must be a mapping", str(ctx.exception))
        self.assertIn("list", str(ctx.exception))

    def test_after_not_mapping_raises_type_error(self) -> None:
        with self.assertRaises(TypeError) as ctx:
            diff_manifests({}, None)
        self.assertIn("after manifest must be a mapping", str(ctx.exception))
        self.assertIn("NoneType", str(ctx.exception))

    def test_string_manifest_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            diff_manifests("name=1", {})

    def test_non_string_field_name_raises_type_error(self) -> None:
        with self.assertRaises(TypeError) as ctx:
            diff_manifests({1: "x"}, {})
        self.assertIn("before manifest field names must be str", str(ctx.exception))
        self.assertIn("int", str(ctx.exception))

    def test_non_string_field_name_in_after_raises_type_error(self) -> None:
        with self.assertRaises(TypeError) as ctx:
            diff_manifests({}, {None: 1})
        self.assertIn("after manifest field names must be str", str(ctx.exception))

    def test_empty_field_name_raises_value_error(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            diff_manifests({"": 1}, {})
        self.assertIn("before manifest contains an empty field name", str(ctx.exception))

    def test_whitespace_field_name_raises_value_error(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            diff_manifests({}, {"   ": 1})
        self.assertIn("after manifest contains an empty field name", str(ctx.exception))

    def test_invalid_input_does_not_return_partial_result(self) -> None:
        with self.assertRaises(TypeError):
            diff_manifests({"a": 1}, {2: 1})


if __name__ == "__main__":
    unittest.main()
