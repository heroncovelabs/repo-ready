import dataclasses
import unittest

from repo_ready.d28a_manifest_diff_041 import (
    MAX_DEPTH,
    FieldChange,
    ManifestDiff,
    diff_manifests,
)


def _nested(depth: int) -> dict:
    doc: dict = {"leaf": 1}
    for _ in range(depth):
        doc = {"n": doc}
    return doc


class TestHappyPaths(unittest.TestCase):
    def test_identical_manifests_have_empty_diff(self) -> None:
        doc = {"name": "pkg", "version": "1.0.0"}
        result = diff_manifests(doc, dict(doc))
        self.assertIsInstance(result, ManifestDiff)
        self.assertTrue(result.is_empty)
        self.assertEqual(result.changes, ())

    def test_added_field(self) -> None:
        result = diff_manifests({"a": 1}, {"a": 1, "b": "x"})
        self.assertEqual(result.changes, (FieldChange("b", "added", None, "x"),))
        self.assertEqual(len(result.added), 1)
        self.assertEqual(result.removed, ())
        self.assertEqual(result.changed, ())

    def test_removed_field(self) -> None:
        result = diff_manifests({"a": 1, "b": 2}, {"a": 1})
        self.assertEqual(result.changes, (FieldChange("b", "removed", 2, None),))
        self.assertEqual(len(result.removed), 1)
        self.assertEqual(result.added, ())

    def test_changed_field(self) -> None:
        result = diff_manifests({"version": "1.0.0"}, {"version": "1.1.0"})
        self.assertEqual(
            result.changes,
            (FieldChange("version", "changed", "1.0.0", "1.1.0"),),
        )
        self.assertEqual(len(result.changed), 1)

    def test_nested_fields_use_dotted_paths(self) -> None:
        before = {"build": {"python": "3.11", "os": "linux"}}
        after = {"build": {"python": "3.12", "arch": "x86_64"}}
        result = diff_manifests(before, after)
        self.assertEqual(
            result.changes,
            (
                FieldChange("build.arch", "added", None, "x86_64"),
                FieldChange("build.os", "removed", "linux", None),
                FieldChange("build.python", "changed", "3.11", "3.12"),
            ),
        )

    def test_list_values_compared_as_whole_and_stored_as_tuples(self) -> None:
        result = diff_manifests({"tags": ["a", "b"]}, {"tags": ["a", "c"]})
        self.assertEqual(
            result.changes,
            (FieldChange("tags", "changed", ("a", "b"), ("a", "c")),),
        )

    def test_equal_lists_are_not_changes(self) -> None:
        self.assertTrue(diff_manifests({"t": [1, [2]]}, {"t": (1, (2,))}).is_empty)

    def test_mixed_changes_in_one_diff(self) -> None:
        result = diff_manifests(
            {"a": 1, "b": 2, "c": 3}, {"a": 1, "b": 5, "d": 4}
        )
        self.assertEqual(
            [(c.path, c.kind) for c in result.changes],
            [("b", "changed"), ("c", "removed"), ("d", "added")],
        )

    def test_result_is_frozen(self) -> None:
        result = diff_manifests({"a": 1}, {"a": 2})
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.changes = ()  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.changes[0].kind = "added"  # type: ignore[misc]

    def test_inputs_are_not_mutated(self) -> None:
        before = {"a": {"b": [1, 2]}, "c": {}}
        after = {"a": {"b": [1, 3]}}
        before_copy = {"a": {"b": [1, 2]}, "c": {}}
        after_copy = {"a": {"b": [1, 3]}}
        diff_manifests(before, after)
        self.assertEqual(before, before_copy)
        self.assertEqual(after, after_copy)


class TestEmptyAndBoundaryInputs(unittest.TestCase):
    def test_both_empty_mappings(self) -> None:
        self.assertTrue(diff_manifests({}, {}).is_empty)

    def test_empty_before_reports_all_added(self) -> None:
        result = diff_manifests({}, {"a": 1, "b": 2})
        self.assertEqual([c.kind for c in result.changes], ["added", "added"])

    def test_empty_after_reports_all_removed(self) -> None:
        result = diff_manifests({"a": 1, "b": 2}, {})
        self.assertEqual([c.kind for c in result.changes], ["removed", "removed"])

    def test_empty_nested_mapping_is_a_leaf_value(self) -> None:
        result = diff_manifests({"extra": {}}, {"extra": {"x": 1}})
        self.assertEqual(
            result.changes,
            (
                FieldChange("extra", "removed", {}, None),
                FieldChange("extra.x", "added", None, 1),
            ),
        )

    def test_empty_list_and_none_values(self) -> None:
        result = diff_manifests({"a": []}, {"a": None})
        self.assertEqual(result.changes, (FieldChange("a", "changed", (), None),))

    def test_type_difference_bool_vs_int_is_a_change(self) -> None:
        result = diff_manifests({"flag": True}, {"flag": 1})
        self.assertEqual(result.changes, (FieldChange("flag", "changed", True, 1),))

    def test_type_difference_int_vs_float_is_a_change(self) -> None:
        result = diff_manifests({"n": 1}, {"n": 1.0})
        self.assertEqual(result.changes, (FieldChange("n", "changed", 1, 1.0),))

    def test_none_vs_missing_is_added(self) -> None:
        result = diff_manifests({}, {"a": None})
        self.assertEqual(result.changes, (FieldChange("a", "added", None, None),))

    def test_max_depth_is_accepted(self) -> None:
        result = diff_manifests(_nested(MAX_DEPTH - 1), _nested(MAX_DEPTH - 1))
        self.assertTrue(result.is_empty)

    def test_depth_beyond_max_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "nested deeper"):
            diff_manifests(_nested(MAX_DEPTH + 5), {})

    def test_deep_list_beyond_max_is_rejected(self) -> None:
        value: object = 1
        for _ in range(MAX_DEPTH + 5):
            value = [value]
        with self.assertRaisesRegex(ValueError, "nested deeper"):
            diff_manifests({"a": value}, {})

    def test_large_integers_and_negative_zero_boundaries(self) -> None:
        big = 10**30
        self.assertTrue(diff_manifests({"n": big}, {"n": big}).is_empty)
        # Floats compare by value, as in JSON: 0.0 and -0.0 are the same field value.
        self.assertTrue(diff_manifests({"n": 0.0}, {"n": -0.0}).is_empty)


class TestDeterministicOrdering(unittest.TestCase):
    def test_changes_sorted_by_path(self) -> None:
        before = {"zeta": 1, "alpha": 1, "mid": {"b": 1, "a": 1}}
        after = {"zeta": 2, "alpha": 2, "mid": {"b": 2, "a": 2}}
        paths = [c.path for c in diff_manifests(before, after).changes]
        self.assertEqual(paths, ["alpha", "mid.a", "mid.b", "zeta"])

    def test_output_independent_of_key_insertion_order(self) -> None:
        before_a = {"x": 1, "y": 2, "z": 3}
        before_b = {"z": 3, "y": 2, "x": 1}
        after_a = {"w": 0, "x": 9}
        after_b = {"x": 9, "w": 0}
        self.assertEqual(
            diff_manifests(before_a, after_a),
            diff_manifests(before_b, after_b),
        )

    def test_repeated_calls_are_equal(self) -> None:
        before = {"a": 1, "b": {"c": 2}}
        after = {"a": 2, "d": 3}
        self.assertEqual(diff_manifests(before, after), diff_manifests(before, after))

    def test_each_path_reported_once(self) -> None:
        result = diff_manifests({"a": 1, "b": 2}, {"a": 3, "b": 2, "c": 4})
        paths = [c.path for c in result.changes]
        self.assertEqual(len(paths), len(set(paths)))


class TestInvalidInputs(unittest.TestCase):
    def test_before_must_be_mapping(self) -> None:
        with self.assertRaisesRegex(TypeError, "before manifest must be a mapping, got list"):
            diff_manifests([("a", 1)], {})  # type: ignore[arg-type]

    def test_after_must_be_mapping(self) -> None:
        with self.assertRaisesRegex(TypeError, "after manifest must be a mapping, got str"):
            diff_manifests({}, "not a mapping")  # type: ignore[arg-type]

    def test_none_manifest_rejected(self) -> None:
        with self.assertRaises(TypeError):
            diff_manifests(None, {})  # type: ignore[arg-type]

    def test_non_string_key_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "keys must be strings"):
            diff_manifests({1: "x"}, {})  # type: ignore[dict-item]

    def test_non_string_nested_key_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "under 'outer.'"):
            diff_manifests({"outer": {None: 1}}, {})  # type: ignore[dict-item]

    def test_empty_key_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty key"):
            diff_manifests({"": 1}, {})

    def test_empty_nested_key_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty key under 'a.'"):
            diff_manifests({"a": {"": 1}}, {})

    def test_dotted_key_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "contains '.'"):
            diff_manifests({"a.b": 1}, {})

    def test_unsupported_value_type_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "unsupported type set"):
            diff_manifests({"a": {1}}, {})

    def test_unsupported_object_inside_list_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "unsupported type object"):
            diff_manifests({"a": [object()]}, {})

    def test_mapping_inside_list_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "unsupported type dict"):
            diff_manifests({"a": [{"x": 1}]}, {})

    def test_empty_mapping_inside_list_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "unsupported type dict"):
            diff_manifests({"a": [{}]}, {})

    def test_nan_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "not a finite float"):
            diff_manifests({"a": float("nan")}, {})

    def test_infinity_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "not a finite float"):
            diff_manifests({}, {"a": float("inf")})

    def test_validation_applies_to_after_side(self) -> None:
        with self.assertRaisesRegex(TypeError, "after manifest field 'a'"):
            diff_manifests({}, {"a": object()})


if __name__ == "__main__":
    unittest.main()
