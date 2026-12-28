import dataclasses
import unittest
from collections import OrderedDict

from repo_ready.d28a_manifest_diff_021 import (
    MAX_NESTING_DEPTH,
    FieldChange,
    ManifestDiff,
    diff_manifests,
    validate_manifest,
)


class TestHappyPaths(unittest.TestCase):
    def test_identical_manifests_yield_empty_diff(self) -> None:
        m = {"version": "1.0.0", "build": 7}
        result = diff_manifests(m, dict(m))
        self.assertIsInstance(result, ManifestDiff)
        self.assertTrue(result.is_empty)
        self.assertEqual(result.changes, ())

    def test_added_field(self) -> None:
        result = diff_manifests({"a": 1}, {"a": 1, "b": "x"})
        self.assertEqual(result.changes, (FieldChange("b", "added", after="x"),))
        self.assertEqual(len(result.added), 1)
        self.assertEqual(result.removed, ())
        self.assertEqual(result.changed, ())

    def test_removed_field(self) -> None:
        result = diff_manifests({"a": 1, "b": 2}, {"a": 1})
        self.assertEqual(result.changes, (FieldChange("b", "removed", before=2),))
        self.assertEqual(len(result.removed), 1)
        self.assertEqual(result.added, ())

    def test_changed_field(self) -> None:
        result = diff_manifests({"v": "1.0"}, {"v": "1.1"})
        self.assertEqual(
            result.changes, (FieldChange("v", "changed", before="1.0", after="1.1"),)
        )
        self.assertEqual(len(result.changed), 1)

    def test_mixed_changes_are_sorted_by_name(self) -> None:
        before = {"zeta": 1, "alpha": 1, "mid": 1, "same": 5}
        after = {"beta": 2, "alpha": 2, "mid": 1, "same": 5}
        result = diff_manifests(before, after)
        self.assertEqual(
            [(c.name, c.kind) for c in result.changes],
            [
                ("alpha", "changed"),
                ("beta", "added"),
                ("zeta", "removed"),
            ],
        )

    def test_output_independent_of_insertion_order(self) -> None:
        before_a = {"x": 1, "y": 2, "z": 3}
        before_b = {"z": 3, "y": 2, "x": 1}
        after_a = {"w": 0, "x": 9}
        after_b = {"x": 9, "w": 0}
        self.assertEqual(
            diff_manifests(before_a, after_a), diff_manifests(before_b, after_b)
        )

    def test_repeated_calls_are_identical(self) -> None:
        before = {"a": 1, "b": [1, 2]}
        after = {"a": 2, "c": {"k": None}}
        self.assertEqual(diff_manifests(before, after), diff_manifests(before, after))

    def test_none_value_is_distinct_from_missing(self) -> None:
        added = diff_manifests({}, {"a": None})
        self.assertEqual(added.changes, (FieldChange("a", "added", after=None),))
        removed = diff_manifests({"a": None}, {})
        self.assertEqual(removed.changes, (FieldChange("a", "removed", before=None),))
        changed = diff_manifests({"a": None}, {"a": 0})
        self.assertEqual(changed.changes, (FieldChange("a", "changed", before=None, after=0),))

    def test_none_to_none_is_no_change(self) -> None:
        self.assertTrue(diff_manifests({"a": None}, {"a": None}).is_empty)

    def test_nested_values_compared_by_equality(self) -> None:
        self.assertTrue(
            diff_manifests({"d": {"k": [1, {"n": 2}]}}, {"d": {"k": [1, {"n": 2}]}}).is_empty
        )
        result = diff_manifests({"d": {"k": [1]}}, {"d": {"k": [2]}})
        self.assertEqual([c.kind for c in result.changes], ["changed"])

    def test_bool_is_distinct_from_int_even_when_equal_in_python(self) -> None:
        self.assertEqual([c.kind for c in diff_manifests({"a": True}, {"a": 1}).changes], ["changed"])
        self.assertEqual([c.kind for c in diff_manifests({"a": False}, {"a": 0}).changes], ["changed"])
        self.assertTrue(diff_manifests({"a": True}, {"a": True}).is_empty)

    def test_nested_list_vs_tuple_equal(self) -> None:
        self.assertTrue(diff_manifests({"a": {"k": (1, [2])}}, {"a": {"k": [1, (2,)]}}).is_empty)

    def test_nested_bool_vs_int_is_change(self) -> None:
        result = diff_manifests({"a": [True]}, {"a": [1]})
        self.assertEqual([c.kind for c in result.changes], ["changed"])

    def test_list_order_matters(self) -> None:
        result = diff_manifests({"a": [1, 2]}, {"a": [2, 1]})
        self.assertEqual([c.kind for c in result.changes], ["changed"])

    def test_tuple_and_list_values_accepted(self) -> None:
        result = diff_manifests({"t": (1, 2)}, {"t": [1, 2]})
        self.assertTrue(result.is_empty)

    def test_ordered_dict_and_mapping_inputs_accepted(self) -> None:
        result = diff_manifests(OrderedDict([("a", 1)]), OrderedDict([("a", 2)]))
        self.assertEqual(result.changes[0].kind, "changed")

    def test_inputs_are_not_mutated(self) -> None:
        before = {"a": {"x": [1]}, "b": 1}
        after = {"a": {"x": [2]}, "c": 3}
        before_copy = repr(before)
        after_copy = repr(after)
        diff_manifests(before, after)
        self.assertEqual(repr(before), before_copy)
        self.assertEqual(repr(after), after_copy)

    def test_result_is_frozen(self) -> None:
        result = diff_manifests({"a": 1}, {"a": 2})
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.changes = ()  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.changes[0].name = "x"  # type: ignore[misc]

    def test_as_dict_is_stable(self) -> None:
        change = FieldChange("a", "changed", before=1, after=2)
        self.assertEqual(
            change.as_dict(),
            {"name": "a", "kind": "changed", "before": 1, "after": 2},
        )


class TestEmptyAndBoundaryInputs(unittest.TestCase):
    def test_both_empty(self) -> None:
        self.assertTrue(diff_manifests({}, {}).is_empty)

    def test_empty_before(self) -> None:
        result = diff_manifests({}, {"a": 1})
        self.assertEqual([c.kind for c in result.changes], ["added"])

    def test_empty_after(self) -> None:
        result = diff_manifests({"a": 1}, {})
        self.assertEqual([c.kind for c in result.changes], ["removed"])

    def test_single_character_field_name(self) -> None:
        self.assertEqual(diff_manifests({"a": 1}, {"a": 1}).changes, ())

    def test_whitespace_only_name_is_allowed_as_nonempty(self) -> None:
        result = diff_manifests({}, {" ": 1})
        self.assertEqual(result.changes[0].name, " ")

    def test_numeric_boundaries(self) -> None:
        big = 2**80
        result = diff_manifests({"n": -0.0, "i": 0}, {"n": 0.0, "i": big})
        self.assertEqual([c.name for c in result.changes], ["i"])

    def test_max_depth_accepted(self) -> None:
        value: object = 1
        for _ in range(MAX_NESTING_DEPTH - 1):
            value = [value]
        self.assertTrue(diff_manifests({"d": value}, {"d": value}).is_empty)

    def test_depth_over_limit_rejected(self) -> None:
        value: object = 1
        for _ in range(MAX_NESTING_DEPTH + 5):
            value = [value]
        with self.assertRaisesRegex(ValueError, "nesting depth"):
            diff_manifests({"d": value}, {})

    def test_cyclic_value_rejected(self) -> None:
        cyc: list = []
        cyc.append(cyc)
        with self.assertRaisesRegex(ValueError, "nesting depth"):
            diff_manifests({"d": cyc}, {})


class TestInvalidInputs(unittest.TestCase):
    def test_before_not_mapping(self) -> None:
        with self.assertRaisesRegex(TypeError, "before must be a mapping, got list"):
            diff_manifests([("a", 1)], {})  # type: ignore[arg-type]

    def test_after_not_mapping(self) -> None:
        with self.assertRaisesRegex(TypeError, "after must be a mapping, got str"):
            diff_manifests({}, "a=1")  # type: ignore[arg-type]

    def test_none_manifest_rejected(self) -> None:
        with self.assertRaises(TypeError):
            diff_manifests(None, {})  # type: ignore[arg-type]

    def test_non_str_field_name_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "field names must be str, got int"):
            diff_manifests({1: "x"}, {})  # type: ignore[dict-item]

    def test_empty_field_name_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-empty"):
            diff_manifests({"": 1}, {})

    def test_after_empty_field_name_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "after.*non-empty"):
            diff_manifests({}, {"": 1})

    def test_unsupported_value_type_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "unsupported type set"):
            diff_manifests({"a": {1}}, {})

    def test_unsupported_object_value_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "unsupported type object"):
            diff_manifests({"a": object()}, {})

    def test_nan_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "finite"):
            diff_manifests({"a": float("nan")}, {})

    def test_infinity_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "finite"):
            diff_manifests({}, {"a": float("inf")})

    def test_nested_non_str_key_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "nested keys must be str"):
            diff_manifests({"a": {2: 1}}, {})

    def test_nested_unsupported_value_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "unsupported type bytes"):
            diff_manifests({"a": [b"x"]}, {})

    def test_nested_nan_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "finite"):
            diff_manifests({"a": {"b": [float("nan")]}}, {})

    def test_validate_manifest_returns_input(self) -> None:
        m = {"a": 1}
        self.assertIs(validate_manifest(m), m)

    def test_validate_manifest_label_in_message(self) -> None:
        with self.assertRaisesRegex(TypeError, "release must be a mapping"):
            validate_manifest(3, label="release")


if __name__ == "__main__":
    unittest.main()
