import dataclasses
import unittest

from repo_ready.d28a_manifest_diff_121 import (
    FieldChange,
    ManifestDiff,
    ManifestDiffError,
    diff_manifests,
)


class TestEmptyAndIdentical(unittest.TestCase):
    def test_two_empty_manifests_have_no_entries(self) -> None:
        result = diff_manifests({}, {})
        self.assertTrue(result.is_empty)
        self.assertEqual(result.entries(), ())

    def test_identical_manifests_are_empty(self) -> None:
        m = {"version": "1.0.0", "sha": "abc", "files": ["a", "b"]}
        self.assertTrue(diff_manifests(m, dict(m)).is_empty)

    def test_empty_old_reports_all_added(self) -> None:
        result = diff_manifests({}, {"b": 1, "a": 2})
        self.assertEqual(
            result.added,
            (FieldChange("a", "added", new=2), FieldChange("b", "added", new=1)),
        )
        self.assertEqual(result.removed, ())
        self.assertEqual(result.changed, ())
        self.assertFalse(result.is_empty)

    def test_empty_new_reports_all_removed(self) -> None:
        result = diff_manifests({"b": 1, "a": 2}, {})
        self.assertEqual(
            result.removed,
            (FieldChange("a", "removed", old=2), FieldChange("b", "removed", old=1)),
        )
        self.assertEqual(result.added, ())
        self.assertEqual(result.changed, ())


class TestClassification(unittest.TestCase):
    def test_added_field(self) -> None:
        result = diff_manifests({"a": 1}, {"a": 1, "b": "x"})
        self.assertEqual(result.added, (FieldChange("b", "added", new="x"),))
        self.assertEqual(result.removed, ())
        self.assertEqual(result.changed, ())

    def test_removed_field(self) -> None:
        result = diff_manifests({"a": 1, "b": "x"}, {"a": 1})
        self.assertEqual(result.removed, (FieldChange("b", "removed", old="x"),))
        self.assertEqual(result.added, ())
        self.assertEqual(result.changed, ())

    def test_changed_field_carries_both_values(self) -> None:
        result = diff_manifests({"version": "1.0.0"}, {"version": "1.1.0"})
        self.assertEqual(
            result.changed,
            (FieldChange("version", "changed", old="1.0.0", new="1.1.0"),),
        )
        self.assertEqual(result.added, ())
        self.assertEqual(result.removed, ())

    def test_mixed_changes_are_separated(self) -> None:
        old = {"keep": 1, "gone": 2, "moved": "a"}
        new = {"keep": 1, "fresh": 3, "moved": "b"}
        result = diff_manifests(old, new)
        self.assertEqual(result.added, (FieldChange("fresh", "added", new=3),))
        self.assertEqual(result.removed, (FieldChange("gone", "removed", old=2),))
        self.assertEqual(
            result.changed, (FieldChange("moved", "changed", old="a", new="b"),)
        )

    def test_none_value_is_a_real_value_not_absence(self) -> None:
        result = diff_manifests({}, {"a": None})
        self.assertEqual(result.added, (FieldChange("a", "added", new=None),))
        result = diff_manifests({"a": None}, {})
        self.assertEqual(result.removed, (FieldChange("a", "removed", old=None),))
        result = diff_manifests({"a": None}, {"a": 0})
        self.assertEqual(
            result.changed, (FieldChange("a", "changed", old=None, new=0),)
        )

    def test_entries_order_is_added_removed_changed(self) -> None:
        result = diff_manifests({"r": 1, "c": 1}, {"a": 1, "c": 2})
        kinds = [e.kind for e in result.entries()]
        self.assertEqual(kinds, ["added", "removed", "changed"])


class TestDeterministicOrdering(unittest.TestCase):
    def test_entries_sorted_by_key_regardless_of_insertion_order(self) -> None:
        old = {"z": 1, "m": 1, "a": 1}
        new = {"a": 2, "m": 2, "z": 2}
        first = diff_manifests(old, new)
        reordered = diff_manifests(dict(reversed(list(old.items()))), dict(reversed(list(new.items()))))
        self.assertEqual(first, reordered)
        self.assertEqual([c.key for c in first.changed], ["a", "m", "z"])

    def test_sorting_is_by_codepoint(self) -> None:
        result = diff_manifests({}, {"b": 1, "B": 1, "a": 1})
        self.assertEqual([c.key for c in result.added], ["B", "a", "b"])

    def test_repeated_calls_are_equal(self) -> None:
        old = {"x": [1, 2], "y": {"k": "v"}}
        new = {"x": [1, 3], "w": True}
        self.assertEqual(diff_manifests(old, new), diff_manifests(old, new))

    def test_as_dict_is_sorted_plain_data(self) -> None:
        result = diff_manifests({"b": 1, "c": 1}, {"a": 2, "c": 3})
        self.assertEqual(
            result.as_dict(),
            {
                "added": [{"key": "a", "new": 2}],
                "removed": [{"key": "b", "old": 1}],
                "changed": [{"key": "c", "old": 1, "new": 3}],
            },
        )


class TestValueComparison(unittest.TestCase):
    def test_bool_is_not_equal_to_int(self) -> None:
        result = diff_manifests({"flag": True}, {"flag": 1})
        self.assertEqual(
            result.changed, (FieldChange("flag", "changed", old=True, new=1),)
        )

    def test_nested_bool_is_not_equal_to_int(self) -> None:
        result = diff_manifests({"f": [False]}, {"f": [0]})
        self.assertEqual(len(result.changed), 1)

    def test_nested_equal_structures_are_unchanged(self) -> None:
        old = {"deps": {"a": ["1", "2"], "b": (3,)}}
        new = {"deps": {"a": ["1", "2"], "b": [3]}}
        self.assertTrue(diff_manifests(old, new).is_empty)

    def test_nested_mapping_difference_is_changed(self) -> None:
        result = diff_manifests({"deps": {"a": "1"}}, {"deps": {"a": "2"}})
        self.assertEqual(len(result.changed), 1)
        self.assertEqual(result.changed[0].key, "deps")

    def test_list_order_matters(self) -> None:
        result = diff_manifests({"files": ["a", "b"]}, {"files": ["b", "a"]})
        self.assertEqual(len(result.changed), 1)

    def test_list_length_matters(self) -> None:
        result = diff_manifests({"files": ["a"]}, {"files": ["a", "a"]})
        self.assertEqual(len(result.changed), 1)

    def test_int_and_float_equal_values_are_unchanged(self) -> None:
        self.assertTrue(diff_manifests({"n": 1}, {"n": 1.0}).is_empty)

    def test_empty_string_is_a_value(self) -> None:
        result = diff_manifests({"v": ""}, {"v": "x"})
        self.assertEqual(result.changed[0].old, "")

    def test_empty_containers_are_values(self) -> None:
        self.assertTrue(diff_manifests({"v": []}, {"v": ()}).is_empty)
        self.assertEqual(len(diff_manifests({"v": {}}, {"v": []}).changed), 1)


class TestBoundaries(unittest.TestCase):
    def test_single_character_key_accepted(self) -> None:
        self.assertEqual(diff_manifests({}, {"x": 1}).added[0].key, "x")

    def test_large_integer_accepted(self) -> None:
        big = 10 ** 30
        result = diff_manifests({"n": big}, {"n": big + 1})
        self.assertEqual(len(result.changed), 1)

    def test_negative_and_zero_numbers_accepted(self) -> None:
        result = diff_manifests({"a": -0.5, "b": 0}, {"a": 0.5, "b": 0})
        self.assertEqual([c.key for c in result.changed], ["a"])

    def test_nesting_at_maximum_depth_accepted(self) -> None:
        value: object = "leaf"
        for _ in range(32):
            value = [value]
        self.assertTrue(diff_manifests({"d": value}, {"d": value}).is_empty)

    def test_nesting_beyond_maximum_depth_rejected(self) -> None:
        value: object = "leaf"
        for _ in range(33):
            value = [value]
        with self.assertRaisesRegex(ManifestDiffError, "nested deeper"):
            diff_manifests({"d": value}, {})

    def test_result_is_frozen(self) -> None:
        result = diff_manifests({}, {"a": 1})
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.added = ()  # type: ignore[misc]
        self.assertIsInstance(result, ManifestDiff)


class TestInvalidInput(unittest.TestCase):
    def test_old_must_be_mapping(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "old manifest must be a mapping"):
            diff_manifests(["a"], {})  # type: ignore[arg-type]

    def test_new_must_be_mapping(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "new manifest must be a mapping"):
            diff_manifests({}, None)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            diff_manifests("nope", {})  # type: ignore[arg-type]

    def test_non_string_key_rejected(self) -> None:
        for key in (1, None, b"a", ("a",)):
            with self.subTest(key=key):
                with self.assertRaisesRegex(ManifestDiffError, "keys must be strings"):
                    diff_manifests({key: 1}, {})  # type: ignore[dict-item]

    def test_empty_and_blank_keys_rejected(self) -> None:
        for key in ("", "   ", "\t"):
            with self.subTest(key=key):
                with self.assertRaisesRegex(ManifestDiffError, "must be non-empty"):
                    diff_manifests({}, {key: 1})

    def test_nan_rejected(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "finite number"):
            diff_manifests({}, {"a": float("nan")})

    def test_infinity_rejected(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "finite number"):
            diff_manifests({"a": float("inf")}, {"a": 1})

    def test_unsupported_value_type_rejected_with_path(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, r"new\['a'\]\[0\] has unsupported type set"):
            diff_manifests({}, {"a": [{1}]})

    def test_unsupported_object_rejected(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "unsupported type object"):
            diff_manifests({"a": object()}, {})

    def test_bad_nested_key_rejected(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "keys must be strings"):
            diff_manifests({}, {"a": {1: "x"}})

    def test_bad_value_in_old_manifest_rejected(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "old\\['a'\\]"):
            diff_manifests({"a": b"bytes"}, {"a": "x"})

    def test_error_message_does_not_echo_value(self) -> None:
        secret = "s3cr3t-value"
        with self.assertRaises(ManifestDiffError) as ctx:
            diff_manifests({}, {"a": {1: secret}})
        self.assertNotIn(secret, str(ctx.exception))

    def test_validation_happens_even_when_other_side_is_empty(self) -> None:
        with self.assertRaises(ManifestDiffError):
            diff_manifests({}, {"a": object()})


if __name__ == "__main__":
    unittest.main()
