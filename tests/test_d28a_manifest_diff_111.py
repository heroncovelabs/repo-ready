import dataclasses
import unittest

from repo_ready.d28a_manifest_diff_111 import (
    FieldChange,
    ManifestDiff,
    ManifestDiffError,
    diff_manifests,
)


class TestHappyPaths(unittest.TestCase):
    def test_added_removed_changed_are_classified(self) -> None:
        old = {"version": "1.0", "name": "app", "gone": 1}
        new = {"version": "1.1", "name": "app", "fresh": 2}
        result = diff_manifests(old, new)
        self.assertEqual(result.added, (FieldChange(key="fresh", new=2),))
        self.assertEqual(result.removed, (FieldChange(key="gone", old=1),))
        self.assertEqual(
            result.changed,
            (FieldChange(key="version", old="1.0", new="1.1"),),
        )
        self.assertTrue(result.has_changes)

    def test_identical_manifests_have_no_changes(self) -> None:
        m = {"a": 1, "b": [1, 2], "c": {"x": None}}
        result = diff_manifests(m, dict(m))
        self.assertEqual(result, ManifestDiff())
        self.assertFalse(result.has_changes)

    def test_nested_values_compared_by_equality(self) -> None:
        old = {"deps": {"x": [1, 2]}}
        new = {"deps": {"x": [1, 2]}}
        self.assertFalse(diff_manifests(old, new).has_changes)
        new = {"deps": {"x": [1, 3]}}
        result = diff_manifests(old, new)
        self.assertEqual(
            result.changed,
            (FieldChange(key="deps", old={"x": [1, 2]}, new={"x": [1, 3]}),),
        )

    def test_inputs_are_not_mutated(self) -> None:
        old = {"a": 1}
        new = {"a": 2, "b": 3}
        diff_manifests(old, new)
        self.assertEqual(old, {"a": 1})
        self.assertEqual(new, {"a": 2, "b": 3})

    def test_changed_value_none_on_one_side_is_still_a_change(self) -> None:
        result = diff_manifests({"a": None}, {"a": 0})
        self.assertEqual(result.changed, (FieldChange(key="a", old=None, new=0),))


class TestEdgeCases(unittest.TestCase):
    def test_both_empty(self) -> None:
        result = diff_manifests({}, {})
        self.assertEqual(result, ManifestDiff(added=(), removed=(), changed=()))
        self.assertFalse(result.has_changes)

    def test_empty_old_all_added(self) -> None:
        result = diff_manifests({}, {"b": 1, "a": 2})
        self.assertEqual(
            result.added,
            (FieldChange(key="a", new=2), FieldChange(key="b", new=1)),
        )
        self.assertEqual(result.removed, ())
        self.assertEqual(result.changed, ())

    def test_empty_new_all_removed(self) -> None:
        result = diff_manifests({"b": 1, "a": 2}, {})
        self.assertEqual(
            result.removed,
            (FieldChange(key="a", old=2), FieldChange(key="b", old=1)),
        )
        self.assertEqual(result.added, ())

    def test_output_order_independent_of_insertion_order(self) -> None:
        old = {"z": 1, "m": 1, "a": 1}
        new = {"a": 2, "q": 9, "z": 2, "m": 1, "b": 9}
        forward = diff_manifests(old, new)
        reversed_ = diff_manifests(
            dict(reversed(list(old.items()))), dict(reversed(list(new.items())))
        )
        self.assertEqual(forward, reversed_)
        self.assertEqual([c.key for c in forward.added], ["b", "q"])
        self.assertEqual([c.key for c in forward.changed], ["a", "z"])

    def test_keys_compared_exactly_case_sensitive(self) -> None:
        result = diff_manifests({"Name": 1}, {"name": 1})
        self.assertEqual([c.key for c in result.removed], ["Name"])
        self.assertEqual([c.key for c in result.added], ["name"])

    def test_falsy_values_are_distinct_from_missing(self) -> None:
        result = diff_manifests({}, {"a": None, "b": 0, "c": ""})
        self.assertEqual([c.key for c in result.added], ["a", "b", "c"])
        self.assertEqual(result.changed, ())

    def test_long_key_and_unicode_key_accepted(self) -> None:
        key = "k" * 10000 + "é"
        result = diff_manifests({key: 1}, {key: 2})
        self.assertEqual(result.changed[0].key, key)

    def test_mapping_types_other_than_dict_accepted(self) -> None:
        from types import MappingProxyType

        result = diff_manifests(MappingProxyType({"a": 1}), MappingProxyType({}))
        self.assertEqual(result.removed, (FieldChange(key="a", old=1),))

    def test_each_group_is_a_tuple(self) -> None:
        result = diff_manifests({"a": 1}, {"b": 1})
        self.assertIsInstance(result.added, tuple)
        self.assertIsInstance(result.removed, tuple)
        self.assertIsInstance(result.changed, tuple)


class TestDataclasses(unittest.TestCase):
    def test_field_change_is_frozen(self) -> None:
        change = FieldChange(key="a", old=1, new=2)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            change.key = "b"  # type: ignore[misc]

    def test_manifest_diff_is_frozen(self) -> None:
        result = ManifestDiff()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.added = ()  # type: ignore[misc]

    def test_field_change_rejects_blank_key(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "FieldChange.key"):
            FieldChange(key="  ")

    def test_field_change_rejects_non_str_key(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "must be a str"):
            FieldChange(key=1)  # type: ignore[arg-type]

    def test_equal_diffs_compare_equal(self) -> None:
        a = diff_manifests({"a": 1}, {"a": 2})
        b = diff_manifests({"a": 1}, {"a": 2})
        self.assertEqual(a, b)
        self.assertEqual(hash(a), hash(b))


class TestInvalidInputs(unittest.TestCase):
    def test_old_not_mapping(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "old manifest must be a mapping, got list"):
            diff_manifests([("a", 1)], {})  # type: ignore[arg-type]

    def test_new_not_mapping(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "new manifest must be a mapping, got NoneType"):
            diff_manifests({}, None)  # type: ignore[arg-type]

    def test_string_is_not_a_manifest(self) -> None:
        with self.assertRaises(ManifestDiffError):
            diff_manifests("abc", {})  # type: ignore[arg-type]

    def test_non_str_key_in_old(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "old manifest key must be a str, got int"):
            diff_manifests({1: "x"}, {})  # type: ignore[dict-item]

    def test_non_str_key_in_new(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "new manifest key must be a str, got tuple"):
            diff_manifests({}, {("a",): 1})  # type: ignore[dict-item]

    def test_empty_key_rejected(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "non-blank"):
            diff_manifests({"": 1}, {})

    def test_whitespace_only_key_rejected(self) -> None:
        with self.assertRaisesRegex(ManifestDiffError, "non-blank"):
            diff_manifests({}, {"   ": 1})

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            diff_manifests(None, {})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
