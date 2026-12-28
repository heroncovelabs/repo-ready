import copy
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28a_manifest_diff_091 import FieldChange, diff_manifests

BEFORE = {
    "name": "repo-ready",
    "version": "1.4.0",
    "channel": "stable",
    "build": {"sha": "abc123", "runner": "linux"},
    "artifacts": ["wheel", "sdist"],
}
AFTER = {
    "name": "repo-ready",
    "version": "1.5.0",
    "build": {"sha": "def456", "runner": "linux", "duration_s": 42},
    "artifacts": ["wheel", "sdist"],
    "notes": None,
}


class TestDiffManifests(unittest.TestCase):
    def test_reports_added_removed_and_changed_fields(self) -> None:
        self.assertEqual(
            diff_manifests(BEFORE, AFTER),
            [
                FieldChange("build.duration_s", "added", None, 42),
                FieldChange("build.sha", "changed", "abc123", "def456"),
                FieldChange("channel", "removed", "stable", None),
                FieldChange("notes", "added", None, None),
                FieldChange("version", "changed", "1.4.0", "1.5.0"),
            ],
        )

    def test_identical_manifests_have_no_changes(self) -> None:
        self.assertEqual(diff_manifests(BEFORE, copy.deepcopy(BEFORE)), [])

    def test_empty_inputs(self) -> None:
        self.assertEqual(diff_manifests({}, {}), [])
        self.assertEqual(
            diff_manifests({}, {"b": 2, "a": 1}),
            [FieldChange("a", "added", None, 1), FieldChange("b", "added", None, 2)],
        )
        self.assertEqual(
            diff_manifests({"a": 1}, {}),
            [FieldChange("a", "removed", 1, None)],
        )

    def test_empty_nested_mapping_is_a_value(self) -> None:
        self.assertEqual(diff_manifests({}, {"meta": {}}), [FieldChange("meta", "added", None, {})])
        self.assertEqual(diff_manifests({"meta": {}}, {"meta": {}}), [])

    def test_order_independent_of_key_insertion_order(self) -> None:
        reordered_before = dict(reversed(list(BEFORE.items())))
        reordered_after = dict(reversed(list(AFTER.items())))
        self.assertEqual(diff_manifests(BEFORE, AFTER), diff_manifests(reordered_before, reordered_after))

    def test_orders_by_path_segments(self) -> None:
        changes = diff_manifests({"a": {}}, {"a-b": 1, "a": {"z": 1}, "b": 1})
        self.assertEqual([c.path for c in changes], ["a.z", "a-b", "b"])

    def test_strict_type_comparison(self) -> None:
        self.assertEqual(
            diff_manifests({"a": 1, "b": 0, "c": 1}, {"a": 1.0, "b": False, "c": True}),
            [
                FieldChange("a", "changed", 1, 1.0),
                FieldChange("b", "changed", 0, False),
                FieldChange("c", "changed", 1, True),
            ],
        )

    def test_strict_comparison_inside_lists_and_nested_values(self) -> None:
        self.assertEqual(
            diff_manifests({"tags": [1, "x"]}, {"tags": [True, "x"]}),
            [FieldChange("tags", "changed", [1, "x"], [True, "x"])],
        )
        self.assertEqual(diff_manifests({"tags": ["a", "b"]}, {"tags": ("a", "b")}), [])
        self.assertEqual(len(diff_manifests({"tags": ["a", "b"]}, {"tags": ["b", "a"]})), 1)

    def test_mapping_replaced_by_scalar_reported_once(self) -> None:
        self.assertEqual(
            diff_manifests({"build": {"sha": "abc"}}, {"build": "abc"}),
            [FieldChange("build", "changed", {"sha": "abc"}, "abc")],
        )
        self.assertEqual(
            diff_manifests({"build": None}, {"build": {"sha": "abc"}}),
            [FieldChange("build", "changed", None, {"sha": "abc"})],
        )

    def test_none_value_changes(self) -> None:
        self.assertEqual(
            diff_manifests({"notes": None}, {"notes": ""}),
            [FieldChange("notes", "changed", None, "")],
        )
        self.assertEqual(diff_manifests({"notes": None}, {}), [FieldChange("notes", "removed", None, None)])

    def test_boundary_numbers(self) -> None:
        big = 2**63
        self.assertEqual(diff_manifests({"n": big}, {"n": big}), [])
        self.assertEqual(diff_manifests({"n": big}, {"n": big + 1}), [FieldChange("n", "changed", big, big + 1)])
        self.assertEqual(diff_manifests({"f": 0.0}, {"f": -0.0}), [])
        self.assertEqual(diff_manifests({"f": 1e308}, {"f": 1e308}), [])

    def test_deeply_nested_paths(self) -> None:
        self.assertEqual(
            diff_manifests({"a": {"b": {"c": {"d": 1}}}}, {"a": {"b": {"c": {"d": 2}}}}),
            [FieldChange("a.b.c.d", "changed", 1, 2)],
        )

    def test_inputs_are_not_mutated(self) -> None:
        before, after = copy.deepcopy(BEFORE), copy.deepcopy(AFTER)
        diff_manifests(before, after)
        self.assertEqual(before, BEFORE)
        self.assertEqual(after, AFTER)

    def test_field_change_is_frozen(self) -> None:
        (change,) = diff_manifests({}, {"a": 1})
        with self.assertRaises(FrozenInstanceError):
            change.kind = "removed"  # type: ignore[misc]


class TestDiffManifestsValidation(unittest.TestCase):
    def test_non_mapping_manifest_raises(self) -> None:
        for bad in (None, [], "manifest", 3):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(TypeError, "before manifest must be a mapping"):
                    diff_manifests(bad, {})  # type: ignore[arg-type]
                with self.assertRaisesRegex(TypeError, "after manifest must be a mapping"):
                    diff_manifests({}, bad)  # type: ignore[arg-type]

    def test_non_string_keys_raise(self) -> None:
        with self.assertRaisesRegex(TypeError, r"before: field names must be strings, got int 1"):
            diff_manifests({1: "x"}, {})  # type: ignore[dict-item]
        with self.assertRaisesRegex(TypeError, r"after\.build: field names must be strings"):
            diff_manifests({}, {"build": {None: 1}})

    def test_empty_keys_raise(self) -> None:
        for key in ("", "   "):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "must be non-empty"):
                diff_manifests({key: 1}, {})

    def test_dotted_keys_raise(self) -> None:
        with self.assertRaisesRegex(ValueError, r"after: field name 'build\.sha' must not contain '\.'"):
            diff_manifests({}, {"build.sha": "abc"})

    def test_unsupported_values_raise(self) -> None:
        for value in (object(), {1, 2}, b"bytes"):
            with self.subTest(value=value), self.assertRaisesRegex(TypeError, r"before\.x: unsupported value type"):
                diff_manifests({"x": value}, {})

    def test_malformed_values_inside_lists_report_index(self) -> None:
        with self.assertRaisesRegex(TypeError, r"after\.artifacts\[1\]: unsupported value type object"):
            diff_manifests({}, {"artifacts": ["wheel", object()]})
        with self.assertRaisesRegex(TypeError, r"after\.items\[0\]: field names must be strings"):
            diff_manifests({}, {"items": [{2: "x"}]})

    def test_non_finite_floats_raise(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, r"before\.f: float values must be finite"):
                diff_manifests({"f": value}, {"f": value})

    def test_validates_unchanged_fields_too(self) -> None:
        shared = object()
        with self.assertRaisesRegex(TypeError, r"before\.x: unsupported value type object"):
            diff_manifests({"x": shared}, {"x": shared})


if __name__ == "__main__":
    unittest.main()
