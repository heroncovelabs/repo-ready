import copy
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28a_manifest_diff_171 import (
    FieldChange,
    ManifestDiffError,
    diff_manifests,
)

BEFORE = {
    "name": "repo-ready",
    "version": "0.4.0",
    "channel": "beta",
    "artifacts": ["wheel", "sdist"],
    "build": {"target": "linux", "python": "3.11"},
}


class TestDiffManifestsHappyPath(unittest.TestCase):
    def test_reports_added_removed_and_changed_fields(self) -> None:
        after = {
            "name": "repo-ready",
            "version": "0.5.0",
            "artifacts": ["wheel", "sdist"],
            "build": {"target": "linux", "python": "3.12", "arch": "x86_64"},
            "license": "MIT",
        }
        self.assertEqual(
            diff_manifests(BEFORE, after),
            [
                FieldChange("build.arch", "added", after="x86_64"),
                FieldChange("build.python", "changed", before="3.11", after="3.12"),
                FieldChange("channel", "removed", before="beta"),
                FieldChange("license", "added", after="MIT"),
                FieldChange("version", "changed", before="0.4.0", after="0.5.0"),
            ],
        )

    def test_identical_manifests_have_no_changes(self) -> None:
        self.assertEqual(diff_manifests(BEFORE, copy.deepcopy(BEFORE)), [])

    def test_list_values_are_compared_whole(self) -> None:
        after = {**BEFORE, "artifacts": ["sdist", "wheel"]}
        self.assertEqual(
            diff_manifests(BEFORE, after),
            [
                FieldChange(
                    "artifacts",
                    "changed",
                    before=["wheel", "sdist"],
                    after=["sdist", "wheel"],
                )
            ],
        )

    def test_mapping_replaced_by_scalar_is_single_change(self) -> None:
        after = {**BEFORE, "build": "prebuilt"}
        self.assertEqual(
            diff_manifests(BEFORE, after),
            [
                FieldChange(
                    "build",
                    "changed",
                    before={"target": "linux", "python": "3.11"},
                    after="prebuilt",
                )
            ],
        )

    def test_added_nested_mapping_is_reported_whole(self) -> None:
        after = {**BEFORE, "signing": {"key_id": "abc"}}
        self.assertEqual(
            diff_manifests(BEFORE, after),
            [FieldChange("signing", "added", after={"key_id": "abc"})],
        )


class TestDiffManifestsEdgeCases(unittest.TestCase):
    def test_empty_manifests(self) -> None:
        self.assertEqual(diff_manifests({}, {}), [])

    def test_empty_before_reports_everything_added(self) -> None:
        self.assertEqual(
            diff_manifests({}, {"b": 1, "a": None}),
            [FieldChange("a", "added"), FieldChange("b", "added", after=1)],
        )

    def test_empty_after_reports_everything_removed(self) -> None:
        self.assertEqual(
            diff_manifests({"b": 1, "a": None}, {}),
            [FieldChange("a", "removed"), FieldChange("b", "removed", before=1)],
        )

    def test_empty_nested_mappings_are_equal(self) -> None:
        self.assertEqual(diff_manifests({"meta": {}}, {"meta": {}}), [])

    def test_none_value_change_is_distinct_from_add(self) -> None:
        self.assertEqual(
            diff_manifests({"notes": None}, {"notes": "hi"}),
            [FieldChange("notes", "changed", before=None, after="hi")],
        )

    def test_strict_comparison_of_bool_int_and_float(self) -> None:
        before = {"a": 1, "b": 1, "c": 0, "d": [1]}
        after = {"a": True, "b": 1.0, "c": False, "d": [True]}
        self.assertEqual(
            [change.path for change in diff_manifests(before, after)],
            ["a", "b", "c", "d"],
        )

    def test_boundary_scalar_values(self) -> None:
        big = 2**63
        before = {"size": big, "ratio": -0.0, "text": ""}
        after = {"size": big + 1, "ratio": 0.0, "text": ""}
        self.assertEqual(
            diff_manifests(before, after),
            [FieldChange("size", "changed", before=big, after=big + 1)],
        )

    def test_ordering_is_independent_of_insertion_order(self) -> None:
        before = {"z": 1, "a": {"y": 1, "b": 1}, "m": 1}
        after = {"m": 2, "a": {"b": 2, "y": 2}, "z": 2}
        reversed_before = dict(reversed(list(before.items())))
        expected = ["a.b", "a.y", "m", "z"]
        self.assertEqual([c.path for c in diff_manifests(before, after)], expected)
        self.assertEqual(
            [c.path for c in diff_manifests(reversed_before, after)], expected
        )

    def test_ordering_sorts_by_path_segment(self) -> None:
        before = {"a": {"b": 1}, "a-b": 1}
        after = {"a": {"b": 2}, "a-b": 2}
        self.assertEqual(
            [c.path for c in diff_manifests(before, after)], ["a.b", "a-b"]
        )

    def test_inputs_are_not_mutated(self) -> None:
        before = copy.deepcopy(BEFORE)
        after = {"name": "other", "build": {"target": "mac"}}
        after_copy = copy.deepcopy(after)
        diff_manifests(before, after)
        self.assertEqual(before, BEFORE)
        self.assertEqual(after, after_copy)

    def test_field_change_is_frozen(self) -> None:
        change = FieldChange("a", "added", after=1)
        with self.assertRaises(FrozenInstanceError):
            change.path = "b"  # type: ignore[misc]


class TestDiffManifestsInvalidInput(unittest.TestCase):
    def assert_rejected(self, before: object, after: object, message: str) -> None:
        with self.assertRaises(ManifestDiffError) as ctx:
            diff_manifests(before, after)  # type: ignore[arg-type]
        self.assertIn(message, str(ctx.exception))

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(ManifestDiffError, ValueError))

    def test_rejects_non_mapping_manifests(self) -> None:
        self.assertRaisesRegex(
            ManifestDiffError,
            "before manifest must be a mapping, got list",
            diff_manifests,
            [],
            {},
        )
        self.assert_rejected({}, None, "after manifest must be a mapping, got NoneType")

    def test_rejects_non_string_keys(self) -> None:
        self.assert_rejected({1: "x"}, {}, "before: keys must be strings, got int 1")

    def test_rejects_empty_keys(self) -> None:
        self.assert_rejected({}, {"build": {"": 1}}, "after.build: keys must be non-empty")

    def test_rejects_dotted_keys(self) -> None:
        self.assert_rejected({"a.b": 1}, {}, "before: key 'a.b' must not contain '.'")

    def test_rejects_unsupported_value_types(self) -> None:
        self.assert_rejected({"tags": {"x"}}, {}, "before.tags: unsupported value type set")
        self.assert_rejected(
            {}, {"files": ["ok", ("t",)]}, "after.files[1]: unsupported value type tuple"
        )

    def test_rejects_non_finite_floats(self) -> None:
        self.assert_rejected(
            {"score": float("nan")}, {}, "before.score: float values must be finite"
        )
        self.assert_rejected(
            {}, {"m": {"x": [float("inf")]}}, "after.m.x[0]: float values must be finite"
        )


if __name__ == "__main__":
    unittest.main()
