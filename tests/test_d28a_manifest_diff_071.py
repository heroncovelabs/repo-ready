import unittest
from collections import OrderedDict
from dataclasses import FrozenInstanceError

from repo_ready.d28a_manifest_diff_071 import FieldChange, diff_manifests

BEFORE = {
    "name": "repo-ready",
    "version": "0.4.0",
    "channel": "beta",
    "artifacts": ["wheel", "sdist"],
    "build": {"sha": "abc123", "reproducible": False},
}


class TestDiffManifests(unittest.TestCase):
    def test_added_removed_and_changed_fields(self) -> None:
        after = {
            "name": "repo-ready",
            "version": "0.5.0",
            "artifacts": ["wheel", "sdist"],
            "build": {"sha": "def456", "reproducible": False, "runner": "linux"},
            "notes": None,
        }
        self.assertEqual(
            diff_manifests(BEFORE, after),
            [
                FieldChange("build.runner", "added", None, "linux"),
                FieldChange("build.sha", "changed", "abc123", "def456"),
                FieldChange("channel", "removed", "beta", None),
                FieldChange("notes", "added", None, None),
                FieldChange("version", "changed", "0.4.0", "0.5.0"),
            ],
        )

    def test_identical_manifests_have_no_changes(self) -> None:
        self.assertEqual(diff_manifests(BEFORE, dict(BEFORE)), [])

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

    def test_order_independent_of_key_insertion_order(self) -> None:
        before = OrderedDict([("z", 1), ("a", {"y": 1, "b": 1})])
        after = OrderedDict([("a", {"b": 2, "y": 2}), ("z", 2)])
        reversed_before = OrderedDict(reversed(list(before.items())))
        expected = ["a.b", "a.y", "z"]
        self.assertEqual([c.path for c in diff_manifests(before, after)], expected)
        self.assertEqual([c.path for c in diff_manifests(reversed_before, after)], expected)

    def test_sorts_by_path_segments(self) -> None:
        changes = diff_manifests({}, {"a-b": 1, "a": {"c": 1}, "ab": 1})
        self.assertEqual([c.path for c in changes], ["a.c", "a-b", "ab"])

    def test_strict_type_comparison(self) -> None:
        changes = diff_manifests(
            {"count": 1, "flag": True, "ratio": 1, "tags": [1]},
            {"count": 1.0, "flag": 1, "ratio": 1, "tags": [True]},
        )
        self.assertEqual(
            changes,
            [
                FieldChange("count", "changed", 1, 1.0),
                FieldChange("flag", "changed", True, 1),
                FieldChange("tags", "changed", [1], [True]),
            ],
        )

    def test_lists_are_compared_as_whole_values(self) -> None:
        self.assertEqual(
            diff_manifests({"files": ["a", "b"]}, {"files": ["b", "a"]}),
            [FieldChange("files", "changed", ["a", "b"], ["b", "a"])],
        )
        self.assertEqual(diff_manifests({"files": [{"x": 1}]}, {"files": [{"x": 1}]}), [])

    def test_mapping_replaced_by_scalar(self) -> None:
        self.assertEqual(
            diff_manifests({"build": {"sha": "abc"}}, {"build": "abc"}),
            [
                FieldChange("build", "added", None, "abc"),
                FieldChange("build.sha", "removed", "abc", None),
            ],
        )

    def test_empty_nested_mapping_is_a_value(self) -> None:
        self.assertEqual(
            diff_manifests({"extra": {}}, {}),
            [FieldChange("extra", "removed", {}, None)],
        )
        self.assertEqual(diff_manifests({"extra": {}}, {"extra": {}}), [])

    def test_boundary_values(self) -> None:
        big = 2**63
        self.assertEqual(
            diff_manifests({"size": 0, "label": ""}, {"size": big, "label": " "}),
            [
                FieldChange("label", "changed", "", " "),
                FieldChange("size", "changed", 0, big),
            ],
        )
        self.assertEqual(
            diff_manifests({"value": None}, {"value": 0}),
            [FieldChange("value", "changed", None, 0)],
        )

    def test_inputs_are_not_mutated(self) -> None:
        before = {"build": {"sha": "abc"}, "files": ["a"]}
        after = {"build": {"sha": "def"}}
        diff_manifests(before, after)
        self.assertEqual(before, {"build": {"sha": "abc"}, "files": ["a"]})
        self.assertEqual(after, {"build": {"sha": "def"}})

    def test_change_is_frozen(self) -> None:
        (change,) = diff_manifests({}, {"a": 1})
        with self.assertRaises(FrozenInstanceError):
            change.kind = "removed"  # type: ignore[misc]


class TestInvalidInput(unittest.TestCase):
    def test_non_mapping_manifest_raises(self) -> None:
        for bad in (None, [], "manifest", 3):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(TypeError, "before manifest must be a mapping"):
                    diff_manifests(bad, {})  # type: ignore[arg-type]
                with self.assertRaisesRegex(TypeError, "after manifest must be a mapping"):
                    diff_manifests({}, bad)  # type: ignore[arg-type]

    def test_non_string_key_raises(self) -> None:
        with self.assertRaisesRegex(TypeError, "key under <root> must be a string, got int"):
            diff_manifests({1: "x"}, {})  # type: ignore[dict-item]
        with self.assertRaisesRegex(TypeError, "after manifest key under build must be a string"):
            diff_manifests({}, {"build": {None: "x"}})

    def test_invalid_key_raises(self) -> None:
        for key in ("", "a.b"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "must be non-empty"):
                diff_manifests({key: 1}, {})

    def test_unsupported_value_type_raises(self) -> None:
        for value in ((1, 2), {1, 2}, b"bytes", object()):
            with self.subTest(value=value):
                with self.assertRaisesRegex(TypeError, "field files has unsupported type"):
                    diff_manifests({"files": value}, {})

    def test_nested_unsupported_values_raise(self) -> None:
        with self.assertRaisesRegex(TypeError, r"field files\[1\] has unsupported type tuple"):
            diff_manifests({}, {"files": ["a", ()]})
        with self.assertRaisesRegex(TypeError, r"field files\[0\] key must be a string"):
            diff_manifests({}, {"files": [{2: "a"}]})
        with self.assertRaisesRegex(TypeError, r"field files\[0\]\.x has unsupported type set"):
            diff_manifests({}, {"files": [{"x": set()}]})

    def test_non_finite_float_raises(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "finite number"):
                diff_manifests({"score": value}, {"score": value})

    def test_validates_both_manifests_even_when_one_is_empty(self) -> None:
        with self.assertRaisesRegex(TypeError, "after manifest field x"):
            diff_manifests({}, {"x": object()})


if __name__ == "__main__":
    unittest.main()
