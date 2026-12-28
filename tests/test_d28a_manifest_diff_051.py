import copy
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28a_manifest_diff_051 import FieldChange, diff_manifests


def summary(changes: list[FieldChange]) -> list[tuple[str, str]]:
    return [(c.dotted_path, c.kind) for c in changes]


class TestDiffManifests(unittest.TestCase):
    def test_added_removed_changed(self) -> None:
        before = {"name": "app", "version": "1.0.0", "channel": "beta"}
        after = {"name": "app", "version": "1.1.0", "commit": "abc123"}
        self.assertEqual(
            diff_manifests(before, after),
            [
                FieldChange(("channel",), "removed", "beta", None),
                FieldChange(("commit",), "added", None, "abc123"),
                FieldChange(("version",), "changed", "1.0.0", "1.1.0"),
            ],
        )

    def test_identical_manifests(self) -> None:
        manifest = {"name": "app", "build": {"id": 7, "tags": ["a", "b"]}}
        self.assertEqual(diff_manifests(manifest, copy.deepcopy(manifest)), [])

    def test_empty_inputs(self) -> None:
        self.assertEqual(diff_manifests({}, {}), [])
        self.assertEqual(diff_manifests({}, {"a": 1}), [FieldChange(("a",), "added", None, 1)])
        self.assertEqual(diff_manifests({"a": 1}, {}), [FieldChange(("a",), "removed", 1, None)])

    def test_nested_mappings_report_leaf_paths(self) -> None:
        before = {"build": {"os": "linux", "arch": "x86_64", "flags": {"lto": True}}}
        after = {"build": {"os": "linux", "arch": "arm64", "flags": {"lto": True, "pgo": False}}}
        self.assertEqual(
            summary(diff_manifests(before, after)),
            [("build.arch", "changed"), ("build.flags.pgo", "added")],
        )

    def test_mapping_replaced_by_scalar_is_changed(self) -> None:
        before = {"artifacts": {"tar": "app.tar"}}
        after = {"artifacts": "app.tar"}
        self.assertEqual(
            diff_manifests(before, after),
            [FieldChange(("artifacts",), "changed", {"tar": "app.tar"}, "app.tar")],
        )

    def test_added_and_removed_subtrees_reported_whole(self) -> None:
        changes = diff_manifests({"old": {"x": 1}}, {"new": {"y": 2}})
        self.assertEqual(
            changes,
            [
                FieldChange(("new",), "added", None, {"y": 2}),
                FieldChange(("old",), "removed", {"x": 1}, None),
            ],
        )

    def test_lists_compared_as_whole_values(self) -> None:
        self.assertEqual(diff_manifests({"tags": ["a", "b"]}, {"tags": ["a", "b"]}), [])
        self.assertEqual(
            diff_manifests({"tags": ["a", "b"]}, {"tags": ["b", "a"]}),
            [FieldChange(("tags",), "changed", ["a", "b"], ["b", "a"])],
        )

    def test_type_changes_are_changes(self) -> None:
        for old, new in ((1, True), (1, 1.0), (0, False), ([1], [True]), ([{"a": 1}], [{"a": 1.0}])):
            with self.subTest(old=old, new=new):
                self.assertEqual(summary(diff_manifests({"v": old}, {"v": new})), [("v", "changed")])

    def test_none_values_are_fields(self) -> None:
        self.assertEqual(
            diff_manifests({}, {"notes": None}),
            [FieldChange(("notes",), "added", None, None)],
        )
        self.assertEqual(
            diff_manifests({"notes": None}, {"notes": ""}),
            [FieldChange(("notes",), "changed", None, "")],
        )

    def test_boundary_values(self) -> None:
        big = 2**63
        self.assertEqual(diff_manifests({"n": big, "s": ""}, {"n": big, "s": ""}), [])
        self.assertEqual(summary(diff_manifests({"n": big}, {"n": big + 1})), [("n", "changed")])
        self.assertEqual(summary(diff_manifests({"f": -0.0}, {"f": 1e308})), [("f", "changed")])

    def test_ordering_is_deterministic(self) -> None:
        before = {"b": 1, "a": {"z": 1, "y": 1}, "a.b": 1}
        after = {"a.b": 2, "c": 1, "a": {"y": 2}}
        expected = [("a", "y"), ("a", "z"), ("a.b",), ("b",), ("c",)]
        forward = diff_manifests(before, after)
        self.assertEqual([c.path for c in forward], expected)
        reordered = diff_manifests(dict(reversed(before.items())), dict(reversed(after.items())))
        self.assertEqual(forward, reordered)

    def test_dotted_path(self) -> None:
        (change,) = diff_manifests({"a": {"b": 1}}, {"a": {"b": 2}})
        self.assertEqual(change.path, ("a", "b"))
        self.assertEqual(change.dotted_path, "a.b")

    def test_inputs_not_modified(self) -> None:
        before = {"a": {"b": [1, 2]}, "c": 1}
        after = {"a": {"b": [1]}, "d": 2}
        snapshot = (copy.deepcopy(before), copy.deepcopy(after))
        diff_manifests(before, after)
        self.assertEqual((before, after), snapshot)

    def test_change_is_frozen(self) -> None:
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

    def test_non_string_key_raises(self) -> None:
        with self.assertRaisesRegex(TypeError, r"before\.build: keys must be strings, got int 1"):
            diff_manifests({"build": {1: "x"}}, {})  # type: ignore[dict-item]

    def test_empty_key_raises(self) -> None:
        for key in ("", "   "):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "non-empty"):
                diff_manifests({}, {key: 1})

    def test_unsupported_value_type_raises(self) -> None:
        for value in ((1, 2), {1, 2}, b"raw", object()):
            with self.subTest(value=value), self.assertRaisesRegex(TypeError, "unsupported value type"):
                diff_manifests({"v": value}, {})

    def test_malformed_nested_value_names_path(self) -> None:
        with self.assertRaisesRegex(TypeError, r"after\.files\[1\]: unsupported value type tuple"):
            diff_manifests({}, {"files": ["a", ("b",)]})

    def test_non_finite_float_raises(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "finite"):
                diff_manifests({"v": value}, {"v": value})

    def test_validates_both_sides_even_when_unrelated(self) -> None:
        with self.assertRaises(TypeError):
            diff_manifests({"ok": 1}, {"other": {"deep": [object()]}})


if __name__ == "__main__":
    unittest.main()
