import copy
import unittest
from collections import OrderedDict
from dataclasses import FrozenInstanceError

from repo_ready.d28a_manifest_diff_151 import FieldChange, diff_manifests


class TestDiffManifests(unittest.TestCase):
    def test_reports_added_removed_and_changed(self) -> None:
        before = {"name": "app", "version": "1.0.0", "channel": "beta"}
        after = {"name": "app", "version": "1.1.0", "notes": "fixes"}
        self.assertEqual(
            diff_manifests(before, after),
            [
                FieldChange(("channel",), "removed", "beta", None),
                FieldChange(("notes",), "added", None, "fixes"),
                FieldChange(("version",), "changed", "1.0.0", "1.1.0"),
            ],
        )

    def test_identical_manifests_have_no_changes(self) -> None:
        manifest = {"name": "app", "tags": ["a", "b"], "build": {"os": "linux", "arch": None}}
        self.assertEqual(diff_manifests(manifest, copy.deepcopy(manifest)), [])

    def test_empty_inputs(self) -> None:
        self.assertEqual(diff_manifests({}, {}), [])
        self.assertEqual(diff_manifests({}, {"a": 1}), [FieldChange(("a",), "added", None, 1)])
        self.assertEqual(diff_manifests({"a": 1}, {}), [FieldChange(("a",), "removed", 1, None)])

    def test_nested_mappings_are_diffed_by_field(self) -> None:
        before = {"build": {"os": "linux", "flags": {"debug": True}}, "name": "app"}
        after = {"build": {"os": "darwin", "flags": {"debug": True, "lto": False}}, "name": "app"}
        changes = diff_manifests(before, after)
        self.assertEqual(
            changes,
            [
                FieldChange(("build", "flags", "lto"), "added", None, False),
                FieldChange(("build", "os"), "changed", "linux", "darwin"),
            ],
        )
        self.assertEqual([c.dotted_path for c in changes], ["build.flags.lto", "build.os"])

    def test_nested_mapping_on_one_side_is_reported_whole(self) -> None:
        self.assertEqual(
            diff_manifests({}, {"build": {"os": "linux"}}),
            [FieldChange(("build",), "added", None, {"os": "linux"})],
        )
        self.assertEqual(
            diff_manifests({"build": {"os": "linux"}}, {"build": "linux"}),
            [FieldChange(("build",), "changed", {"os": "linux"}, "linux")],
        )

    def test_empty_nested_mappings(self) -> None:
        self.assertEqual(diff_manifests({"meta": {}}, {"meta": {}}), [])
        self.assertEqual(
            diff_manifests({"meta": {}}, {"meta": {"k": "v"}}),
            [FieldChange(("meta", "k"), "added", None, "v")],
        )

    def test_lists_compared_as_whole_values(self) -> None:
        self.assertEqual(
            diff_manifests({"tags": ["a", "b"]}, {"tags": ["b", "a"]}),
            [FieldChange(("tags",), "changed", ["a", "b"], ["b", "a"])],
        )
        self.assertEqual(diff_manifests({"tags": [{"x": 1}]}, {"tags": [{"x": 1}]}), [])
        self.assertEqual(len(diff_manifests({"tags": [{"x": 1}]}, {"tags": [{"x": True}]})), 1)

    def test_strict_type_comparison(self) -> None:
        for old, new in ((1, True), (0, False), (1, 1.0), ("1", 1), (None, ""), (0, None)):
            with self.subTest(old=old, new=new):
                self.assertEqual(
                    diff_manifests({"v": old}, {"v": new}),
                    [FieldChange(("v",), "changed", old, new)],
                )

    def test_none_values_are_fields(self) -> None:
        self.assertEqual(
            diff_manifests({}, {"sig": None}),
            [FieldChange(("sig",), "added", None, None)],
        )
        self.assertEqual(diff_manifests({"sig": None}, {"sig": None}), [])

    def test_boundary_values(self) -> None:
        big = 2**63
        before = {"size": big, "ratio": -0.0, "label": ""}
        after = {"size": big + 1, "ratio": 0.0, "label": ""}
        self.assertEqual(
            diff_manifests(before, after),
            [FieldChange(("size",), "changed", big, big + 1)],
        )

    def test_order_independent_of_insertion_order(self) -> None:
        before = {"b": 1, "a": {"y": 1, "x": 1}, "c": 1}
        after = {"d": 1, "a": {"x": 2, "y": 2}, "b": 2}
        reordered_before = OrderedDict(reversed(list(before.items())))
        reordered_after = OrderedDict(reversed(list(after.items())))
        forward = diff_manifests(before, after)
        self.assertEqual(forward, diff_manifests(reordered_before, reordered_after))
        self.assertEqual(
            [(c.dotted_path, c.kind) for c in forward],
            [("a.x", "changed"), ("a.y", "changed"), ("b", "changed"), ("c", "removed"), ("d", "added")],
        )

    def test_paths_sort_by_segment_not_joined_string(self) -> None:
        before = {"a": {"b": 1}, "a-b": 1}
        after = {"a": {"b": 2}, "a-b": 2}
        self.assertEqual([c.path for c in diff_manifests(before, after)], [("a", "b"), ("a-b",)])

    def test_inputs_are_not_modified(self) -> None:
        before = {"build": {"os": "linux"}, "tags": ["a"]}
        after = {"build": {"os": "darwin"}, "tags": ["a", "b"]}
        snapshot = copy.deepcopy((before, after))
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

    def test_invalid_keys_raise(self) -> None:
        for bad in ({1: "x"}, {"": "x"}, {"  ": "x"}, {None: "x"}):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "invalid key"):
                diff_manifests(bad, {})  # type: ignore[arg-type]

    def test_invalid_nested_key_names_path(self) -> None:
        with self.assertRaisesRegex(ValueError, r"after manifest has invalid key 7 at build\.flags"):
            diff_manifests({}, {"build": {"flags": {7: True}}})

    def test_unsupported_values_raise(self) -> None:
        for bad in ({1, 2}, (1, 2), b"bytes", object()):
            with self.subTest(bad=bad), self.assertRaisesRegex(TypeError, "unsupported"):
                diff_manifests({"v": bad}, {})

    def test_unsupported_value_inside_list_names_index(self) -> None:
        with self.assertRaisesRegex(TypeError, r"before manifest has unsupported set value at tags\.\[1\]"):
            diff_manifests({"tags": ["a", {"b"}]}, {})

    def test_non_finite_floats_raise(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "non-finite float"):
                diff_manifests({}, {"ratio": bad})

    def test_malformed_unchanged_field_still_raises(self) -> None:
        manifest = {"ok": 1, "bad": {"x": object()}}
        with self.assertRaises(TypeError):
            diff_manifests(manifest, manifest)


if __name__ == "__main__":
    unittest.main()
