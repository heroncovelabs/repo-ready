import copy
import dataclasses
import unittest

from repo_ready.d28a_manifest_diff_161 import FieldChange, diff_manifests

BEFORE = {
    "name": "repo-ready",
    "version": "1.2.0",
    "channel": "beta",
    "build": {"os": "linux", "arch": "x86_64", "flags": ["-O2"]},
    "checksum": None,
}
AFTER = {
    "name": "repo-ready",
    "version": "1.3.0",
    "build": {"os": "linux", "arch": "arm64", "flags": ["-O2"], "cc": "clang"},
    "checksum": None,
    "signed": True,
}


class TestFieldChange(unittest.TestCase):
    def test_is_frozen(self) -> None:
        change = FieldChange("a", "added", None, 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            change.kind = "removed"  # type: ignore[misc]


class TestDiffManifests(unittest.TestCase):
    def test_reports_added_removed_and_changed_fields(self) -> None:
        self.assertEqual(
            diff_manifests(BEFORE, AFTER),
            [
                FieldChange("build.arch", "changed", "x86_64", "arm64"),
                FieldChange("build.cc", "added", None, "clang"),
                FieldChange("channel", "removed", "beta", None),
                FieldChange("signed", "added", None, True),
                FieldChange("version", "changed", "1.2.0", "1.3.0"),
            ],
        )

    def test_identical_and_empty_manifests(self) -> None:
        self.assertEqual(diff_manifests({}, {}), [])
        self.assertEqual(diff_manifests(BEFORE, copy.deepcopy(BEFORE)), [])
        self.assertEqual(diff_manifests({}, {"a": 1}), [FieldChange("a", "added", None, 1)])
        self.assertEqual(diff_manifests({"a": 1}, {}), [FieldChange("a", "removed", 1, None)])

    def test_none_values_are_distinguished_by_kind(self) -> None:
        self.assertEqual(
            diff_manifests({"gone": None}, {"new": None}),
            [
                FieldChange("gone", "removed", None, None),
                FieldChange("new", "added", None, None),
            ],
        )
        self.assertEqual(
            diff_manifests({"a": None}, {"a": 0}), [FieldChange("a", "changed", None, 0)]
        )

    def test_values_are_compared_strictly_by_type(self) -> None:
        cases = [(1, True), (0, False), (1, 1.0), ("1", 1), ([], {}), ([1], [True])]
        for old, new in cases:
            with self.subTest(old=old, new=new):
                self.assertEqual(
                    diff_manifests({"v": old}, {"v": new}),
                    [FieldChange("v", "changed", old, new)],
                )

    def test_lists_and_tuples_with_equal_items_are_equal(self) -> None:
        self.assertEqual(diff_manifests({"v": [1, "a"]}, {"v": (1, "a")}), [])
        self.assertEqual(
            diff_manifests({"v": [1, 2]}, {"v": [2, 1]}),
            [FieldChange("v", "changed", [1, 2], [2, 1])],
        )

    def test_lists_are_compared_as_whole_values(self) -> None:
        before = {"files": [{"name": "a", "size": 1}]}
        after = {"files": [{"name": "a", "size": 2}]}
        self.assertEqual(
            diff_manifests(before, after),
            [FieldChange("files", "changed", before["files"], after["files"])],
        )
        self.assertEqual(diff_manifests(before, copy.deepcopy(before)), [])

    def test_boundary_values(self) -> None:
        big = 2**64
        self.assertEqual(
            diff_manifests(
                {"n": big, "s": "", "f": -0.0, "e": 1e308},
                {"n": big + 1, "s": "", "f": 0.0, "e": 1e308},
            ),
            [FieldChange("n", "changed", big, big + 1)],
        )

    def test_empty_nested_mapping_is_a_value(self) -> None:
        self.assertEqual(
            diff_manifests({}, {"extra": {}}), [FieldChange("extra", "added", None, {})]
        )
        self.assertEqual(
            diff_manifests({"extra": {}}, {"extra": {"k": 1}}),
            [
                FieldChange("extra", "removed", {}, None),
                FieldChange("extra.k", "added", None, 1),
            ],
        )

    def test_mapping_replaced_by_scalar(self) -> None:
        self.assertEqual(
            diff_manifests({"build": {"os": "linux"}}, {"build": "linux"}),
            [
                FieldChange("build", "added", None, "linux"),
                FieldChange("build.os", "removed", "linux", None),
            ],
        )

    def test_deeply_nested_paths(self) -> None:
        self.assertEqual(
            diff_manifests({"a": {"b": {"c": {"d": 1}}}}, {"a": {"b": {"c": {"d": 2}}}}),
            [FieldChange("a.b.c.d", "changed", 1, 2)],
        )

    def test_output_is_sorted_by_path_segments(self) -> None:
        before = {"z": 1, "a": {"b": 1}, "a-b": 1}
        after = {"a-b": 2, "a": {"b": 2}, "z": 2, "m": 0}
        changes = diff_manifests(before, after)
        self.assertEqual([c.path for c in changes], ["a.b", "a-b", "m", "z"])
        reordered = dict(reversed(list(after.items())))
        self.assertEqual(diff_manifests(dict(reversed(list(before.items()))), reordered), changes)
        self.assertEqual(diff_manifests(before, after), changes)

    def test_inputs_are_not_mutated(self) -> None:
        before = copy.deepcopy(BEFORE)
        after = copy.deepcopy(AFTER)
        diff_manifests(before, after)
        self.assertEqual(before, BEFORE)
        self.assertEqual(after, AFTER)


class TestInvalidInput(unittest.TestCase):
    def test_non_mapping_manifest(self) -> None:
        with self.assertRaisesRegex(TypeError, "before manifest must be a mapping, got list"):
            diff_manifests([], {})  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "after manifest must be a mapping, got NoneType"):
            diff_manifests({}, None)  # type: ignore[arg-type]

    def test_non_string_key(self) -> None:
        with self.assertRaisesRegex(TypeError, "keys must be strings, got int 1"):
            diff_manifests({1: "x"}, {})  # type: ignore[dict-item]
        with self.assertRaisesRegex(TypeError, "after manifest at 'build': keys must be strings"):
            diff_manifests({}, {"build": {None: 1}})

    def test_empty_key(self) -> None:
        with self.assertRaisesRegex(ValueError, "keys must be non-empty"):
            diff_manifests({"": 1}, {})

    def test_key_containing_separator(self) -> None:
        with self.assertRaisesRegex(ValueError, "key 'a.b' must not contain '.'"):
            diff_manifests({}, {"a.b": 1})

    def test_non_finite_floats(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "at 'x': floats must be finite"):
                    diff_manifests({"x": value}, {})

    def test_unsupported_value_types(self) -> None:
        for value in ({1, 2}, b"bytes", object()):
            with self.subTest(value=value):
                with self.assertRaisesRegex(TypeError, "at 'x': unsupported value type"):
                    diff_manifests({}, {"x": value})

    def test_malformed_values_nested_in_lists(self) -> None:
        with self.assertRaisesRegex(TypeError, r"at 'files\[1\]': unsupported value type set"):
            diff_manifests({"files": ["a", set()]}, {})
        with self.assertRaisesRegex(ValueError, r"at 'files\[0\].size': floats must be finite"):
            diff_manifests({}, {"files": [{"size": float("nan")}]})
        with self.assertRaisesRegex(TypeError, r"at 'files\[0\]': keys must be strings"):
            diff_manifests({}, {"files": [{2: "x"}]})


if __name__ == "__main__":
    unittest.main()
