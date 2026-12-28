import unittest

from repo_ready.d28a_manifest_diff_181 import FieldChange, ManifestDiffError, diff_manifests


class TestDiffManifests(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(diff_manifests({}, {}), [])

    def test_identical(self) -> None:
        self.assertEqual(diff_manifests({"a": 1}, {"a": 1}), [])

    def test_added_removed_changed_sorted(self) -> None:
        got = diff_manifests({"z": 1, "b": 1, "m": 1}, {"a": 2, "b": 2, "m": 1})
        self.assertEqual(
            got,
            [
                FieldChange("a", "added", None, 2),
                FieldChange("b", "changed", 1, 2),
                FieldChange("z", "removed", 1, None),
            ],
        )

    def test_order_independent(self) -> None:
        a = diff_manifests({"x": 1, "y": 2}, {})
        b = diff_manifests({"y": 2, "x": 1}, {})
        self.assertEqual(a, b)

    def test_bool_vs_int_and_float(self) -> None:
        self.assertEqual(len(diff_manifests({"a": True}, {"a": 1})), 1)
        self.assertEqual(len(diff_manifests({"a": 1}, {"a": 1.0})), 1)

    def test_nested(self) -> None:
        self.assertEqual(len(diff_manifests({"a": {"b": [1]}}, {"a": {"b": [True]}})), 1)
        self.assertEqual(diff_manifests({"a": {"b": [1]}}, {"a": {"b": [1]}}), [])

    def test_no_mutation(self) -> None:
        before = {"a": [1]}
        diff_manifests(before, {"a": [2]})
        self.assertEqual(before, {"a": [1]})

    def test_invalid_inputs(self) -> None:
        for bad in (None, [], "x", 3):
            with self.assertRaises(ManifestDiffError):
                diff_manifests(bad, {})  # type: ignore[arg-type]
            with self.assertRaises(ManifestDiffError):
                diff_manifests({}, bad)  # type: ignore[arg-type]

    def test_invalid_keys(self) -> None:
        for key in (1, None, "", "  "):
            with self.assertRaises(ManifestDiffError):
                diff_manifests({key: 1}, {})  # type: ignore[dict-item]

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            diff_manifests(None, {})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
