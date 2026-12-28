import dataclasses
import unittest

from repo_ready.d28d_tar_manifest_134 import (
    ManifestEntry,
    ManifestError,
    ManifestIssue,
    ManifestReport,
    normalize_member_path,
    validate_manifest,
)


def codes(report: ManifestReport) -> list[tuple[int, str]]:
    return [(issue.index, issue.code) for issue in report.issues]


class TestNormalizeMemberPath(unittest.TestCase):
    def test_collapses_dots_and_separators(self) -> None:
        self.assertEqual(normalize_member_path("./a//b/./c/"), "a/b/c")

    def test_converts_backslashes(self) -> None:
        self.assertEqual(normalize_member_path("a\\b\\c"), "a/b/c")

    def test_keeps_parent_components_and_leading_slash(self) -> None:
        self.assertEqual(normalize_member_path("/a/../b"), "/a/../b")

    def test_root_only_paths_become_empty(self) -> None:
        self.assertEqual(normalize_member_path("./"), "")


class TestHappyPath(unittest.TestCase):
    def test_empty_manifest_is_ok(self) -> None:
        report = validate_manifest([])
        self.assertEqual(report, ManifestReport(entries=(), issues=(), total_size=0))
        self.assertTrue(report.ok)

    def test_clean_manifest(self) -> None:
        report = validate_manifest(
            [
                ManifestEntry("pkg", kind="dir"),
                ManifestEntry("pkg/a.txt", 10),
                {"path": "pkg/b.txt", "size": 5},
            ]
        )
        self.assertTrue(report.ok)
        self.assertEqual(report.total_size, 15)
        self.assertEqual(report.entries[2], ManifestEntry("pkg/b.txt", 5))

    def test_accepts_generator(self) -> None:
        report = validate_manifest(ManifestEntry(f"f{i}", 1) for i in range(3))
        self.assertEqual(report.total_size, 3)
        self.assertTrue(report.ok)

    def test_dataclasses_are_frozen(self) -> None:
        issue = ManifestIssue(0, "a", "duplicate", "x")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            issue.path = "b"  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            ManifestEntry("a").size = 1  # type: ignore[misc]


class TestTraversal(unittest.TestCase):
    def test_absolute_paths(self) -> None:
        report = validate_manifest(
            [{"path": "/etc/passwd"}, {"path": "C:/boot.ini"}, {"path": "\\\\server\\share"}]
        )
        self.assertEqual(
            codes(report),
            [(0, "absolute_path"), (1, "absolute_path"), (2, "absolute_path")],
        )

    def test_parent_components(self) -> None:
        report = validate_manifest(
            [{"path": "../x"}, {"path": "a/../../x"}, {"path": "a\\..\\b"}]
        )
        self.assertEqual(
            codes(report),
            [(0, "path_traversal"), (1, "path_traversal"), (2, "path_traversal")],
        )

    def test_dotdot_inside_name_is_fine(self) -> None:
        self.assertTrue(validate_manifest([{"path": "a/..b/c.."}]).ok)

    def test_issue_keeps_original_path(self) -> None:
        report = validate_manifest([{"path": "./../x"}])
        self.assertEqual(report.issues[0].path, "./../x")


class TestSymlinks(unittest.TestCase):
    def test_rejected_by_default(self) -> None:
        report = validate_manifest(
            [ManifestEntry("link", kind="symlink", link_target="target")]
        )
        self.assertEqual(codes(report), [(0, "symlink")])

    def test_allowed_inside_root(self) -> None:
        report = validate_manifest(
            [
                ManifestEntry("a/b/link", kind="symlink", link_target="../c"),
                ManifestEntry("a/link", kind="symlink", link_target="../top"),
                ManifestEntry("link", kind="symlink", link_target="./x"),
            ],
            allow_symlinks=True,
        )
        self.assertTrue(report.ok)

    def test_escaping_targets(self) -> None:
        report = validate_manifest(
            [
                ManifestEntry("a/link", kind="symlink", link_target="../../x"),
                ManifestEntry("link", kind="symlink", link_target="/etc/passwd"),
                ManifestEntry("b/link", kind="symlink", link_target="..\\..\\x"),
            ],
            allow_symlinks=True,
        )
        self.assertEqual(
            codes(report),
            [(0, "link_escape"), (1, "link_escape"), (2, "link_escape")],
        )


class TestSizeBudgets(unittest.TestCase):
    def test_member_limit_is_inclusive(self) -> None:
        report = validate_manifest(
            [ManifestEntry("a", 10), ManifestEntry("b", 11)], max_member_size=10
        )
        self.assertEqual(codes(report), [(1, "member_too_large")])
        self.assertEqual(report.issues[0].message, "member size 11 exceeds limit 10")

    def test_total_budget_is_inclusive(self) -> None:
        entries = [ManifestEntry("a", 4), ManifestEntry("b", 6)]
        self.assertTrue(validate_manifest(entries, max_total_size=10).ok)

    def test_total_budget_reported_once_on_crossing_member(self) -> None:
        entries = [ManifestEntry(name, 4) for name in "abcd"]
        report = validate_manifest(entries, max_total_size=7)
        self.assertEqual(codes(report), [(1, "total_budget_exceeded")])
        self.assertEqual(report.total_size, 16)

    def test_zero_budgets(self) -> None:
        report = validate_manifest(
            [ManifestEntry("d", kind="dir"), ManifestEntry("f", 1)],
            max_member_size=0,
            max_total_size=0,
        )
        self.assertEqual(
            codes(report), [(1, "member_too_large"), (1, "total_budget_exceeded")]
        )


class TestDuplicates(unittest.TestCase):
    def test_duplicates_after_normalisation(self) -> None:
        report = validate_manifest(
            [{"path": "a/b"}, {"path": "./a//b"}, {"path": "a/b/"}, {"path": "a\\b"}]
        )
        self.assertEqual(
            codes(report), [(1, "duplicate"), (2, "duplicate"), (3, "duplicate")]
        )
        self.assertEqual(report.issues[0].message, "duplicates member at index 0")

    def test_case_sensitive(self) -> None:
        self.assertTrue(validate_manifest([{"path": "A"}, {"path": "a"}]).ok)


class TestOrdering(unittest.TestCase):
    def test_issues_follow_input_order_and_are_repeatable(self) -> None:
        records = [
            {"path": "z", "size": 50},
            {"path": "../a"},
            {"path": "z"},
            {"path": "l", "kind": "symlink", "link_target": "x"},
        ]
        first = validate_manifest(records, max_member_size=10)
        second = validate_manifest(list(records), max_member_size=10)
        self.assertEqual(first, second)
        self.assertEqual(
            codes(first),
            [(0, "member_too_large"), (1, "path_traversal"), (2, "duplicate"), (3, "symlink")],
        )

    def test_multiple_issues_on_one_member(self) -> None:
        report = validate_manifest(
            [{"path": "/x", "size": 3}, {"path": "/x", "size": 3}],
            max_member_size=2,
            max_total_size=5,
        )
        self.assertEqual(
            codes(report),
            [
                (0, "absolute_path"),
                (0, "member_too_large"),
                (1, "absolute_path"),
                (1, "member_too_large"),
                (1, "total_budget_exceeded"),
                (1, "duplicate"),
            ],
        )


class TestInvalidInput(unittest.TestCase):
    def assert_rejected(self, record: object, fragment: str) -> None:
        with self.assertRaises(ManifestError) as caught:
            validate_manifest([{"path": "ok"}, record])  # type: ignore[list-item]
        self.assertIn("record 1", str(caught.exception))
        self.assertIn(fragment, str(caught.exception))

    def test_malformed_records(self) -> None:
        cases = [
            ("a/b", "expected ManifestEntry or mapping"),
            (None, "expected ManifestEntry or mapping"),
            ({}, "missing 'path'"),
            ({"path": "a", "mode": 1}, "unknown keys ['mode']"),
            ({"path": ""}, "non-empty string"),
            ({"path": 5}, "non-empty string"),
            ({"path": "a\x00b"}, "NUL"),
            ({"path": "./"}, "archive root"),
            ({"path": "a", "size": -1}, "non-negative"),
            ({"path": "a", "size": 1.5}, "size must be an int"),
            ({"path": "a", "size": True}, "size must be an int"),
            ({"path": "a", "kind": "fifo"}, "unknown kind"),
            ({"path": "a", "kind": "dir", "size": 1}, "size 0"),
            ({"path": "a", "kind": "symlink"}, "link_target"),
            ({"path": "a", "kind": "symlink", "link_target": ""}, "link_target"),
            ({"path": "a", "link_target": "b"}, "only valid for symlinks"),
        ]
        for record, fragment in cases:
            with self.subTest(record=record):
                self.assert_rejected(record, fragment)

    def test_invalid_records_container(self) -> None:
        for records in ("abc", b"abc", {"path": "a"}):
            with self.subTest(records=records):
                with self.assertRaises(ManifestError):
                    validate_manifest(records)  # type: ignore[arg-type]

    def test_invalid_options(self) -> None:
        cases = [
            {"max_member_size": -1},
            {"max_member_size": 1.0},
            {"max_total_size": True},
            {"max_total_size": -5},
            {"allow_symlinks": 1},
        ]
        for options in cases:
            with self.subTest(options=options):
                with self.assertRaises(ManifestError):
                    validate_manifest([], **options)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(ManifestError, ValueError))


if __name__ == "__main__":
    unittest.main()
