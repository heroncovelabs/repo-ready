import unittest

from repo_ready.d28d_tar_manifest_164 import (
    ManifestEntry,
    ManifestPolicy,
    ManifestReport,
    TarManifestError,
    Violation,
    normalize_path,
    parse_entry,
    path_problem,
    validate_manifest,
)


def codes(report: ManifestReport) -> list[tuple[str, str]]:
    return [(violation.path, violation.code) for violation in report.violations]


class NormalizePathTests(unittest.TestCase):
    def test_collapses_dot_and_repeated_slashes(self) -> None:
        self.assertEqual(normalize_path("./a//b/./c/"), "a/b/c")

    def test_keeps_parent_components_and_leading_slash(self) -> None:
        self.assertEqual(normalize_path("a/../b"), "a/../b")
        self.assertEqual(normalize_path("//etc/passwd"), "/etc/passwd")

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TarManifestError):
            normalize_path(b"a")  # type: ignore[arg-type]


class PathProblemTests(unittest.TestCase):
    def test_safe_paths(self) -> None:
        for path in ("a", "a/b.txt", "dir/..hidden", "a/b..c"):
            self.assertIsNone(path_problem(path), path)

    def test_unsafe_paths(self) -> None:
        cases = {
            "/etc/passwd": "is absolute",
            "../x": "contains a '..' component",
            "a/../../x": "contains a '..' component",
            "C:/Windows": "has a drive letter",
            "a\\b": "contains a backslash",
            "a\x00b": "contains a NUL byte",
        }
        for path, expected in cases.items():
            self.assertEqual(path_problem(path), expected, path)


class ParseEntryTests(unittest.TestCase):
    def test_defaults_to_file(self) -> None:
        self.assertEqual(parse_entry({"path": "./a.txt", "size": 3}), ManifestEntry("a.txt", 3))

    def test_link_kinds(self) -> None:
        entry = parse_entry({"path": "l", "size": 0, "kind": "symlink", "target": "a"})
        self.assertEqual(entry, ManifestEntry("l", 0, "symlink", "a"))

    def test_malformed_records(self) -> None:
        bad_records = [
            "a.txt",
            {"path": "a"},
            {"size": 1},
            {"path": "a", "size": 1, "mode": 0o644},
            {"path": 5, "size": 1},
            {"path": "", "size": 1},
            {"path": "./", "size": 1},
            {"path": "a", "size": -1},
            {"path": "a", "size": 1.5},
            {"path": "a", "size": True},
            {"path": "a", "size": 0, "kind": "fifo"},
            {"path": "d", "size": 4, "kind": "dir"},
            {"path": "l", "size": 0, "kind": "symlink"},
            {"path": "l", "size": 0, "kind": "hardlink", "target": ""},
            {"path": "a", "size": 0, "target": "b"},
        ]
        for record in bad_records:
            with self.subTest(record=record), self.assertRaises(TarManifestError):
                parse_entry(record)  # type: ignore[arg-type]


class PolicyTests(unittest.TestCase):
    def test_rejects_invalid_budgets(self) -> None:
        for kwargs in (
            {"max_member_bytes": -1},
            {"max_total_bytes": 1.0},
            {"max_members": True},
            {"allow_symlinks": 1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(TarManifestError):
                ManifestPolicy(**kwargs)  # type: ignore[arg-type]

    def test_zero_budgets_are_valid(self) -> None:
        policy = ManifestPolicy(max_member_bytes=0, max_total_bytes=0, max_members=0)
        self.assertTrue(validate_manifest([], policy).ok)


class ValidateManifestTests(unittest.TestCase):
    def test_empty_input(self) -> None:
        report = validate_manifest([])
        self.assertEqual(report, ManifestReport(entries=(), violations=(), total_bytes=0))
        self.assertTrue(report.ok)

    def test_happy_path_is_sorted(self) -> None:
        report = validate_manifest(
            [
                {"path": "pkg/b.py", "size": 20},
                {"path": "pkg/", "size": 0, "kind": "dir"},
                {"path": "pkg/a.py", "size": 10},
                {"path": "pkg/link", "size": 0, "kind": "hardlink", "target": "pkg/a.py"},
            ]
        )
        self.assertTrue(report.ok)
        self.assertEqual(report.total_bytes, 30)
        self.assertEqual([entry.path for entry in report.entries], ["pkg", "pkg/a.py", "pkg/b.py", "pkg/link"])

    def test_accepts_generator(self) -> None:
        report = validate_manifest({"path": f"f{i}", "size": i} for i in range(3))
        self.assertEqual(report.total_bytes, 3)

    def test_traversal(self) -> None:
        report = validate_manifest(
            [
                {"path": "../evil", "size": 1},
                {"path": "/abs", "size": 1},
                {"path": "ok", "size": 1},
            ]
        )
        self.assertEqual(codes(report), [("../evil", "traversal"), ("/abs", "traversal")])
        self.assertFalse(report.ok)

    def test_duplicates_after_normalisation(self) -> None:
        report = validate_manifest(
            [
                {"path": "a/b", "size": 1},
                {"path": "./a//b", "size": 1},
                {"path": "a/b/", "size": 1},
            ]
        )
        self.assertEqual(report.violations, (Violation("a/b", "duplicate", "path appears more than once"),))

    def test_symlinks_rejected_by_default(self) -> None:
        report = validate_manifest([{"path": "l", "size": 0, "kind": "symlink", "target": "a"}])
        self.assertEqual(codes(report), [("l", "symlink")])

    def test_symlinks_allowed_inside_root(self) -> None:
        policy = ManifestPolicy(allow_symlinks=True)
        report = validate_manifest(
            [{"path": "a/b/l", "size": 0, "kind": "symlink", "target": "../c"}], policy
        )
        self.assertTrue(report.ok)

    def test_symlink_escapes(self) -> None:
        policy = ManifestPolicy(allow_symlinks=True)
        report = validate_manifest(
            [
                {"path": "a/l1", "size": 0, "kind": "symlink", "target": "../../x"},
                {"path": "l2", "size": 0, "kind": "symlink", "target": "/etc/passwd"},
                {"path": "l3", "size": 0, "kind": "symlink", "target": ".."},
                {"path": "l4", "size": 0, "kind": "symlink", "target": "a\\b"},
            ],
            policy,
        )
        self.assertEqual(
            codes(report),
            [("a/l1", "link_escape"), ("l2", "link_escape"), ("l3", "link_escape"), ("l4", "link_escape")],
        )

    def test_hardlink_escape(self) -> None:
        report = validate_manifest([{"path": "h", "size": 0, "kind": "hardlink", "target": "../x"}])
        self.assertEqual(codes(report), [("h", "link_escape")])

    def test_member_budget_boundary(self) -> None:
        policy = ManifestPolicy(max_member_bytes=10)
        self.assertTrue(validate_manifest([{"path": "a", "size": 10}], policy).ok)
        report = validate_manifest([{"path": "a", "size": 11}], policy)
        self.assertEqual(
            report.violations, (Violation("a", "member_too_large", "11 bytes exceeds limit of 10"),)
        )

    def test_total_budget_boundary(self) -> None:
        policy = ManifestPolicy(max_total_bytes=10)
        records = [{"path": "a", "size": 5}, {"path": "b", "size": 5}]
        self.assertTrue(validate_manifest(records, policy).ok)
        report = validate_manifest(records + [{"path": "c", "size": 1}], policy)
        self.assertEqual(report.violations, (Violation("", "total_too_large", "11 bytes exceeds limit of 10"),))

    def test_member_count_boundary(self) -> None:
        policy = ManifestPolicy(max_members=2)
        records = [{"path": "a", "size": 0}, {"path": "b", "size": 0}]
        self.assertTrue(validate_manifest(records, policy).ok)
        report = validate_manifest(records + [{"path": "c", "size": 0}], policy)
        self.assertEqual(codes(report), [("", "too_many_members")])

    def test_order_independent(self) -> None:
        records = [
            {"path": "z", "size": 50},
            {"path": "../a", "size": 1},
            {"path": "z", "size": 2},
            {"path": "l", "size": 0, "kind": "symlink", "target": "/x"},
        ]
        policy = ManifestPolicy(max_member_bytes=10, max_total_bytes=20)
        self.assertEqual(validate_manifest(records, policy), validate_manifest(list(reversed(records)), policy))

    def test_malformed_record_raises(self) -> None:
        with self.assertRaises(TarManifestError):
            validate_manifest([{"path": "a", "size": 1}, {"path": "b"}])

    def test_rejects_invalid_arguments(self) -> None:
        for records in ("a", b"a", {"path": "a", "size": 1}):
            with self.subTest(records=records), self.assertRaises(TarManifestError):
                validate_manifest(records)  # type: ignore[arg-type]
        with self.assertRaises(TarManifestError):
            validate_manifest([], policy={"max_members": 1})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
