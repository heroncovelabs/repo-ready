import unittest

from repo_ready.d28d_tar_manifest_124 import (
    ARCHIVE_PATH,
    ManifestEntry,
    ManifestPolicy,
    ManifestReport,
    TarManifestError,
    Violation,
    normalize_member_path,
    parse_entries,
    validate_manifest,
)


def codes(report: ManifestReport) -> list[tuple[str, str]]:
    return [(v.path, v.code) for v in report.violations]


class NormalizeMemberPathTests(unittest.TestCase):
    def test_strips_dot_and_redundant_slashes(self) -> None:
        self.assertEqual(normalize_member_path("./a//b/./c/"), "a/b/c")
        self.assertEqual(normalize_member_path("pkg"), "pkg")

    def test_rejects_unsafe_paths(self) -> None:
        for path in ("", ".", "./", "/etc/passwd", "../x", "a/../../b", "a/..", "C:/x", "c:x", "a\\b", "a\0b"):
            with self.subTest(path=path):
                self.assertIsNone(normalize_member_path(path))

    def test_dotdot_inside_name_is_allowed(self) -> None:
        self.assertEqual(normalize_member_path("a/..b/c.."), "a/..b/c..")


class ValidateManifestTests(unittest.TestCase):
    def test_empty_manifest_is_ok(self) -> None:
        report = validate_manifest([])
        self.assertEqual(report, ManifestReport(member_count=0, total_bytes=0, violations=()))
        self.assertTrue(report.ok)

    def test_clean_manifest(self) -> None:
        entries = [
            ManifestEntry("pkg", kind="dir"),
            ManifestEntry("pkg/a.txt", size=10),
            ManifestEntry("pkg/b.txt", size=5),
            ManifestEntry("pkg/c.txt", kind="hardlink", link_target="pkg/a.txt"),
        ]
        report = validate_manifest(entries, ManifestPolicy(max_member_bytes=10, max_total_bytes=15, max_members=4))
        self.assertTrue(report.ok)
        self.assertEqual((report.member_count, report.total_bytes), (4, 15))

    def test_accepts_generator(self) -> None:
        report = validate_manifest(ManifestEntry(f"f{i}", size=1) for i in range(3))
        self.assertEqual((report.member_count, report.total_bytes), (3, 3))

    def test_traversal_reported_with_original_path(self) -> None:
        report = validate_manifest([ManifestEntry("../evil"), ManifestEntry("/abs")])
        self.assertEqual(codes(report), [("../evil", "unsafe_path"), ("/abs", "unsafe_path")])
        self.assertFalse(report.ok)

    def test_duplicates_compare_normalized_paths(self) -> None:
        report = validate_manifest([ManifestEntry("a/b"), ManifestEntry("./a//b"), ManifestEntry("a/b/")])
        self.assertEqual(codes(report), [("a/b", "duplicate"), ("a/b", "duplicate")])

    def test_symlinks_rejected_by_default(self) -> None:
        report = validate_manifest([ManifestEntry("link", kind="symlink", link_target="target")])
        self.assertEqual(codes(report), [("link", "symlink")])

    def test_allowed_symlink_inside_root(self) -> None:
        policy = ManifestPolicy(allow_symlinks=True)
        report = validate_manifest([ManifestEntry("a/b/link", kind="symlink", link_target="../../c")], policy)
        self.assertTrue(report.ok)

    def test_allowed_symlink_escaping_root(self) -> None:
        policy = ManifestPolicy(allow_symlinks=True)
        entries = [
            ManifestEntry("a/link", kind="symlink", link_target="../../c"),
            ManifestEntry("b", kind="symlink", link_target="/etc/passwd"),
            ManifestEntry("c", kind="symlink", link_target="..\\x"),
        ]
        report = validate_manifest(entries, policy)
        self.assertEqual(codes(report), [("a/link", "link_escape"), ("b", "link_escape"), ("c", "link_escape")])

    def test_hardlink_resolves_from_root(self) -> None:
        entries = [
            ManifestEntry("a/b/hard", kind="hardlink", link_target="../x"),
            ManifestEntry("ok", kind="hardlink", link_target="a/../x"),
        ]
        report = validate_manifest(entries)
        self.assertEqual(codes(report), [("a/b/hard", "link_escape")])

    def test_member_size_boundary(self) -> None:
        policy = ManifestPolicy(max_member_bytes=100)
        report = validate_manifest([ManifestEntry("at", size=100), ManifestEntry("over", size=101)], policy)
        self.assertEqual(codes(report), [("over", "member_too_large")])
        self.assertEqual(report.violations[0].detail, "101 bytes exceeds 100")

    def test_total_size_boundary(self) -> None:
        entries = [ManifestEntry("a", size=3), ManifestEntry("b", size=4)]
        self.assertTrue(validate_manifest(entries, ManifestPolicy(max_total_bytes=7)).ok)
        report = validate_manifest(entries, ManifestPolicy(max_total_bytes=6))
        self.assertEqual(report.violations, (Violation(ARCHIVE_PATH, "total_too_large", "7 bytes exceeds 6"),))

    def test_member_count_boundary(self) -> None:
        entries = [ManifestEntry("a"), ManifestEntry("b")]
        self.assertTrue(validate_manifest(entries, ManifestPolicy(max_members=2)).ok)
        report = validate_manifest(entries, ManifestPolicy(max_members=1))
        self.assertEqual(codes(report), [(ARCHIVE_PATH, "too_many_members")])

    def test_zero_limits(self) -> None:
        policy = ManifestPolicy(max_member_bytes=0, max_total_bytes=0, max_members=0)
        self.assertTrue(validate_manifest([], policy).ok)
        report = validate_manifest([ManifestEntry("empty")], policy)
        self.assertEqual(codes(report), [(ARCHIVE_PATH, "too_many_members")])

    def test_unsafe_paths_still_count_toward_totals(self) -> None:
        report = validate_manifest([ManifestEntry("../x", size=9)], ManifestPolicy(max_total_bytes=8))
        self.assertEqual(report.total_bytes, 9)
        self.assertEqual(codes(report), [(ARCHIVE_PATH, "total_too_large"), ("../x", "unsafe_path")])

    def test_violations_order_is_deterministic(self) -> None:
        entries = [
            ManifestEntry("z", size=50),
            ManifestEntry("m", kind="symlink", link_target="x"),
            ManifestEntry("a", size=50),
            ManifestEntry("z", size=1),
        ]
        policy = ManifestPolicy(max_member_bytes=10, max_total_bytes=10, max_members=3)
        first = validate_manifest(entries, policy)
        second = validate_manifest(list(reversed(entries)), policy)
        expected = [
            (ARCHIVE_PATH, "too_many_members"),
            (ARCHIVE_PATH, "total_too_large"),
            ("a", "member_too_large"),
            ("m", "symlink"),
            ("z", "duplicate"),
            ("z", "member_too_large"),
        ]
        self.assertEqual(codes(first), expected)
        self.assertEqual(codes(second), expected)

    def test_rejects_non_entries_and_bad_policy(self) -> None:
        with self.assertRaises(TarManifestError):
            validate_manifest([{"path": "a"}])  # type: ignore[list-item]
        with self.assertRaises(TarManifestError):
            validate_manifest([], policy={"max_members": 1})  # type: ignore[arg-type]


class EntryValidationTests(unittest.TestCase):
    def test_invalid_entries(self) -> None:
        cases = [
            {"path": 1},
            {"path": "a", "size": -1},
            {"path": "a", "size": 1.5},
            {"path": "a", "size": True},
            {"path": "a", "kind": "fifo"},
            {"path": "a", "kind": "symlink"},
            {"path": "a", "kind": "hardlink", "link_target": ""},
            {"path": "a", "link_target": "b"},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(TarManifestError):
                    ManifestEntry(**kwargs)

    def test_invalid_policies(self) -> None:
        cases = [
            {"max_member_bytes": -1},
            {"max_total_bytes": "10"},
            {"max_members": False},
            {"allow_symlinks": 1},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(TarManifestError):
                    ManifestPolicy(**kwargs)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(TarManifestError, ValueError))


class ParseEntriesTests(unittest.TestCase):
    def test_parses_records_in_order(self) -> None:
        records = [
            {"path": "b", "size": 2},
            {"path": "a"},
            {"path": "l", "kind": "symlink", "link_target": "b"},
        ]
        self.assertEqual(
            parse_entries(records),
            (
                ManifestEntry("b", size=2),
                ManifestEntry("a"),
                ManifestEntry("l", kind="symlink", link_target="b"),
            ),
        )

    def test_empty_records(self) -> None:
        self.assertEqual(parse_entries([]), ())

    def test_malformed_records(self) -> None:
        cases = [
            ["a"],
            [{"size": 1}],
            [{"path": "a", "mode": 0o644}],
            [{"path": "a", "size": "big"}],
        ]
        for records in cases:
            with self.subTest(records=records):
                with self.assertRaises(TarManifestError):
                    parse_entries(records)  # type: ignore[arg-type]

    def test_error_names_record_index(self) -> None:
        with self.assertRaisesRegex(TarManifestError, "record 1 is missing 'path'"):
            parse_entries([{"path": "a"}, {}])


if __name__ == "__main__":
    unittest.main()
