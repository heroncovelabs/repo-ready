import unittest

from repo_ready.d28d_tar_manifest_114 import (
    ManifestError,
    ManifestPolicy,
    ManifestReport,
    MemberRecord,
    Violation,
    split_member_path,
    validate_manifest,
)


def codes(report: ManifestReport) -> list[tuple[int, str]]:
    return [(violation.index, violation.code) for violation in report.violations]


class MemberRecordTests(unittest.TestCase):
    def test_defaults_to_empty_file(self) -> None:
        member = MemberRecord("a.txt")
        self.assertEqual((member.size, member.kind, member.link_target), (0, "file", None))

    def test_rejects_malformed_fields(self) -> None:
        cases = [
            {"path": ""},
            {"path": 3},
            {"path": "a\x00b"},
            {"path": "a", "size": -1},
            {"path": "a", "size": True},
            {"path": "a", "size": 1.5},
            {"path": "a", "kind": "fifo"},
            {"path": "a", "kind": "symlink"},
            {"path": "a", "kind": "hardlink", "link_target": ""},
            {"path": "a", "link_target": "b"},
            {"path": "a", "kind": "dir", "size": 1},
        ]
        for fields in cases:
            with self.subTest(fields=fields), self.assertRaises(ManifestError):
                MemberRecord(**fields)


class ManifestPolicyTests(unittest.TestCase):
    def test_rejects_invalid_limits(self) -> None:
        cases = [
            {"max_member_bytes": -1},
            {"max_total_bytes": "10"},
            {"max_total_bytes": False},
            {"allow_symlinks": 1},
        ]
        for fields in cases:
            with self.subTest(fields=fields), self.assertRaises(ManifestError):
                ManifestPolicy(**fields)

    def test_zero_limits_are_valid(self) -> None:
        policy = ManifestPolicy(max_member_bytes=0, max_total_bytes=0)
        self.assertEqual(policy.max_member_bytes, 0)


class SplitMemberPathTests(unittest.TestCase):
    def test_normalizes_relative_paths(self) -> None:
        self.assertEqual(split_member_path("./a//b/./c"), (False, ("a", "b", "c")))
        self.assertEqual(split_member_path("a/../b"), (False, ("b",)))
        self.assertEqual(split_member_path("."), (False, ()))

    def test_detects_absolute_and_traversal(self) -> None:
        self.assertEqual(split_member_path("/etc/passwd"), (True, ("etc", "passwd")))
        self.assertEqual(split_member_path("C:/x"), (True, ("C:", "x")))
        self.assertEqual(split_member_path("../x"), (False, None))
        self.assertEqual(split_member_path("a\\..\\..\\x"), (False, None))

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(ManifestError):
            split_member_path(None)  # type: ignore[arg-type]


class ValidateManifestTests(unittest.TestCase):
    def test_empty_manifest_is_ok(self) -> None:
        report = validate_manifest([])
        self.assertEqual(report, ManifestReport(0, 0, ()))
        self.assertTrue(report.ok)

    def test_clean_manifest(self) -> None:
        report = validate_manifest(
            [
                MemberRecord("pkg", kind="dir"),
                MemberRecord("pkg/a.py", size=10),
                {"path": "pkg/b.py", "size": 5},
                MemberRecord("pkg/c.py", kind="hardlink", link_target="pkg/a.py"),
            ],
            ManifestPolicy(max_member_bytes=10, max_total_bytes=15),
        )
        self.assertTrue(report.ok)
        self.assertEqual((report.member_count, report.total_bytes), (4, 15))

    def test_root_directory_entry_is_allowed(self) -> None:
        self.assertTrue(validate_manifest([MemberRecord("./", kind="dir")]).ok)

    def test_path_violations(self) -> None:
        report = validate_manifest(
            [
                MemberRecord("/etc/passwd"),
                MemberRecord("../escape"),
                MemberRecord("a/../../b"),
                MemberRecord("D:\\evil"),
                MemberRecord("./"),
            ]
        )
        self.assertEqual(
            codes(report),
            [
                (0, "absolute"),
                (1, "traversal"),
                (2, "traversal"),
                (3, "absolute"),
                (4, "empty_path"),
            ],
        )
        self.assertFalse(report.ok)

    def test_symlinks_rejected_by_default(self) -> None:
        report = validate_manifest([MemberRecord("a/link", kind="symlink", link_target="b")])
        self.assertEqual(codes(report), [(0, "symlink")])

    def test_allowed_symlink_targets_checked(self) -> None:
        policy = ManifestPolicy(allow_symlinks=True)
        report = validate_manifest(
            [
                MemberRecord("a/ok", kind="symlink", link_target="../b"),
                MemberRecord("a/up", kind="symlink", link_target="../../b"),
                MemberRecord("a/abs", kind="symlink", link_target="/etc/shadow"),
            ],
            policy,
        )
        self.assertEqual(codes(report), [(1, "link_escape"), (2, "link_escape")])

    def test_hardlink_targets_resolve_from_root(self) -> None:
        report = validate_manifest(
            [
                MemberRecord("a/b/h1", kind="hardlink", link_target="x"),
                MemberRecord("a/b/h2", kind="hardlink", link_target="../x"),
            ]
        )
        self.assertEqual(codes(report), [(1, "link_escape")])

    def test_duplicates_use_normalized_paths(self) -> None:
        report = validate_manifest(
            [MemberRecord("a/b"), MemberRecord("./a//b"), MemberRecord("a\\b")]
        )
        self.assertEqual(codes(report), [(1, "duplicate"), (2, "duplicate")])
        self.assertEqual(report.violations[0].message, "duplicates member 0")

    def test_member_size_boundary(self) -> None:
        policy = ManifestPolicy(max_member_bytes=100)
        report = validate_manifest(
            [MemberRecord("at", size=100), MemberRecord("over", size=101)], policy
        )
        self.assertEqual(codes(report), [(1, "member_size")])

    def test_total_size_reported_once_at_crossing(self) -> None:
        policy = ManifestPolicy(max_total_bytes=10)
        report = validate_manifest(
            [
                MemberRecord("a", size=6),
                MemberRecord("b", size=4),
                MemberRecord("c", size=1),
                MemberRecord("d", size=1),
            ],
            policy,
        )
        self.assertEqual(codes(report), [(2, "total_size")])
        self.assertEqual(report.total_bytes, 12)

    def test_multiple_violations_sorted_by_index_then_code(self) -> None:
        policy = ManifestPolicy(max_member_bytes=0, max_total_bytes=0)
        records = [MemberRecord("ok"), MemberRecord("../x", size=1), MemberRecord("ok")]
        report = validate_manifest(records, policy)
        self.assertEqual(
            codes(report),
            [(1, "member_size"), (1, "total_size"), (1, "traversal"), (2, "duplicate")],
        )
        self.assertEqual(report, validate_manifest(iter(records), policy))
        self.assertIsInstance(report.violations[0], Violation)

    def test_malformed_records_raise(self) -> None:
        cases = [
            ["a.txt"],
            [{"size": 1}],
            [{"path": "a", "mode": 0o644}],
            [{"path": "a", "size": -5}],
        ]
        for records in cases:
            with self.subTest(records=records), self.assertRaises(ManifestError):
                validate_manifest(records)

    def test_malformed_record_message_names_index(self) -> None:
        with self.assertRaisesRegex(ManifestError, "record 1"):
            validate_manifest([{"path": "a"}, {"path": "b", "kind": "pipe"}])

    def test_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(ManifestError):
            validate_manifest("a.txt")
        with self.assertRaises(ManifestError):
            validate_manifest(None)  # type: ignore[arg-type]
        with self.assertRaises(ManifestError):
            validate_manifest([], policy={"max_total_bytes": 1})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
