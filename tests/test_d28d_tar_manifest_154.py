import dataclasses
import unittest

from repo_ready.d28d_tar_manifest_154 import (
    DIRECTORY,
    FILE,
    HARDLINK,
    SYMLINK,
    ManifestError,
    ManifestPolicy,
    ManifestReport,
    MemberRecord,
    UnsafePathError,
    Violation,
    normalize_member_path,
    validate_manifest,
)


def codes(report: ManifestReport) -> list[str]:
    return [violation.code for violation in report.violations]


class TestNormalizeMemberPath(unittest.TestCase):
    def test_normalizes_separators_and_dots(self) -> None:
        self.assertEqual(normalize_member_path("./a//b/"), "a/b")
        self.assertEqual(normalize_member_path("a\\b\\c.txt"), "a/b/c.txt")
        self.assertEqual(normalize_member_path("a/x/../b"), "a/b")

    def test_root_spellings_become_dot(self) -> None:
        for root in (".", "./", "./.", "a/.."):
            with self.subTest(root=root):
                self.assertEqual(normalize_member_path(root), ".")

    def test_preserves_whitespace_in_names(self) -> None:
        self.assertEqual(normalize_member_path(" a b "), " a b ")

    def test_rejects_absolute_paths(self) -> None:
        for bad in ("/etc/passwd", "\\windows", "C:\\x", "c:x"):
            with self.subTest(bad=bad), self.assertRaises(UnsafePathError) as ctx:
                normalize_member_path(bad)
            self.assertEqual(ctx.exception.code, "absolute-path")

    def test_rejects_traversal(self) -> None:
        for bad in ("..", "../x", "a/../../x", "a\\..\\..\\x"):
            with self.subTest(bad=bad), self.assertRaises(UnsafePathError) as ctx:
                normalize_member_path(bad)
            self.assertEqual(ctx.exception.code, "path-traversal")

    def test_rejects_malformed_names(self) -> None:
        for bad in ("", "a\x00b", None, 3, b"a"):
            with self.subTest(bad=bad), self.assertRaises(ManifestError):
                normalize_member_path(bad)  # type: ignore[arg-type]


class TestMemberRecord(unittest.TestCase):
    def test_defaults_and_frozen(self) -> None:
        record = MemberRecord("a.txt")
        self.assertEqual((record.size, record.kind, record.link_target), (0, FILE, None))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            record.size = 1  # type: ignore[misc]

    def test_rejects_invalid_fields(self) -> None:
        cases = [
            {"name": ""},
            {"name": 5},
            {"name": "a", "size": -1},
            {"name": "a", "size": True},
            {"name": "a", "size": 1.5},
            {"name": "a", "kind": "fifo"},
            {"name": "a", "kind": SYMLINK},
            {"name": "a", "kind": HARDLINK, "link_target": ""},
            {"name": "a", "link_target": "b"},
            {"name": "d", "kind": DIRECTORY, "size": 1},
            {"name": "l", "kind": SYMLINK, "link_target": "b", "size": 3},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ManifestError):
                MemberRecord(**kwargs)

    def test_from_mapping(self) -> None:
        record = MemberRecord.from_mapping({"name": "l", "kind": SYMLINK, "link_target": "a"})
        self.assertEqual(record, MemberRecord("l", 0, SYMLINK, "a"))

    def test_from_mapping_rejects_malformed_records(self) -> None:
        for bad in ([("name", "a")], {}, {"size": 1}, {"name": "a", "mode": 0o644}, {1: "a"}):
            with self.subTest(bad=bad), self.assertRaises(ManifestError):
                MemberRecord.from_mapping(bad)  # type: ignore[arg-type]


class TestManifestPolicy(unittest.TestCase):
    def test_accepts_zero_and_none(self) -> None:
        policy = ManifestPolicy(max_member_bytes=0, max_total_bytes=None, max_members=0)
        self.assertEqual(policy.max_member_bytes, 0)

    def test_rejects_invalid_limits(self) -> None:
        for kwargs in (
            {"max_member_bytes": -1},
            {"max_total_bytes": "10"},
            {"max_members": False},
            {"allow_links": 1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ManifestError):
                ManifestPolicy(**kwargs)


class TestValidateManifest(unittest.TestCase):
    def test_empty_manifest_is_ok(self) -> None:
        report = validate_manifest([])
        self.assertEqual(report, ManifestReport((), 0, ()))
        self.assertTrue(report.ok)

    def test_happy_path_sorts_members_and_sums_sizes(self) -> None:
        report = validate_manifest(
            [MemberRecord("pkg/b.txt", 3), MemberRecord("pkg", kind=DIRECTORY), MemberRecord("./a.txt", 4)]
        )
        self.assertTrue(report.ok)
        self.assertEqual(report.members, ("a.txt", "pkg", "pkg/b.txt"))
        self.assertEqual(report.total_bytes, 7)

    def test_accepts_generator_input(self) -> None:
        report = validate_manifest(MemberRecord(name) for name in ("b", "a"))
        self.assertEqual(report.members, ("a", "b"))

    def test_reports_traversal_and_absolute_paths(self) -> None:
        report = validate_manifest(
            [MemberRecord("../evil"), MemberRecord("/etc/passwd"), MemberRecord("ok")]
        )
        self.assertEqual(
            report.violations,
            (
                Violation("../evil", "path-traversal", "'..' escapes the archive root"),
                Violation("/etc/passwd", "absolute-path", "absolute paths are not allowed"),
            ),
        )
        self.assertEqual(report.members, ("ok",))
        self.assertFalse(report.ok)

    def test_reports_duplicates_after_normalization(self) -> None:
        report = validate_manifest([MemberRecord("a/b"), MemberRecord("./a//b"), MemberRecord("a\\b")])
        self.assertEqual(codes(report), ["duplicate-member", "duplicate-member"])
        self.assertEqual({v.path for v in report.violations}, {"a/b"})
        self.assertEqual(report.members, ("a/b",))

    def test_case_variants_are_not_duplicates(self) -> None:
        self.assertTrue(validate_manifest([MemberRecord("A"), MemberRecord("a")]).ok)

    def test_links_rejected_by_default(self) -> None:
        report = validate_manifest(
            [
                MemberRecord("s", kind=SYMLINK, link_target="a"),
                MemberRecord("h", kind=HARDLINK, link_target="a"),
            ]
        )
        self.assertEqual(
            report.violations,
            (
                Violation("h", "link-not-allowed", "hardlink members are not allowed"),
                Violation("s", "link-not-allowed", "symlink members are not allowed"),
            ),
        )

    def test_allowed_links_inside_root_pass(self) -> None:
        policy = ManifestPolicy(allow_links=True)
        report = validate_manifest(
            [
                MemberRecord("a/b/s", kind=SYMLINK, link_target="../c"),
                MemberRecord("a/h", kind=HARDLINK, link_target="a/c"),
            ],
            policy,
        )
        self.assertTrue(report.ok)

    def test_allowed_links_escaping_root_are_reported(self) -> None:
        policy = ManifestPolicy(allow_links=True)
        report = validate_manifest(
            [
                MemberRecord("a/s", kind=SYMLINK, link_target="../../x"),
                MemberRecord("abs", kind=SYMLINK, link_target="/etc/passwd"),
                MemberRecord("a/h", kind=HARDLINK, link_target="../x"),
            ],
            policy,
        )
        self.assertEqual(
            report.violations,
            (
                Violation("a/h", "link-escape", "link target '..' escapes the archive root"),
                Violation("a/s", "link-escape", "link target '..' escapes the archive root"),
                Violation("abs", "link-escape", "link target absolute paths are not allowed"),
            ),
        )

    def test_symlink_target_resolves_from_member_directory(self) -> None:
        policy = ManifestPolicy(allow_links=True)
        # "../x" from the root-level member escapes, from a subdirectory it does not.
        self.assertFalse(validate_manifest([MemberRecord("s", kind=SYMLINK, link_target="../x")], policy).ok)
        self.assertTrue(validate_manifest([MemberRecord("d/s", kind=SYMLINK, link_target="../x")], policy).ok)

    def test_member_size_boundary(self) -> None:
        policy = ManifestPolicy(max_member_bytes=10)
        self.assertTrue(validate_manifest([MemberRecord("a", 10)], policy).ok)
        report = validate_manifest([MemberRecord("a", 11)], policy)
        self.assertEqual(
            report.violations, (Violation("a", "member-too-large", "11 bytes exceeds limit of 10"),)
        )

    def test_total_size_boundary(self) -> None:
        policy = ManifestPolicy(max_total_bytes=10)
        self.assertTrue(validate_manifest([MemberRecord("a", 4), MemberRecord("b", 6)], policy).ok)
        report = validate_manifest([MemberRecord("a", 5), MemberRecord("b", 6)], policy)
        self.assertEqual(
            report.violations, (Violation("", "total-too-large", "11 bytes exceeds limit of 10"),)
        )

    def test_zero_budgets(self) -> None:
        policy = ManifestPolicy(max_member_bytes=0, max_total_bytes=0, max_members=0)
        self.assertTrue(validate_manifest([], policy).ok)
        report = validate_manifest([MemberRecord("d", kind=DIRECTORY)], policy)
        self.assertEqual(codes(report), ["too-many-members"])

    def test_member_count_boundary(self) -> None:
        policy = ManifestPolicy(max_members=2)
        self.assertTrue(validate_manifest([MemberRecord("a"), MemberRecord("b")], policy).ok)
        report = validate_manifest([MemberRecord("a"), MemberRecord("b"), MemberRecord("c")], policy)
        self.assertEqual(
            report.violations, (Violation("", "too-many-members", "3 members exceeds limit of 2"),)
        )

    def test_unsafe_members_still_count_toward_budgets(self) -> None:
        policy = ManifestPolicy(max_total_bytes=5, max_members=1)
        report = validate_manifest([MemberRecord("../x", 3), MemberRecord("y", 3)], policy)
        self.assertEqual(report.total_bytes, 6)
        self.assertEqual(codes(report), ["too-many-members", "total-too-large", "path-traversal"])

    def test_output_is_independent_of_input_order(self) -> None:
        records = [
            MemberRecord("z", 50),
            MemberRecord("../up"),
            MemberRecord("l", kind=SYMLINK, link_target="z"),
            MemberRecord("z"),
            MemberRecord("a", 1),
        ]
        policy = ManifestPolicy(max_member_bytes=10, max_total_bytes=20, max_members=3)
        expected = validate_manifest(records, policy)
        self.assertEqual(validate_manifest(list(reversed(records)), policy), expected)
        self.assertEqual(list(expected.violations), sorted(expected.violations))

    def test_rejects_malformed_inputs(self) -> None:
        for bad in ("a.txt", b"a", {"name": "a"}, [{"name": "a"}], ["a"], [MemberRecord("a"), None]):
            with self.subTest(bad=bad), self.assertRaises(ManifestError):
                validate_manifest(bad)  # type: ignore[arg-type]
        with self.assertRaises(ManifestError):
            validate_manifest([], policy={"max_members": 1})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
