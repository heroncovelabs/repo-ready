import unittest

from repo_ready.d28d_tar_manifest_084 import (
    ArchiveMember,
    ManifestError,
    ManifestIssue,
    ManifestLimits,
    is_absolute_member_path,
    normalize_member_path,
    parse_member,
    validate_manifest,
)


def codes(report):
    return [(issue.path, issue.code) for issue in report.issues]


class ArchiveMemberTests(unittest.TestCase):
    def test_defaults(self):
        member = ArchiveMember("a.txt")
        self.assertEqual((member.size, member.kind, member.link_target), (0, "file", None))

    def test_rejects_malformed_fields(self):
        cases = [
            {"path": ""},
            {"path": 3},
            {"path": "a\x00b"},
            {"path": "a", "size": -1},
            {"path": "a", "size": 1.5},
            {"path": "a", "size": True},
            {"path": "a", "kind": "fifo"},
            {"path": "a", "kind": "symlink"},
            {"path": "a", "kind": "symlink", "link_target": ""},
            {"path": "a", "kind": "file", "link_target": "b"},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ManifestError):
                ArchiveMember(**kwargs)

    def test_manifest_error_is_value_error(self):
        self.assertTrue(issubclass(ManifestError, ValueError))


class ParseMemberTests(unittest.TestCase):
    def test_parses_full_record(self):
        member = parse_member({"path": "l", "size": 0, "kind": "symlink", "link_target": "t"})
        self.assertEqual(member, ArchiveMember("l", 0, "symlink", "t"))

    def test_applies_defaults(self):
        self.assertEqual(parse_member({"path": "a"}), ArchiveMember("a"))

    def test_rejects_malformed_records(self):
        cases = [
            ["path", "a"],
            {},
            {"path": "a", "mode": 0o644},
            {"path": "a", "size": "10"},
            {"path": "a", "kind": "symlink", "link_target": 5},
        ]
        for record in cases:
            with self.subTest(record=record), self.assertRaises(ManifestError):
                parse_member(record)


class PathHelperTests(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize_member_path("./a//b/./c/"), ("a", "b", "c"))
        self.assertEqual(normalize_member_path("a\\b"), ("a", "b"))
        self.assertEqual(normalize_member_path("a/../b"), ("a", "..", "b"))
        self.assertEqual(normalize_member_path("./"), ())

    def test_is_absolute(self):
        for path in ("/etc/passwd", "//x", "\\\\server\\share", "C:/x", "c:x"):
            with self.subTest(path=path):
                self.assertTrue(is_absolute_member_path(path))
        for path in ("etc/passwd", "ab:c", "./x"):
            with self.subTest(path=path):
                self.assertFalse(is_absolute_member_path(path))

    def test_helpers_reject_non_strings(self):
        with self.assertRaises(ManifestError):
            normalize_member_path(None)
        with self.assertRaises(ManifestError):
            is_absolute_member_path(b"/x")


class ManifestLimitsTests(unittest.TestCase):
    def test_rejects_invalid_limits(self):
        cases = [
            {"max_members": -1},
            {"max_member_size": "1"},
            {"max_total_size": False},
            {"allow_links": 1},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ManifestError):
                ManifestLimits(**kwargs)

    def test_none_disables_budgets(self):
        limits = ManifestLimits(max_members=None, max_member_size=None, max_total_size=None)
        report = validate_manifest([ArchiveMember("a", 10**12), ArchiveMember("b", 10**12)], limits)
        self.assertTrue(report.ok)


class ValidateManifestTests(unittest.TestCase):
    def test_empty_manifest_is_ok(self):
        report = validate_manifest([])
        self.assertTrue(report.ok)
        self.assertEqual((report.member_count, report.total_size, report.issues), (0, 0, ()))

    def test_clean_manifest(self):
        members = [
            ArchiveMember("pkg", kind="dir"),
            ArchiveMember("pkg/a.py", 120),
            {"path": "pkg/b.py", "size": 30},
        ]
        report = validate_manifest(members)
        self.assertTrue(report.ok)
        self.assertEqual((report.member_count, report.total_size), (3, 150))

    def test_accepts_generator(self):
        report = validate_manifest(ArchiveMember(f"f{i}") for i in range(3))
        self.assertEqual(report.member_count, 3)

    def test_absolute_and_traversal(self):
        report = validate_manifest(
            [
                ArchiveMember("/etc/passwd"),
                ArchiveMember("C:\\Windows\\x"),
                ArchiveMember("../evil"),
                ArchiveMember("a/../../evil"),
                ArchiveMember("b\\..\\..\\evil"),
                ArchiveMember("a/..b/ok"),
            ]
        )
        self.assertEqual(
            codes(report),
            [
                ("../evil", "traversal"),
                ("/etc/passwd", "absolute"),
                ("C:\\Windows\\x", "absolute"),
                ("a/../../evil", "traversal"),
                ("b\\..\\..\\evil", "traversal"),
            ],
        )

    def test_empty_component_path(self):
        report = validate_manifest([ArchiveMember("./", kind="dir"), ArchiveMember(".//.", kind="dir")])
        self.assertEqual(codes(report), [("./", "empty"), (".//.", "empty")])

    def test_links_rejected_by_default(self):
        report = validate_manifest(
            [
                ArchiveMember("l", kind="symlink", link_target="a"),
                ArchiveMember("h", kind="hardlink", link_target="a"),
            ]
        )
        self.assertEqual(codes(report), [("h", "link"), ("l", "link")])
        self.assertIn("hardlink", report.issues[0].message)

    def test_allowed_links_must_stay_inside_root(self):
        limits = ManifestLimits(allow_links=True)
        report = validate_manifest(
            [
                ArchiveMember("a/b/ok", kind="symlink", link_target="../c"),
                ArchiveMember("a/b/ok2", kind="symlink", link_target="../../top"),
                ArchiveMember("a/b/bad", kind="symlink", link_target="../../../out"),
                ArchiveMember("abs", kind="symlink", link_target="/etc/shadow"),
                ArchiveMember("a/h_ok", kind="hardlink", link_target="a/b/ok"),
                ArchiveMember("a/h_bad", kind="hardlink", link_target="../x"),
            ],
            limits,
        )
        self.assertEqual(
            codes(report),
            [("a/b/bad", "link_escape"), ("a/h_bad", "link_escape"), ("abs", "link_escape")],
        )

    def test_member_size_budget_is_inclusive(self):
        limits = ManifestLimits(max_member_size=10)
        report = validate_manifest([ArchiveMember("at", 10), ArchiveMember("over", 11)], limits)
        self.assertEqual(codes(report), [("over", "member_too_large")])
        self.assertIn("11", report.issues[0].message)

    def test_total_size_budget_is_inclusive(self):
        limits = ManifestLimits(max_total_size=10)
        self.assertTrue(validate_manifest([ArchiveMember("a", 4), ArchiveMember("b", 6)], limits).ok)
        report = validate_manifest([ArchiveMember("a", 5), ArchiveMember("b", 6)], limits)
        self.assertEqual(codes(report), [("", "total_too_large")])
        self.assertEqual(report.total_size, 11)

    def test_member_count_budget_is_inclusive(self):
        limits = ManifestLimits(max_members=2)
        self.assertTrue(validate_manifest([ArchiveMember("a"), ArchiveMember("b")], limits).ok)
        report = validate_manifest([ArchiveMember("a"), ArchiveMember("b"), ArchiveMember("c")], limits)
        self.assertEqual(codes(report), [("", "too_many_members")])

    def test_zero_budgets(self):
        limits = ManifestLimits(max_members=0, max_member_size=0, max_total_size=0)
        self.assertTrue(validate_manifest([], limits).ok)
        report = validate_manifest([ArchiveMember("a", 1)], limits)
        self.assertEqual(
            codes(report),
            [("", "too_many_members"), ("", "total_too_large"), ("a", "member_too_large")],
        )

    def test_duplicates_after_normalisation(self):
        report = validate_manifest(
            [
                ArchiveMember("pkg/a.py"),
                ArchiveMember("./pkg//a.py"),
                ArchiveMember("pkg\\a.py"),
                ArchiveMember("pkg/A.py"),
            ]
        )
        self.assertEqual(codes(report), [("./pkg//a.py", "duplicate"), ("pkg\\a.py", "duplicate")])
        self.assertEqual(report.issues[0].message, "duplicate entry for 'pkg/a.py'")

    def test_issue_order_is_deterministic(self):
        members = [
            ArchiveMember("z/../x", 50),
            ArchiveMember("/abs"),
            ArchiveMember("b", kind="symlink", link_target="t"),
            ArchiveMember("b"),
        ]
        limits = ManifestLimits(max_member_size=10)
        first = validate_manifest(members, limits)
        second = validate_manifest(list(reversed(members)), limits)
        self.assertEqual(first.issues, second.issues)
        self.assertEqual(
            codes(first),
            [
                ("/abs", "absolute"),
                ("b", "duplicate"),
                ("b", "link"),
                ("z/../x", "member_too_large"),
                ("z/../x", "traversal"),
            ],
        )
        self.assertIsInstance(first.issues[0], ManifestIssue)

    def test_rejects_invalid_arguments(self):
        for members in ("a/b", b"a", 5, None):
            with self.subTest(members=members), self.assertRaises(ManifestError):
                validate_manifest(members)
        with self.assertRaises(ManifestError):
            validate_manifest([], limits={"max_members": 1})
        with self.assertRaises(ManifestError):
            validate_manifest([{"path": "a", "size": -5}])
        with self.assertRaises(ManifestError):
            validate_manifest(["a.txt"])


if __name__ == "__main__":
    unittest.main()
