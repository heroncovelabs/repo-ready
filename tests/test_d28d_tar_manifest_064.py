import unittest

from repo_ready.d28d_tar_manifest_064 import (
    ManifestEntry,
    ManifestError,
    ManifestIssue,
    ManifestPolicy,
    ManifestViolationError,
    assert_safe_manifest,
    entries_from_records,
    normalize_member_path,
    validate_manifest,
)


def codes(entries, **policy) -> tuple[str, ...]:
    return validate_manifest(entries, ManifestPolicy(**policy)).codes()


class TestManifestEntry(unittest.TestCase):
    def test_defaults(self) -> None:
        entry = ManifestEntry("a.txt")
        self.assertEqual((entry.size, entry.kind, entry.link_target), (0, "file", None))

    def test_rejects_malformed_entries(self) -> None:
        bad = [
            {"path": ""},
            {"path": None},
            {"path": b"a"},
            {"path": "a", "size": -1},
            {"path": "a", "size": True},
            {"path": "a", "size": 1.5},
            {"path": "a", "kind": "fifo"},
            {"path": "a", "kind": "symlink"},
            {"path": "a", "kind": "hardlink", "link_target": ""},
            {"path": "a", "link_target": "b"},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(ManifestError):
                ManifestEntry(**kwargs)


class TestManifestPolicy(unittest.TestCase):
    def test_boundary_zero_is_valid(self) -> None:
        ManifestPolicy(max_member_bytes=0, max_total_bytes=0, max_members=0)

    def test_rejects_bad_policies(self) -> None:
        bad = [
            {"max_member_bytes": -1},
            {"max_total_bytes": "10"},
            {"max_members": True},
            {"allow_links": 1},
            {"case_insensitive": None},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(ManifestError):
                ManifestPolicy(**kwargs)


class TestNormalizeMemberPath(unittest.TestCase):
    def test_normalizes(self) -> None:
        self.assertEqual(normalize_member_path("./a//b/./c/"), "a/b/c")
        self.assertEqual(normalize_member_path("a/../b"), "a/../b")
        self.assertEqual(normalize_member_path("./"), "")

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(ManifestError):
            normalize_member_path(3)


class TestValidateManifest(unittest.TestCase):
    def test_empty_manifest_is_ok(self) -> None:
        report = validate_manifest([])
        self.assertTrue(report.ok)
        self.assertEqual((report.member_count, report.total_bytes), (0, 0))

    def test_happy_path(self) -> None:
        entries = [
            ManifestEntry("pkg/", kind="dir"),
            ManifestEntry("pkg/a.py", 10),
            ManifestEntry("./pkg/b.py", 20),
        ]
        report = validate_manifest(entries, ManifestPolicy(max_member_bytes=20, max_total_bytes=30, max_members=3))
        self.assertTrue(report.ok)
        self.assertEqual((report.member_count, report.total_bytes), (3, 30))
        self.assertTrue(assert_safe_manifest(iter(entries)).ok)

    def test_path_problems(self) -> None:
        cases = {
            "/etc/passwd": "absolute",
            "\\share\\x": "absolute",
            "C:evil": "absolute",
            "../x": "traversal",
            "a/../../x": "traversal",
            "a/..": "traversal",
            "a\\..\\x": "invalid_path",
            "a\x00b": "invalid_path",
            "a\nb": "invalid_path",
            ".": "invalid_path",
            "./": "invalid_path",
        }
        for path, code in cases.items():
            with self.subTest(path=path):
                self.assertEqual(codes([ManifestEntry(path)]), (code,))

    def test_dotted_names_are_not_traversal(self) -> None:
        self.assertEqual(codes([ManifestEntry("..a/b..c/...")]), ())

    def test_links_rejected_by_default(self) -> None:
        entries = [
            ManifestEntry("s", kind="symlink", link_target="a"),
            ManifestEntry("h", kind="hardlink", link_target="a"),
        ]
        self.assertEqual(codes(entries), ("symlink", "symlink"))

    def test_allowed_links_must_stay_inside(self) -> None:
        cases = [
            (ManifestEntry("a/b/s", kind="symlink", link_target="../c"), ()),
            (ManifestEntry("a/s", kind="symlink", link_target="../c"), ()),
            (ManifestEntry("a/s", kind="symlink", link_target="../../c"), ("link_escape",)),
            (ManifestEntry("s", kind="symlink", link_target="/etc/passwd"), ("link_escape",)),
            (ManifestEntry("s", kind="symlink", link_target="a\\b"), ("link_escape",)),
            (ManifestEntry("a/h", kind="hardlink", link_target="a/f"), ()),
            (ManifestEntry("a/h", kind="hardlink", link_target="../f"), ("link_escape",)),
        ]
        for entry, expected in cases:
            with self.subTest(entry=entry):
                self.assertEqual(codes([entry], allow_links=True), expected)

    def test_duplicates(self) -> None:
        entries = [ManifestEntry("a/b"), ManifestEntry("./a//b"), ManifestEntry("A/B"), ManifestEntry("a/b/")]
        report = validate_manifest(entries)
        self.assertEqual([(issue.index, issue.code) for issue in report.issues], [(1, "duplicate"), (3, "duplicate")])
        self.assertEqual(report.issues[0].message, "duplicates member #0")
        self.assertEqual(codes(entries, case_insensitive=True), ("duplicate",) * 3)

    def test_size_budgets_at_boundaries(self) -> None:
        entries = [ManifestEntry("a", 5), ManifestEntry("b", 5)]
        self.assertEqual(codes(entries, max_member_bytes=5, max_total_bytes=10, max_members=2), ())
        self.assertEqual(
            codes(entries, max_member_bytes=4, max_total_bytes=9, max_members=1),
            ("member_too_large", "member_too_large", "total_too_large", "too_many_members"),
        )
        self.assertEqual(codes([], max_total_bytes=0, max_members=0), ())

    def test_archive_issues_have_no_index(self) -> None:
        report = validate_manifest([ManifestEntry("a", 2)], ManifestPolicy(max_total_bytes=1))
        self.assertEqual(report.issues, (ManifestIssue(None, "", "total_too_large", "2 bytes exceeds limit of 1"),))
        self.assertEqual(report.issues[0].describe(), "archive: total_too_large: 2 bytes exceeds limit of 1")

    def test_issue_order_is_deterministic(self) -> None:
        entries = [
            ManifestEntry("ok", 1),
            ManifestEntry("../x", 100, kind="symlink", link_target="y"),
            ManifestEntry("../x", 1),
        ]
        policy = ManifestPolicy(max_member_bytes=50, max_members=2)
        report = validate_manifest(entries, policy)
        self.assertEqual(
            [(issue.index, issue.code) for issue in report.issues],
            [
                (1, "traversal"),
                (1, "symlink"),
                (1, "member_too_large"),
                (2, "traversal"),
                (2, "duplicate"),
                (None, "too_many_members"),
            ],
        )
        self.assertEqual(report, validate_manifest(list(entries), policy))

    def test_rejects_malformed_inputs(self) -> None:
        for entries in ("a.txt", b"a", [{"path": "a"}], [ManifestEntry("a"), "b"], None):
            with self.subTest(entries=entries), self.assertRaises(ManifestError):
                validate_manifest(entries)
        with self.assertRaises(ManifestError):
            validate_manifest([], policy={"max_members": 1})


class TestAssertSafeManifest(unittest.TestCase):
    def test_raises_with_report(self) -> None:
        with self.assertRaises(ManifestViolationError) as ctx:
            assert_safe_manifest([ManifestEntry("/abs"), ManifestEntry("ok")])
        self.assertEqual(ctx.exception.report.codes(), ("absolute",))
        self.assertEqual(str(ctx.exception), "1 manifest issue(s):\n  #0 '/abs': absolute: member path is absolute")
        self.assertIsInstance(ctx.exception, ManifestError)


class TestEntriesFromRecords(unittest.TestCase):
    def test_builds_entries(self) -> None:
        records = [
            {"path": "a", "size": 3},
            {"path": "l", "kind": "symlink", "link_target": "a"},
        ]
        self.assertEqual(
            entries_from_records(records),
            (ManifestEntry("a", 3), ManifestEntry("l", kind="symlink", link_target="a")),
        )
        self.assertEqual(entries_from_records([]), ())

    def test_rejects_malformed_records(self) -> None:
        cases = [
            {"path": "a"},
            "a",
            None,
            [["a", 1]],
            [{"size": 1}],
            [{"path": "a", "mode": 0o644}],
            [{"path": "a"}, {"path": "b", "size": -2}],
        ]
        for records in cases:
            with self.subTest(records=records), self.assertRaises(ManifestError):
                entries_from_records(records)

    def test_error_names_record_index(self) -> None:
        with self.assertRaisesRegex(ManifestError, r"^record #1: size must be"):
            entries_from_records([{"path": "a"}, {"path": "b", "size": -2}])


if __name__ == "__main__":
    unittest.main()
