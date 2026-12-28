import dataclasses
import unittest

from repo_ready.d28d_tar_manifest_004 import (
    ABSOLUTE,
    DIRECTORY,
    DUPLICATE,
    HARDLINK,
    LINK,
    LINK_ESCAPE,
    MEMBER_TOO_LARGE,
    SYMLINK,
    TOO_MANY_MEMBERS,
    TOTAL_TOO_LARGE,
    TRAVERSAL,
    ArchiveMember,
    ManifestIssue,
    ManifestPolicy,
    TarManifestError,
    UnsafeManifestError,
    assert_safe_manifest,
    parse_member,
    validate_manifest,
)


def codes(report):
    return [(issue.index, issue.code) for issue in report.issues]


class TestArchiveMember(unittest.TestCase):
    def test_defaults_to_empty_file(self) -> None:
        member = ArchiveMember("a.txt")
        self.assertEqual((member.size, member.kind, member.link_target), (0, "file", None))

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            ArchiveMember("a.txt").name = "b"  # type: ignore[misc]

    def test_rejects_malformed_members(self) -> None:
        cases = [
            {"name": ""},
            {"name": "   "},
            {"name": 7},
            {"name": "a\x00b"},
            {"name": "a", "size": -1},
            {"name": "a", "size": 1.5},
            {"name": "a", "size": True},
            {"name": "a", "kind": "fifo"},
            {"name": "d", "kind": DIRECTORY, "size": 3},
            {"name": "l", "kind": SYMLINK},
            {"name": "l", "kind": SYMLINK, "link_target": ""},
            {"name": "a", "link_target": "b"},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(TarManifestError):
                ArchiveMember(**kwargs)


class TestManifestPolicy(unittest.TestCase):
    def test_rejects_invalid_limits(self) -> None:
        for kwargs in (
            {"max_member_size": -1},
            {"max_total_size": "10"},
            {"max_members": True},
            {"allow_links": 1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(TarManifestError):
                ManifestPolicy(**kwargs)

    def test_zero_limits_are_valid(self) -> None:
        policy = ManifestPolicy(max_member_size=0, max_total_size=0, max_members=0)
        self.assertEqual(policy.max_members, 0)


class TestParseMember(unittest.TestCase):
    def test_parses_known_keys(self) -> None:
        record = {"name": "l", "kind": SYMLINK, "link_target": "a"}
        self.assertEqual(parse_member(record), ArchiveMember("l", 0, SYMLINK, "a"))

    def test_rejects_malformed_records(self) -> None:
        for record in ({}, {"size": 1}, {"name": "a", "mode": 0o644}, {1: "a"}, ["a"], "a"):
            with self.subTest(record=record), self.assertRaises(TarManifestError):
                parse_member(record)  # type: ignore[arg-type]


class TestValidateManifest(unittest.TestCase):
    def test_empty_manifest_is_ok(self) -> None:
        report = validate_manifest([])
        self.assertTrue(report.ok)
        self.assertEqual((report.issues, report.paths, report.total_size), ((), (), 0))

    def test_happy_path_normalizes_and_sorts_paths(self) -> None:
        report = validate_manifest(
            [
                ArchiveMember("./pkg/", kind=DIRECTORY),
                {"name": "pkg//b.py", "size": 5},
                ArchiveMember("pkg\\a.py", 3),
                ArchiveMember("./", kind=DIRECTORY),
            ]
        )
        self.assertTrue(report.ok)
        self.assertEqual(report.paths, (".", "pkg", "pkg/a.py", "pkg/b.py"))
        self.assertEqual(report.total_size, 8)

    def test_accepts_generators(self) -> None:
        report = validate_manifest(ArchiveMember(f"f{i}") for i in range(3))
        self.assertEqual(report.paths, ("f0", "f1", "f2"))

    def test_flags_absolute_paths(self) -> None:
        for name in ("/etc/passwd", "\\share\\x", "C:\\Windows\\x", "c:x"):
            with self.subTest(name=name):
                report = validate_manifest([ArchiveMember(name)])
                self.assertEqual(codes(report), [(0, ABSOLUTE)])
                self.assertEqual(report.paths, ())

    def test_flags_only_escaping_traversal(self) -> None:
        report = validate_manifest(
            [
                ArchiveMember("../x"),
                ArchiveMember("a/../../x"),
                ArchiveMember("a\\..\\..\\x"),
                ArchiveMember("a/../b"),
                ArchiveMember("a/.."),
            ]
        )
        self.assertEqual(codes(report), [(0, TRAVERSAL), (1, TRAVERSAL), (2, TRAVERSAL)])
        self.assertEqual(report.paths, (".", "b"))

    def test_flags_duplicates_after_normalization(self) -> None:
        report = validate_manifest(
            [ArchiveMember("a/b"), ArchiveMember("./a//b"), ArchiveMember("a\\b"), ArchiveMember("a")]
        )
        self.assertEqual(codes(report), [(1, DUPLICATE), (2, DUPLICATE)])
        self.assertEqual(report.issues[0].name, "./a//b")
        self.assertIn("'a/b'", report.issues[0].detail)

    def test_links_forbidden_by_default(self) -> None:
        report = validate_manifest(
            [
                ArchiveMember("s", kind=SYMLINK, link_target="a"),
                ArchiveMember("h", kind=HARDLINK, link_target="a"),
            ]
        )
        self.assertEqual(codes(report), [(0, LINK), (1, LINK)])

    def test_allowed_symlinks_resolve_relative_to_parent(self) -> None:
        policy = ManifestPolicy(allow_links=True)
        report = validate_manifest(
            [
                ArchiveMember("a/b/ok", kind=SYMLINK, link_target="../c"),
                ArchiveMember("a/b/edge", kind=SYMLINK, link_target="../../c"),
                ArchiveMember("a/b/out", kind=SYMLINK, link_target="../../../c"),
                ArchiveMember("abs", kind=SYMLINK, link_target="/etc/passwd"),
            ],
            policy,
        )
        self.assertEqual(codes(report), [(2, LINK_ESCAPE), (3, LINK_ESCAPE)])
        self.assertIn(TRAVERSAL, report.issues[0].detail)
        self.assertIn(ABSOLUTE, report.issues[1].detail)

    def test_allowed_hardlinks_resolve_from_root(self) -> None:
        policy = ManifestPolicy(allow_links=True)
        report = validate_manifest(
            [
                ArchiveMember("a/b/h", kind=HARDLINK, link_target="a/c"),
                ArchiveMember("a/b/x", kind=HARDLINK, link_target="../c"),
            ],
            policy,
        )
        self.assertEqual(codes(report), [(1, LINK_ESCAPE)])

    def test_member_size_budget_is_inclusive(self) -> None:
        policy = ManifestPolicy(max_member_size=10)
        report = validate_manifest([ArchiveMember("a", 10), ArchiveMember("b", 11)], policy)
        self.assertEqual(codes(report), [(1, MEMBER_TOO_LARGE)])

    def test_total_size_budget_reported_once(self) -> None:
        policy = ManifestPolicy(max_total_size=10)
        report = validate_manifest(
            [ArchiveMember("a", 4), ArchiveMember("b", 6), ArchiveMember("c", 1), ArchiveMember("d", 1)],
            policy,
        )
        self.assertEqual(codes(report), [(2, TOTAL_TOO_LARGE)])
        self.assertEqual(report.total_size, 12)

    def test_member_count_budget(self) -> None:
        policy = ManifestPolicy(max_members=2)
        exact = validate_manifest([ArchiveMember("a"), ArchiveMember("b")], policy)
        self.assertTrue(exact.ok)
        over = validate_manifest([ArchiveMember(n) for n in "abcd"], policy)
        self.assertEqual(codes(over), [(2, TOO_MANY_MEMBERS)])

    def test_zero_budgets(self) -> None:
        policy = ManifestPolicy(max_member_size=0, max_total_size=0, max_members=0)
        self.assertTrue(validate_manifest([], policy).ok)
        report = validate_manifest([ArchiveMember("a", 1)], policy)
        self.assertEqual(
            codes(report), [(0, MEMBER_TOO_LARGE), (0, TOO_MANY_MEMBERS), (0, TOTAL_TOO_LARGE)]
        )

    def test_issues_are_deterministically_ordered(self) -> None:
        members = [
            ArchiveMember("../x", 50),
            ArchiveMember("s", kind=SYMLINK, link_target="t"),
            ArchiveMember("/abs"),
        ]
        policy = ManifestPolicy(max_member_size=10)
        first = validate_manifest(members, policy)
        self.assertEqual(first, validate_manifest(list(members), policy))
        self.assertEqual(codes(first), [(0, MEMBER_TOO_LARGE), (0, TRAVERSAL), (1, LINK), (2, ABSOLUTE)])
        self.assertEqual(list(first.issues), sorted(first.issues))

    def test_rejects_malformed_input(self) -> None:
        for members in ("abc", b"abc", {"name": "a"}, [42], [{"name": "a", "extra": 1}], 5):
            with self.subTest(members=members), self.assertRaises(TarManifestError):
                validate_manifest(members)  # type: ignore[arg-type]
        with self.assertRaises(TarManifestError):
            validate_manifest([], policy={"max_members": 1})  # type: ignore[arg-type]


class TestAssertSafeManifest(unittest.TestCase):
    def test_returns_report_when_safe(self) -> None:
        report = assert_safe_manifest([ArchiveMember("a", 1)])
        self.assertEqual(report.paths, ("a",))

    def test_raises_with_issues(self) -> None:
        with self.assertRaises(UnsafeManifestError) as ctx:
            assert_safe_manifest([ArchiveMember("../evil"), ArchiveMember("ok")])
        self.assertEqual(ctx.exception.issues, (ManifestIssue(0, TRAVERSAL, "../evil"),))
        self.assertIn("1 unsafe archive member issue(s)", str(ctx.exception))
        self.assertIn("#0 '../evil' [traversal]", str(ctx.exception))
        self.assertIsInstance(ctx.exception, TarManifestError)


if __name__ == "__main__":
    unittest.main()
