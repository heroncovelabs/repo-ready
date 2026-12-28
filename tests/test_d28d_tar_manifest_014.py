import dataclasses
import unittest

from repo_ready.d28d_tar_manifest_014 import (
    ABSOLUTE,
    ARCHIVE,
    DUPLICATE,
    LINK_ESCAPE,
    MEMBER_TOO_LARGE,
    SYMLINK_FORBIDDEN,
    TOO_MANY_MEMBERS,
    TOTAL_TOO_LARGE,
    TRAVERSAL,
    ManifestEntry,
    ManifestError,
    ManifestIssue,
    ManifestPolicy,
    ManifestReport,
    UnsafeManifestError,
    assert_safe_manifest,
    normalize_member_name,
    validate_manifest,
)


def codes(report: ManifestReport) -> list[tuple[str, str]]:
    return [(issue.name, issue.code) for issue in report.issues]


class ManifestEntryTest(unittest.TestCase):
    def test_defaults_describe_empty_file(self) -> None:
        entry = ManifestEntry("a.txt")
        self.assertEqual((entry.size, entry.kind, entry.link_target), (0, "file", None))

    def test_entry_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            ManifestEntry("a").name = "b"  # type: ignore[misc]

    def test_rejects_malformed_fields(self) -> None:
        bad = [
            {"name": ""},
            {"name": 5},
            {"name": "a\x00b"},
            {"name": "a", "size": -1},
            {"name": "a", "size": True},
            {"name": "a", "size": 1.5},
            {"name": "a", "kind": "fifo"},
            {"name": "a", "kind": "symlink"},
            {"name": "a", "kind": "hardlink", "link_target": ""},
            {"name": "a", "kind": "file", "link_target": "b"},
        ]
        for fields in bad:
            with self.subTest(fields=fields), self.assertRaises(ManifestError):
                ManifestEntry(**fields)

    def test_from_mapping(self) -> None:
        entry = ManifestEntry.from_mapping({"name": "l", "kind": "symlink", "link_target": "t"})
        self.assertEqual(entry, ManifestEntry("l", 0, "symlink", "t"))

    def test_from_mapping_rejects_malformed_records(self) -> None:
        for record in ({}, {"name": "a", "mode": 0o644}, ["a"], "a"):
            with self.subTest(record=record), self.assertRaises(ManifestError):
                ManifestEntry.from_mapping(record)  # type: ignore[arg-type]


class ManifestPolicyTest(unittest.TestCase):
    def test_zero_budgets_are_valid(self) -> None:
        ManifestPolicy(max_total_size=0, max_member_size=0, max_members=0)

    def test_rejects_malformed_budgets(self) -> None:
        bad = [
            {"max_total_size": -1},
            {"max_member_size": "10"},
            {"max_members": False},
            {"allow_symlinks": 1},
        ]
        for fields in bad:
            with self.subTest(fields=fields), self.assertRaises(ManifestError):
                ManifestPolicy(**fields)


class NormalizeMemberNameTest(unittest.TestCase):
    def test_normalizes_safe_names(self) -> None:
        cases = {
            "a/b": "a/b",
            "./a//b/": "a/b",
            "a/../b": "b",
            "a\\b": "a/b",
            ".": "",
        }
        for name, expected in cases.items():
            with self.subTest(name=name):
                self.assertEqual(normalize_member_name(name), expected)

    def test_rejects_unsafe_names(self) -> None:
        for name in ("/etc/passwd", "C:\\x", "\\\\server\\share", "..", "a/../../b", ""):
            with self.subTest(name=name), self.assertRaises(ManifestError):
                normalize_member_name(name)


class ValidateManifestTest(unittest.TestCase):
    def test_empty_manifest_is_ok(self) -> None:
        report = validate_manifest([])
        self.assertEqual(report, ManifestReport(issues=(), member_count=0, total_size=0))
        self.assertTrue(report.ok)

    def test_empty_manifest_with_zero_budgets_is_ok(self) -> None:
        policy = ManifestPolicy(max_total_size=0, max_member_size=0, max_members=0)
        self.assertTrue(validate_manifest([], policy).ok)

    def test_safe_manifest_happy_path(self) -> None:
        entries = [
            ManifestEntry("pkg", kind="dir"),
            ManifestEntry("pkg/a.txt", size=10),
            {"name": "pkg/b.txt", "size": 5},
            ManifestEntry("pkg/link", kind="hardlink", link_target="pkg/a.txt"),
        ]
        policy = ManifestPolicy(max_total_size=15, max_member_size=10, max_members=4)
        report = validate_manifest(entries, policy)
        self.assertTrue(report.ok, report.issues)
        self.assertEqual((report.member_count, report.total_size), (4, 15))

    def test_accepts_generator_input(self) -> None:
        report = validate_manifest(ManifestEntry(f"f{i}") for i in range(3))
        self.assertEqual(report.member_count, 3)

    def test_absolute_and_traversal_names(self) -> None:
        entries = [
            ManifestEntry("/etc/passwd"),
            ManifestEntry("C:/windows/x"),
            ManifestEntry("../evil"),
            ManifestEntry("a/../../evil"),
            ManifestEntry("..\\evil"),
            ManifestEntry("a/../ok"),
        ]
        self.assertEqual(
            codes(validate_manifest(entries)),
            [
                ("../evil", TRAVERSAL),
                ("..\\evil", TRAVERSAL),
                ("/etc/passwd", ABSOLUTE),
                ("C:/windows/x", ABSOLUTE),
                ("a/../../evil", TRAVERSAL),
            ],
        )

    def test_symlinks_rejected_by_default(self) -> None:
        report = validate_manifest([ManifestEntry("l", kind="symlink", link_target="a")])
        self.assertEqual(codes(report), [("l", SYMLINK_FORBIDDEN)])

    def test_allowed_symlinks_resolve_from_link_directory(self) -> None:
        policy = ManifestPolicy(allow_symlinks=True)
        entries = [
            ManifestEntry("a/b/up", kind="symlink", link_target="../../top"),
            ManifestEntry("a/out", kind="symlink", link_target="../../outside"),
            ManifestEntry("abs", kind="symlink", link_target="/etc/shadow"),
            ManifestEntry("top", kind="symlink", link_target="./sibling"),
        ]
        self.assertEqual(
            codes(validate_manifest(entries, policy)),
            [("a/out", LINK_ESCAPE), ("abs", LINK_ESCAPE)],
        )

    def test_hardlinks_resolve_from_root(self) -> None:
        entries = [
            ManifestEntry("a/b/h", kind="hardlink", link_target="a/file"),
            ManifestEntry("a/b/bad", kind="hardlink", link_target="../file"),
            ManifestEntry("abs", kind="hardlink", link_target="/bin/sh"),
        ]
        self.assertEqual(
            codes(validate_manifest(entries)),
            [("a/b/bad", LINK_ESCAPE), ("abs", LINK_ESCAPE)],
        )

    def test_duplicates_compared_after_normalization(self) -> None:
        entries = [
            ManifestEntry("a/b"),
            ManifestEntry("./a/b"),
            ManifestEntry("a//b"),
            ManifestEntry("dir", kind="dir"),
            ManifestEntry("dir/", kind="dir"),
            ManifestEntry("x/../a/b"),
            ManifestEntry("c"),
        ]
        self.assertEqual(
            codes(validate_manifest(entries)),
            [
                ("./a/b", DUPLICATE),
                ("a//b", DUPLICATE),
                ("dir/", DUPLICATE),
                ("x/../a/b", DUPLICATE),
            ],
        )

    def test_member_size_budget_is_inclusive(self) -> None:
        policy = ManifestPolicy(max_member_size=100)
        entries = [ManifestEntry("at", size=100), ManifestEntry("over", size=101)]
        self.assertEqual(codes(validate_manifest(entries, policy)), [("over", MEMBER_TOO_LARGE)])

    def test_total_size_budget_is_inclusive(self) -> None:
        entries = [ManifestEntry("a", size=60), ManifestEntry("b", size=40)]
        self.assertTrue(validate_manifest(entries, ManifestPolicy(max_total_size=100)).ok)
        report = validate_manifest(entries, ManifestPolicy(max_total_size=99))
        self.assertEqual(codes(report), [(ARCHIVE, TOTAL_TOO_LARGE)])
        self.assertIn("100", report.issues[0].message)

    def test_member_count_budget_is_inclusive(self) -> None:
        entries = [ManifestEntry("a"), ManifestEntry("b")]
        self.assertTrue(validate_manifest(entries, ManifestPolicy(max_members=2)).ok)
        report = validate_manifest(entries, ManifestPolicy(max_members=1))
        self.assertEqual(codes(report), [(ARCHIVE, TOO_MANY_MEMBERS)])

    def test_issue_order_is_deterministic(self) -> None:
        entries = [
            ManifestEntry("z", size=9),
            ManifestEntry("../a"),
            ManifestEntry("z"),
            ManifestEntry("m", kind="symlink", link_target="/x"),
        ]
        policy = ManifestPolicy(max_member_size=5, max_total_size=1)
        first = validate_manifest(entries, policy)
        second = validate_manifest(list(entries), policy)
        self.assertEqual(first, second)
        self.assertEqual(list(first.issues), sorted(first.issues))
        self.assertEqual(
            codes(first),
            [
                (ARCHIVE, TOTAL_TOO_LARGE),
                ("../a", TRAVERSAL),
                ("m", SYMLINK_FORBIDDEN),
                ("z", DUPLICATE),
                ("z", MEMBER_TOO_LARGE),
            ],
        )

    def test_rejects_malformed_inputs(self) -> None:
        bad_inputs = [
            "a/b",
            b"a/b",
            {"name": "a"},
            [{"name": "a", "size": -5}],
            [{"size": 1}],
            [42],
        ]
        for entries in bad_inputs:
            with self.subTest(entries=entries), self.assertRaises(ManifestError):
                validate_manifest(entries)  # type: ignore[arg-type]

    def test_rejects_wrong_policy_type(self) -> None:
        with self.assertRaises(ManifestError):
            validate_manifest([], {"max_members": 1})  # type: ignore[arg-type]


class AssertSafeManifestTest(unittest.TestCase):
    def test_returns_report_when_safe(self) -> None:
        report = assert_safe_manifest([ManifestEntry("a", size=3)])
        self.assertEqual((report.ok, report.total_size), (True, 3))

    def test_raises_with_report_when_unsafe(self) -> None:
        with self.assertRaises(UnsafeManifestError) as caught:
            assert_safe_manifest([ManifestEntry("../x")])
        self.assertEqual(
            caught.exception.report.issues,
            (ManifestIssue("../x", TRAVERSAL, "'../x' escapes the archive root"),),
        )
        self.assertIn("traversal", str(caught.exception))
        self.assertIsInstance(caught.exception, ManifestError)


if __name__ == "__main__":
    unittest.main()
