import dataclasses
import unittest

from repo_ready.d28d_tar_manifest_034 import (
    ManifestError,
    ManifestPolicy,
    ManifestReport,
    MemberRecord,
    Violation,
    normalize_member_path,
    validate_manifest,
)


def codes_by_path(report: ManifestReport) -> list[tuple[str, str]]:
    return [(violation.path, violation.code) for violation in report.violations]


class TestMemberRecord(unittest.TestCase):
    def test_defaults_to_empty_file(self) -> None:
        record = MemberRecord("a.txt")
        self.assertEqual((record.size, record.kind, record.link_target), (0, "file", None))

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            MemberRecord("a.txt").size = 3  # type: ignore[misc]

    def test_rejects_malformed_fields(self) -> None:
        bad_kwargs = [
            {"path": 3},
            {"path": None},
            {"path": "a\x00b"},
            {"path": "a", "size": -1},
            {"path": "a", "size": 1.5},
            {"path": "a", "size": True},
            {"path": "a", "size": "10"},
            {"path": "a", "kind": "fifo"},
            {"path": "a", "kind": "symlink"},
            {"path": "a", "kind": "symlink", "link_target": ""},
            {"path": "a", "kind": "hardlink", "link_target": 5},
            {"path": "a", "kind": "symlink", "link_target": "b\x00"},
            {"path": "a", "kind": "file", "link_target": "b"},
            {"path": "a", "kind": "dir", "link_target": "b"},
        ]
        for kwargs in bad_kwargs:
            with self.subTest(kwargs=kwargs), self.assertRaises(ManifestError):
                MemberRecord(**kwargs)

    def test_from_mapping_happy_path(self) -> None:
        record = MemberRecord.from_mapping(
            {"path": "lib/x", "kind": "symlink", "link_target": "y"}
        )
        self.assertEqual(record, MemberRecord("lib/x", 0, "symlink", "y"))
        self.assertEqual(MemberRecord.from_mapping({"path": "a", "size": 4}).size, 4)

    def test_from_mapping_rejects_malformed_rows(self) -> None:
        for row in ({}, {"size": 1}, {"path": "a", "mode": 0o644}, ["a"], "a", None):
            with self.subTest(row=row), self.assertRaises(ManifestError):
                MemberRecord.from_mapping(row)  # type: ignore[arg-type]

    def test_manifest_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(ManifestError, ValueError))


class TestManifestPolicy(unittest.TestCase):
    def test_defaults_are_unlimited_and_disallow_links(self) -> None:
        policy = ManifestPolicy()
        self.assertIsNone(policy.max_member_size)
        self.assertIsNone(policy.max_total_size)
        self.assertIsNone(policy.max_members)
        self.assertFalse(policy.allow_symlinks)
        self.assertFalse(policy.allow_hardlinks)

    def test_zero_limits_are_valid(self) -> None:
        policy = ManifestPolicy(max_member_size=0, max_total_size=0, max_members=0)
        self.assertEqual(policy.max_members, 0)

    def test_rejects_bad_limits(self) -> None:
        bad_kwargs = [
            {"max_member_size": -1},
            {"max_total_size": 1.0},
            {"max_members": "3"},
            {"max_members": False},
            {"allow_symlinks": 1},
            {"allow_hardlinks": None},
        ]
        for kwargs in bad_kwargs:
            with self.subTest(kwargs=kwargs), self.assertRaises(ManifestError):
                ManifestPolicy(**kwargs)


class TestNormalizeMemberPath(unittest.TestCase):
    def test_normalizes_dots_slashes_and_backslashes(self) -> None:
        self.assertEqual(normalize_member_path("./a//b/./c/"), "a/b/c")
        self.assertEqual(normalize_member_path("a\\b\\c"), "a/b/c")
        self.assertEqual(normalize_member_path("/etc/passwd"), "etc/passwd")
        self.assertEqual(normalize_member_path("C:\\x\\y"), "x/y")
        self.assertEqual(normalize_member_path("a/../b"), "a/../b")
        self.assertEqual(normalize_member_path("./"), "")

    def test_rejects_non_strings(self) -> None:
        for bad in (None, b"a", 1, "a\x00"):
            with self.subTest(bad=bad), self.assertRaises(ManifestError):
                normalize_member_path(bad)  # type: ignore[arg-type]


class TestValidateManifestHappyPath(unittest.TestCase):
    def test_empty_manifest_is_ok(self) -> None:
        report = validate_manifest([])
        self.assertEqual(report, ManifestReport(0, 0, ()))
        self.assertTrue(report.ok)
        self.assertEqual(report.codes(), ())

    def test_clean_manifest_is_ok_and_totals_sizes(self) -> None:
        records = [
            MemberRecord("pkg", kind="dir"),
            MemberRecord("pkg/a.py", 10),
            MemberRecord("pkg/b.py", 32),
        ]
        report = validate_manifest(records)
        self.assertTrue(report.ok)
        self.assertEqual(report.member_count, 3)
        self.assertEqual(report.total_size, 42)

    def test_accepts_any_iterable(self) -> None:
        report = validate_manifest(MemberRecord(f"f{i}", 1) for i in range(3))
        self.assertEqual((report.member_count, report.total_size), (3, 3))

    def test_allowed_links_inside_archive_are_ok(self) -> None:
        records = [
            MemberRecord("pkg/lib/a.so", 5),
            MemberRecord("pkg/lib/current", kind="symlink", link_target="a.so"),
            MemberRecord("pkg/bin/tool", kind="symlink", link_target="../lib/a.so"),
            MemberRecord("pkg/copy.so", kind="hardlink", link_target="pkg/lib/a.so"),
        ]
        policy = ManifestPolicy(allow_symlinks=True, allow_hardlinks=True)
        self.assertTrue(validate_manifest(records, policy).ok)


class TestValidateManifestViolations(unittest.TestCase):
    def test_absolute_paths(self) -> None:
        records = [MemberRecord(p) for p in ("/etc/passwd", "\\win", "C:/boot.ini", "d:x")]
        report = validate_manifest(records)
        self.assertEqual(report.codes(), ("absolute_path",))
        self.assertEqual(len(report.violations), 4)

    def test_traversal_paths(self) -> None:
        for path in ("../x", "a/../../x", "a/../b", "a\\..\\..\\x", ".."):
            with self.subTest(path=path):
                report = validate_manifest([MemberRecord(path)])
                self.assertEqual(codes_by_path(report), [(path, "path_traversal")])

    def test_empty_paths(self) -> None:
        for path in ("", ".", "./", "./."):
            with self.subTest(path=path):
                report = validate_manifest([MemberRecord(path)])
                self.assertEqual(report.codes(), ("empty_path",))

    def test_links_rejected_by_default(self) -> None:
        records = [
            MemberRecord("s", kind="symlink", link_target="t"),
            MemberRecord("h", kind="hardlink", link_target="t"),
        ]
        report = validate_manifest(records)
        self.assertEqual(codes_by_path(report), [("h", "hardlink"), ("s", "symlink")])

    def test_each_link_kind_is_toggled_independently(self) -> None:
        records = [
            MemberRecord("s", kind="symlink", link_target="t"),
            MemberRecord("h", kind="hardlink", link_target="t"),
        ]
        report = validate_manifest(records, ManifestPolicy(allow_symlinks=True))
        self.assertEqual(codes_by_path(report), [("h", "hardlink")])
        report = validate_manifest(records, ManifestPolicy(allow_hardlinks=True))
        self.assertEqual(codes_by_path(report), [("s", "symlink")])

    def test_symlink_escapes(self) -> None:
        policy = ManifestPolicy(allow_symlinks=True)
        for target in ("../x", "a/../../x", "/etc/passwd", "C:\\x", "../../..", "\\x"):
            with self.subTest(target=target):
                record = MemberRecord("link", kind="symlink", link_target=target)
                report = validate_manifest([record], policy)
                self.assertEqual(codes_by_path(report), [("link", "link_escape")])

    def test_symlink_resolves_relative_to_its_directory(self) -> None:
        policy = ManifestPolicy(allow_symlinks=True)
        inside = MemberRecord("a/b/link", kind="symlink", link_target="../../x")
        outside = MemberRecord("a/b/link2", kind="symlink", link_target="../../../x")
        report = validate_manifest([inside, outside], policy)
        self.assertEqual(codes_by_path(report), [("a/b/link2", "link_escape")])

    def test_hardlink_resolves_from_archive_root(self) -> None:
        policy = ManifestPolicy(allow_hardlinks=True)
        record = MemberRecord("a/b/h", kind="hardlink", link_target="../x")
        report = validate_manifest([record], policy)
        self.assertEqual(codes_by_path(report), [("a/b/h", "link_escape")])

    def test_link_with_bad_path_reports_only_the_path_problem(self) -> None:
        record = MemberRecord("../s", kind="symlink", link_target="/etc")
        report = validate_manifest([record], ManifestPolicy(allow_symlinks=True))
        self.assertEqual(codes_by_path(report), [("../s", "path_traversal")])

    def test_duplicates_compare_normalized_paths(self) -> None:
        records = [
            MemberRecord("a/b"),
            MemberRecord("./a/b"),
            MemberRecord("a//b/"),
            MemberRecord("a\\b"),
            MemberRecord("A/b"),
        ]
        report = validate_manifest(records)
        self.assertEqual(
            codes_by_path(report),
            [("./a/b", "duplicate"), ("a//b/", "duplicate"), ("a\\b", "duplicate")],
        )
        self.assertIn("record #1 repeats 'a/b' from record #0", report.violations[0].detail)

    def test_duplicate_across_kinds(self) -> None:
        report = validate_manifest([MemberRecord("x", kind="dir"), MemberRecord("x/", 3)])
        self.assertEqual(codes_by_path(report), [("x/", "duplicate")])

    def test_member_size_boundary(self) -> None:
        policy = ManifestPolicy(max_member_size=100)
        records = [MemberRecord("at", 100), MemberRecord("over", 101), MemberRecord("z", 0)]
        report = validate_manifest(records, policy)
        self.assertEqual(codes_by_path(report), [("over", "member_too_large")])
        self.assertEqual(report.violations[0].detail, "101 bytes exceeds limit of 100")

    def test_total_size_boundary(self) -> None:
        records = [MemberRecord("a", 60), MemberRecord("b", 40)]
        self.assertTrue(validate_manifest(records, ManifestPolicy(max_total_size=100)).ok)
        report = validate_manifest(records, ManifestPolicy(max_total_size=99))
        self.assertEqual(codes_by_path(report), [("", "total_size_exceeded")])
        self.assertEqual(report.total_size, 100)

    def test_zero_budgets(self) -> None:
        policy = ManifestPolicy(max_member_size=0, max_total_size=0, max_members=0)
        self.assertTrue(validate_manifest([], policy).ok)
        report = validate_manifest([MemberRecord("a", 1)], policy)
        self.assertEqual(
            report.codes(), ("member_too_large", "too_many_members", "total_size_exceeded")
        )

    def test_member_count_boundary(self) -> None:
        records = [MemberRecord(f"f{i}") for i in range(3)]
        self.assertTrue(validate_manifest(records, ManifestPolicy(max_members=3)).ok)
        report = validate_manifest(records, ManifestPolicy(max_members=2))
        self.assertEqual(codes_by_path(report), [("", "too_many_members")])

    def test_violation_describe(self) -> None:
        self.assertEqual(Violation("a", "duplicate", "x").describe(), "a: duplicate: x")
        self.assertEqual(
            Violation("", "too_many_members", "y").describe(),
            "<archive>: too_many_members: y",
        )


class TestDeterminism(unittest.TestCase):
    def test_violations_are_sorted_regardless_of_input_order(self) -> None:
        records = [
            MemberRecord("z/../x", 5),
            MemberRecord("/abs", 1),
            MemberRecord("m", kind="symlink", link_target="t"),
            MemberRecord("big", 500),
        ]
        policy = ManifestPolicy(max_member_size=100, max_total_size=10)
        forward = validate_manifest(records, policy)
        backward = validate_manifest(list(reversed(records)), policy)
        self.assertEqual(forward.violations, backward.violations)
        self.assertEqual(list(forward.violations), sorted(forward.violations))
        self.assertEqual(
            codes_by_path(forward),
            [
                ("", "total_size_exceeded"),
                ("/abs", "absolute_path"),
                ("big", "member_too_large"),
                ("m", "symlink"),
                ("z/../x", "path_traversal"),
            ],
        )

    def test_repeated_runs_are_identical(self) -> None:
        records = [MemberRecord("a"), MemberRecord("a"), MemberRecord("../b")]
        self.assertEqual(validate_manifest(records), validate_manifest(records))


class TestValidateManifestInvalidInput(unittest.TestCase):
    def test_rejects_non_iterables_and_strings(self) -> None:
        for bad in (None, 5, "a.txt", b"a", {"path": "a"}):
            with self.subTest(bad=bad), self.assertRaises(ManifestError):
                validate_manifest(bad)  # type: ignore[arg-type]

    def test_rejects_non_record_items(self) -> None:
        for bad in ({"path": "a"}, "a", None, ("a", 1)):
            with self.subTest(bad=bad), self.assertRaises(ManifestError) as ctx:
                validate_manifest([MemberRecord("ok"), bad])  # type: ignore[list-item]
            self.assertIn("record #1", str(ctx.exception))

    def test_rejects_bad_policy(self) -> None:
        with self.assertRaises(ManifestError):
            validate_manifest([], {"max_members": 1})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
