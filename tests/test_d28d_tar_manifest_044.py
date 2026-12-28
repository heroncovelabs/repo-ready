import unittest

from repo_ready.d28d_tar_manifest_044 import (
    ManifestError,
    ManifestPolicy,
    ManifestReport,
    MemberRecord,
    Violation,
    normalize_name,
    parse_record,
    validate_manifest,
)


def codes(report: ManifestReport) -> list[tuple[str, str]]:
    return [(v.path, v.code) for v in report.violations]


class NormalizeNameTests(unittest.TestCase):
    def test_strips_dot_and_redundant_separators(self):
        self.assertEqual(normalize_name("./a//b/./c/"), "a/b/c")

    def test_rejects_unsafe_names(self):
        for name in ("", ".", "./", "/etc/passwd", "../x", "a/../../b", "a/..", "C:/x", "c:x", "a\\b", "a\0b"):
            with self.subTest(name=name):
                self.assertIsNone(normalize_name(name))

    def test_dotted_names_that_are_not_traversal_are_safe(self):
        self.assertEqual(normalize_name("..hidden/...txt"), "..hidden/...txt")


class ValidateManifestHappyPathTests(unittest.TestCase):
    def test_empty_input_is_ok(self):
        report = validate_manifest([])
        self.assertEqual(report, ManifestReport(members=(), total_size=0, violations=()))
        self.assertTrue(report.ok)

    def test_clean_manifest_sorted_members_and_total(self):
        report = validate_manifest(
            [
                {"name": "pkg/z.txt", "size": 3},
                {"name": "pkg/", "size": 0, "kind": "dir"},
                MemberRecord("pkg/a.txt", 4),
            ]
        )
        self.assertTrue(report.ok)
        self.assertEqual(report.members, ("pkg", "pkg/a.txt", "pkg/z.txt"))
        self.assertEqual(report.total_size, 7)

    def test_allowed_symlink_inside_root(self):
        policy = ManifestPolicy(allow_symlinks=True)
        records = [{"name": "a/b/link", "size": 0, "kind": "symlink", "link_target": "../c.txt"}]
        self.assertTrue(validate_manifest(records, policy).ok)

    def test_hardlink_inside_root_is_ok(self):
        records = [{"name": "a/link", "size": 0, "kind": "hardlink", "link_target": "b/file"}]
        self.assertTrue(validate_manifest(records).ok)

    def test_accepts_tuple_input_and_is_deterministic(self):
        records = ({"name": "b", "size": 1}, {"name": "/a", "size": 1}, {"name": "b", "size": 1})
        self.assertEqual(validate_manifest(records), validate_manifest(list(records)))


class ValidateManifestViolationTests(unittest.TestCase):
    def test_traversal_and_absolute_paths(self):
        report = validate_manifest([{"name": "../evil", "size": 1}, {"name": "/abs", "size": 1}])
        self.assertFalse(report.ok)
        self.assertEqual(codes(report), [("../evil", "unsafe_path"), ("/abs", "unsafe_path")])
        self.assertEqual(report.members, ())
        self.assertEqual(report.total_size, 0)

    def test_symlink_forbidden_by_default(self):
        report = validate_manifest([{"name": "l", "size": 0, "kind": "symlink", "link_target": "x"}])
        self.assertEqual(codes(report), [("l", "symlink")])

    def test_symlink_escaping_root(self):
        policy = ManifestPolicy(allow_symlinks=True)
        for target in ("../../x", "/etc/passwd", "../..", "a\\b", "C:/x"):
            with self.subTest(target=target):
                records = [{"name": "dir/l", "size": 0, "kind": "symlink", "link_target": target}]
                self.assertEqual(codes(validate_manifest(records, policy)), [("dir/l", "unsafe_link")])

    def test_hardlink_escaping_root_even_without_symlink_permission(self):
        records = [{"name": "a/l", "size": 0, "kind": "hardlink", "link_target": "../x"}]
        self.assertEqual(codes(validate_manifest(records)), [("a/l", "unsafe_link")])

    def test_duplicates_after_normalization(self):
        report = validate_manifest(
            [{"name": "a/b", "size": 1}, {"name": "./a/b", "size": 1}, {"name": "a//b", "size": 1}]
        )
        self.assertEqual(codes(report), [("./a/b", "duplicate"), ("a//b", "duplicate")])
        self.assertEqual(report.members, ("a/b",))
        self.assertEqual(report.total_size, 1)

    def test_member_size_boundary(self):
        policy = ManifestPolicy(max_member_size=10)
        self.assertTrue(validate_manifest([{"name": "a", "size": 10}], policy).ok)
        report = validate_manifest([{"name": "a", "size": 11}], policy)
        self.assertEqual(codes(report), [("a", "member_too_large")])

    def test_total_size_boundary_reported_once(self):
        policy = ManifestPolicy(max_total_size=10)
        self.assertTrue(validate_manifest([{"name": "a", "size": 5}, {"name": "b", "size": 5}], policy).ok)
        report = validate_manifest(
            [{"name": "a", "size": 5}, {"name": "b", "size": 6}, {"name": "c", "size": 1}], policy
        )
        self.assertEqual(codes(report), [("b", "total_too_large")])
        self.assertEqual(report.total_size, 12)

    def test_zero_limits(self):
        policy = ManifestPolicy(max_member_size=0, max_total_size=0, max_members=0)
        self.assertTrue(validate_manifest([], policy).ok)
        report = validate_manifest([{"name": "a", "size": 0}], policy)
        self.assertEqual(codes(report), [("", "too_many_members")])

    def test_member_count_boundary(self):
        policy = ManifestPolicy(max_members=2)
        self.assertTrue(validate_manifest([{"name": "a", "size": 0}, {"name": "b", "size": 0}], policy).ok)
        report = validate_manifest([{"name": n, "size": 0} for n in "abc"], policy)
        self.assertEqual(
            report.violations, (Violation("", "too_many_members", "3 members exceed limit 2"),)
        )

    def test_violations_sorted_by_path_then_code(self):
        policy = ManifestPolicy(max_member_size=1, max_total_size=1)
        report = validate_manifest(
            [{"name": "z", "size": 2}, {"name": "../a", "size": 0}, {"name": "m", "size": 0}], policy
        )
        self.assertEqual(
            codes(report),
            [("../a", "unsafe_path"), ("z", "member_too_large"), ("z", "total_too_large")],
        )


class MalformedInputTests(unittest.TestCase):
    def test_malformed_records_raise(self):
        bad_records = [
            "a",
            None,
            {"size": 1},
            {"name": "a"},
            {"name": "a", "size": 1, "extra": True},
            {"name": 5, "size": 1},
            {"name": "a", "size": -1},
            {"name": "a", "size": 1.5},
            {"name": "a", "size": True},
            {"name": "a", "size": 1, "kind": "fifo"},
            {"name": "a", "size": 0, "kind": "symlink"},
            {"name": "a", "size": 0, "kind": "symlink", "link_target": ""},
            {"name": "a", "size": 1, "link_target": "b"},
        ]
        for record in bad_records:
            with self.subTest(record=record):
                with self.assertRaises(ManifestError):
                    validate_manifest([record])

    def test_records_must_be_a_sequence(self):
        for records in ("abc", b"abc", {"name": "a", "size": 1}, None, iter([])):
            with self.subTest(records=records):
                with self.assertRaises(ManifestError):
                    validate_manifest(records)  # type: ignore[arg-type]

    def test_policy_must_be_valid(self):
        with self.assertRaises(ManifestError):
            validate_manifest([], policy={"max_members": 1})  # type: ignore[arg-type]
        for kwargs in ({"max_member_size": -1}, {"max_total_size": "1"}, {"max_members": False}, {"allow_symlinks": 1}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ManifestError):
                    ManifestPolicy(**kwargs)

    def test_manifest_error_is_value_error(self):
        self.assertTrue(issubclass(ManifestError, ValueError))

    def test_parse_record_passes_through_member_record(self):
        record = MemberRecord("a", 1)
        self.assertIs(parse_record(record), record)
        self.assertEqual(parse_record({"name": "a", "size": 1}), record)


if __name__ == "__main__":
    unittest.main()
