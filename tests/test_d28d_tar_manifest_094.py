import dataclasses
import unittest

from repo_ready.d28d_tar_manifest_094 import (
    ManifestError,
    ManifestPolicy,
    ManifestReport,
    MemberRecord,
    Violation,
    normalize_member_path,
    parse_member,
    validate_manifest,
)


def codes(report: ManifestReport) -> list[tuple[str, str]]:
    return [(v.path, v.code) for v in report.violations]


class NormalizeTests(unittest.TestCase):
    def test_collapses_separators_and_dots(self) -> None:
        self.assertEqual(normalize_member_path("./a//b/./c/"), "a/b/c")

    def test_backslashes_are_separators(self) -> None:
        self.assertEqual(normalize_member_path("a\\b\\c"), "a/b/c")

    def test_keeps_parent_components(self) -> None:
        self.assertEqual(normalize_member_path("a/../b"), "a/../b")

    def test_root_normalizes_to_dot(self) -> None:
        self.assertEqual(normalize_member_path("./"), ".")


class HappyPathTests(unittest.TestCase):
    def test_empty_manifest_is_ok(self) -> None:
        report = validate_manifest([])
        self.assertTrue(report.ok)
        self.assertEqual(report.members, ())
        self.assertEqual(report.violations, ())
        self.assertEqual(report.total_bytes, 0)

    def test_clean_manifest(self) -> None:
        report = validate_manifest(
            [
                {"path": "pkg/", "kind": "dir"},
                {"path": "pkg/a.txt", "size": 3},
                MemberRecord("pkg/b.txt", 4),
            ]
        )
        self.assertTrue(report.ok)
        self.assertEqual(report.total_bytes, 7)

    def test_accepts_generator(self) -> None:
        report = validate_manifest({"path": f"f{i}", "size": i} for i in range(3))
        self.assertEqual(report.total_bytes, 3)

    def test_members_sorted_by_normalized_path_stable(self) -> None:
        report = validate_manifest(
            [{"path": "b"}, {"path": "./a", "size": 1}, {"path": "a", "size": 2}, {"path": "c"}]
        )
        self.assertEqual([m.path for m in report.members], ["./a", "a", "b", "c"])

    def test_deterministic_across_runs(self) -> None:
        records = [{"path": "/x"}, {"path": "../y"}, {"path": "z"}, {"path": "z"}]
        self.assertEqual(validate_manifest(records), validate_manifest(list(records)))

    def test_allowed_symlink_inside_root(self) -> None:
        policy = ManifestPolicy(allow_symlinks=True)
        report = validate_manifest(
            [
                {"path": "a/b/link", "kind": "symlink", "target": "../c"},
                {"path": "top", "kind": "symlink", "target": "a/./b"},
            ],
            policy,
        )
        self.assertTrue(report.ok)


class TraversalTests(unittest.TestCase):
    def test_absolute_paths(self) -> None:
        report = validate_manifest([{"path": "/etc/passwd"}, {"path": "C:/x"}, {"path": "\\\\host\\s"}])
        self.assertEqual(
            codes(report),
            [("/etc/passwd", "absolute"), ("C:/x", "absolute"), ("\\\\host\\s", "absolute")],
        )

    def test_parent_components(self) -> None:
        report = validate_manifest([{"path": "../evil"}, {"path": "a/../../b"}, {"path": "a\\..\\b"}])
        self.assertEqual(
            codes(report),
            [("../evil", "traversal"), ("a/../../b", "traversal"), ("a\\..\\b", "traversal")],
        )

    def test_dotdot_inside_name_is_fine(self) -> None:
        self.assertTrue(validate_manifest([{"path": "a/..b/c.."}]).ok)

    def test_absolute_and_traversal_both_reported(self) -> None:
        report = validate_manifest([{"path": "/../x"}])
        self.assertEqual(codes(report), [("/../x", "absolute"), ("/../x", "traversal")])


class SymlinkTests(unittest.TestCase):
    def test_symlinks_forbidden_by_default(self) -> None:
        report = validate_manifest([{"path": "l", "kind": "symlink", "target": "x"}])
        self.assertEqual(codes(report), [("l", "symlink")])
        self.assertIn("'x'", report.violations[0].detail)

    def test_escaping_symlinks(self) -> None:
        policy = ManifestPolicy(allow_symlinks=True)
        report = validate_manifest(
            [
                {"path": "a/l1", "kind": "symlink", "target": "../../x"},
                {"path": "l2", "kind": "symlink", "target": "/etc"},
                {"path": "l3", "kind": "symlink", "target": "d/../../x"},
            ],
            policy,
        )
        self.assertEqual(
            codes(report),
            [("a/l1", "symlink_escape"), ("l2", "symlink_escape"), ("l3", "symlink_escape")],
        )

    def test_symlink_to_root_boundary(self) -> None:
        policy = ManifestPolicy(allow_symlinks=True)
        report = validate_manifest([{"path": "a/l", "kind": "symlink", "target": ".."}], policy)
        self.assertTrue(report.ok)


class SizeBudgetTests(unittest.TestCase):
    def test_member_limit_boundary(self) -> None:
        policy = ManifestPolicy(max_member_bytes=10)
        report = validate_manifest([{"path": "ok", "size": 10}, {"path": "big", "size": 11}], policy)
        self.assertEqual(codes(report), [("big", "member_too_large")])

    def test_zero_member_limit(self) -> None:
        policy = ManifestPolicy(max_member_bytes=0)
        report = validate_manifest([{"path": "empty"}, {"path": "one", "size": 1}], policy)
        self.assertEqual(codes(report), [("one", "member_too_large")])

    def test_total_limit_reported_once_at_crossing_member(self) -> None:
        policy = ManifestPolicy(max_total_bytes=10)
        report = validate_manifest(
            [{"path": "a", "size": 6}, {"path": "b", "size": 4}, {"path": "c", "size": 1}, {"path": "d", "size": 5}],
            policy,
        )
        self.assertEqual(codes(report), [("c", "total_too_large")])
        self.assertEqual(report.total_bytes, 16)

    def test_total_exactly_at_limit_is_ok(self) -> None:
        policy = ManifestPolicy(max_total_bytes=10)
        self.assertTrue(validate_manifest([{"path": "a", "size": 10}], policy).ok)

    def test_member_count_limit(self) -> None:
        policy = ManifestPolicy(max_members=2)
        self.assertTrue(validate_manifest([{"path": "a"}, {"path": "b"}], policy).ok)
        report = validate_manifest([{"path": "a"}, {"path": "b"}, {"path": "c"}, {"path": "d"}], policy)
        self.assertEqual(codes(report), [("c", "too_many_members")])


class DuplicateTests(unittest.TestCase):
    def test_exact_duplicate(self) -> None:
        report = validate_manifest([{"path": "a"}, {"path": "a"}])
        self.assertEqual(codes(report), [("a", "duplicate")])

    def test_duplicate_after_normalization(self) -> None:
        report = validate_manifest([{"path": "d/", "kind": "dir"}, {"path": "./d", "kind": "dir"}, {"path": "d\\"}])
        self.assertEqual(codes(report), [("./d", "duplicate"), ("d\\", "duplicate")])

    def test_case_differs_is_not_duplicate(self) -> None:
        self.assertTrue(validate_manifest([{"path": "A"}, {"path": "a"}]).ok)


class InvalidInputTests(unittest.TestCase):
    def test_bad_records(self) -> None:
        bad = [
            {},
            {"path": ""},
            {"path": 3},
            {"path": "a\x00b"},
            {"path": "a", "size": -1},
            {"path": "a", "size": 1.5},
            {"path": "a", "size": True},
            {"path": "a", "size": "1"},
            {"path": "a", "kind": "fifo"},
            {"path": "a", "kind": ["file"]},
            {"path": "a", "kind": "symlink"},
            {"path": "a", "kind": "symlink", "target": ""},
            {"path": "a", "kind": "symlink", "target": "x\x00"},
            {"path": "a", "target": "x"},
            {"path": "a", "mode": 0o644},
        ]
        for record in bad:
            with self.subTest(record=record):
                with self.assertRaises(ManifestError):
                    validate_manifest([record])

    def test_non_mapping_record(self) -> None:
        with self.assertRaises(ManifestError):
            parse_member(["a", 1])  # type: ignore[arg-type]

    def test_records_must_be_iterable_of_records(self) -> None:
        for records in ("abc", b"abc", {"path": "a"}):
            with self.subTest(records=records):
                with self.assertRaises(ManifestError):
                    validate_manifest(records)  # type: ignore[arg-type]

    def test_bad_policy(self) -> None:
        for kwargs in (
            {"max_member_bytes": -1},
            {"max_total_bytes": 1.0},
            {"max_members": True},
            {"allow_symlinks": 1},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ManifestError):
                    ManifestPolicy(**kwargs)  # type: ignore[arg-type]

    def test_policy_type_checked(self) -> None:
        with self.assertRaises(ManifestError):
            validate_manifest([], {"allow_symlinks": True})  # type: ignore[arg-type]

    def test_manifest_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(ManifestError, ValueError))


class DataclassTests(unittest.TestCase):
    def test_records_are_frozen(self) -> None:
        member = MemberRecord("a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            member.path = "b"  # type: ignore[misc]

    def test_parse_member_passthrough_and_defaults(self) -> None:
        member = MemberRecord("a", 1)
        self.assertIs(parse_member(member), member)
        self.assertEqual(parse_member({"path": "a"}), MemberRecord("a", 0, "file", None))

    def test_violation_fields(self) -> None:
        report = validate_manifest([{"path": "../x"}])
        self.assertEqual(report.violations, (Violation("../x", "traversal", "path contains '..'"),))
        self.assertFalse(report.ok)


if __name__ == "__main__":
    unittest.main()
