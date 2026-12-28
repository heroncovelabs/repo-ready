import unittest

from repo_ready.d28d_tar_manifest_144 import (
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
    return [(v.name, v.code) for v in report.violations]


class HappyPathTests(unittest.TestCase):
    def test_empty_input_is_ok(self) -> None:
        report = validate_manifest([])
        self.assertEqual(report, ManifestReport(names=(), total_size=0, violations=()))
        self.assertTrue(report.ok)

    def test_clean_manifest(self) -> None:
        report = validate_manifest(
            [
                MemberRecord("pkg/", kind="dir"),
                MemberRecord("pkg/a.txt", size=10),
                {"name": "./pkg/b.txt", "size": 5},
            ],
            ManifestPolicy(max_member_size=10, max_total_size=15),
        )
        self.assertTrue(report.ok)
        self.assertEqual(report.names, ("pkg", "pkg/a.txt", "pkg/b.txt"))
        self.assertEqual(report.total_size, 15)

    def test_accepts_generator(self) -> None:
        report = validate_manifest(MemberRecord(f"f{i}", size=1) for i in range(3))
        self.assertEqual(report.names, ("f0", "f1", "f2"))
        self.assertEqual(report.total_size, 3)

    def test_normalize_name(self) -> None:
        self.assertEqual(normalize_name("./a//b/./c/"), "a/b/c")
        self.assertEqual(normalize_name("a\\b"), "a/b")
        self.assertEqual(normalize_name("./"), "")


class TraversalTests(unittest.TestCase):
    def test_parent_component(self) -> None:
        report = validate_manifest([MemberRecord("a/../../etc/passwd")])
        self.assertEqual(codes(report), [("a/../../etc/passwd", "traversal")])
        self.assertFalse(report.ok)

    def test_backslash_parent_component(self) -> None:
        self.assertEqual(codes(validate_manifest([MemberRecord("a\\..\\b")])), [("a/../b", "traversal")])

    def test_dotdot_inside_name_is_fine(self) -> None:
        self.assertTrue(validate_manifest([MemberRecord("a/..b/c..")]).ok)

    def test_absolute_paths(self) -> None:
        report = validate_manifest(
            [MemberRecord("/etc/passwd"), MemberRecord("\\x"), MemberRecord("C:evil")]
        )
        self.assertEqual(
            codes(report),
            [("C:evil", "absolute"), ("etc/passwd", "absolute"), ("x", "absolute")],
        )

    def test_absolute_and_traversal_both_reported(self) -> None:
        report = validate_manifest([MemberRecord("/../x")])
        self.assertEqual(codes(report), [("../x", "absolute"), ("../x", "traversal")])


class LinkTests(unittest.TestCase):
    def test_links_rejected_by_default(self) -> None:
        report = validate_manifest(
            [
                MemberRecord("s", kind="symlink", linkname="t"),
                MemberRecord("h", kind="hardlink", linkname="t"),
            ]
        )
        self.assertEqual(codes(report), [("h", "symlink"), ("s", "symlink")])

    def test_allowed_link_inside_root(self) -> None:
        policy = ManifestPolicy(allow_links=True)
        report = validate_manifest(
            [
                MemberRecord("a/b/s", kind="symlink", linkname="../c"),
                MemberRecord("h", kind="hardlink", linkname="a/c"),
            ],
            policy,
        )
        self.assertTrue(report.ok)

    def test_allowed_symlink_escaping_root(self) -> None:
        policy = ManifestPolicy(allow_links=True)
        report = validate_manifest(
            [
                MemberRecord("a/s", kind="symlink", linkname="../../x"),
                MemberRecord("b", kind="symlink", linkname="/etc/passwd"),
            ],
            policy,
        )
        self.assertEqual(codes(report), [("a/s", "link_escape"), ("b", "link_escape")])

    def test_hardlink_resolves_from_root(self) -> None:
        policy = ManifestPolicy(allow_links=True)
        report = validate_manifest([MemberRecord("a/b/h", kind="hardlink", linkname="../x")], policy)
        self.assertEqual(codes(report), [("a/b/h", "link_escape")])


class SizeBudgetTests(unittest.TestCase):
    def test_member_size_boundary(self) -> None:
        policy = ManifestPolicy(max_member_size=100)
        self.assertTrue(validate_manifest([MemberRecord("a", size=100)], policy).ok)
        report = validate_manifest([MemberRecord("a", size=101)], policy)
        self.assertEqual(
            report.violations, (Violation("a", "member_too_large", "101 bytes exceeds 100"),)
        )

    def test_zero_limits(self) -> None:
        policy = ManifestPolicy(max_member_size=0, max_total_size=0)
        self.assertTrue(validate_manifest([MemberRecord("a"), MemberRecord("d", kind="dir")], policy).ok)
        self.assertEqual(
            codes(validate_manifest([MemberRecord("a", size=1)], policy)),
            [("a", "member_too_large"), ("a", "total_too_large")],
        )

    def test_total_budget_reported_once_at_crossing_member(self) -> None:
        policy = ManifestPolicy(max_total_size=10)
        report = validate_manifest(
            [MemberRecord("a", size=6), MemberRecord("b", size=5), MemberRecord("c", size=5)],
            policy,
        )
        self.assertEqual(
            report.violations, (Violation("b", "total_too_large", "running total 11 exceeds 10"),)
        )
        self.assertEqual(report.total_size, 16)

    def test_total_budget_boundary(self) -> None:
        policy = ManifestPolicy(max_total_size=10)
        report = validate_manifest([MemberRecord("a", size=4), MemberRecord("b", size=6)], policy)
        self.assertTrue(report.ok)


class DuplicateTests(unittest.TestCase):
    def test_duplicates_after_normalisation(self) -> None:
        report = validate_manifest(
            [MemberRecord("a/b"), MemberRecord("./a//b"), MemberRecord("a/b/"), MemberRecord("c")]
        )
        self.assertEqual(codes(report), [("a/b", "duplicate"), ("a/b", "duplicate")])
        self.assertEqual(report.names, ("a/b", "a/b", "a/b", "c"))

    def test_dir_and_file_with_same_name(self) -> None:
        report = validate_manifest([MemberRecord("x/", kind="dir"), MemberRecord("x")])
        self.assertEqual(codes(report), [("x", "duplicate")])


class OrderingTests(unittest.TestCase):
    def test_violations_sorted_and_deterministic(self) -> None:
        records = [
            MemberRecord("z", size=50),
            MemberRecord("/m"),
            MemberRecord("b", kind="symlink", linkname="z"),
            MemberRecord("z"),
        ]
        policy = ManifestPolicy(max_member_size=10)
        first = validate_manifest(records, policy)
        second = validate_manifest(list(reversed(records)), policy)
        self.assertEqual(
            codes(first),
            [("b", "symlink"), ("m", "absolute"), ("z", "duplicate"), ("z", "member_too_large")],
        )
        self.assertEqual(first.violations, second.violations)


class InvalidInputTests(unittest.TestCase):
    def test_bad_member_records(self) -> None:
        cases = [
            dict(name=""),
            dict(name=7),
            dict(name="a\x00b"),
            dict(name="a", size=-1),
            dict(name="a", size=True),
            dict(name="a", size=1.5),
            dict(name="a", kind="fifo"),
            dict(name="d", kind="dir", size=1),
            dict(name="s", kind="symlink"),
            dict(name="s", kind="symlink", linkname=""),
            dict(name="s", kind="symlink", linkname="a\x00"),
            dict(name="f", linkname="t"),
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ManifestError):
                MemberRecord(**kwargs)

    def test_parse_record(self) -> None:
        self.assertEqual(
            parse_record({"name": "s", "kind": "symlink", "linkname": "t"}),
            MemberRecord("s", kind="symlink", linkname="t"),
        )
        for bad in ({}, {"name": "a", "mode": 0o644}, ["name"]):
            with self.subTest(bad=bad), self.assertRaises(ManifestError):
                parse_record(bad)  # type: ignore[arg-type]

    def test_bad_policy(self) -> None:
        for kwargs in (
            dict(max_member_size=-1),
            dict(max_total_size="10"),
            dict(max_total_size=False),
            dict(allow_links=1),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ManifestError):
                ManifestPolicy(**kwargs)

    def test_bad_validate_arguments(self) -> None:
        with self.assertRaises(ManifestError):
            validate_manifest("abc")  # type: ignore[arg-type]
        with self.assertRaises(ManifestError):
            validate_manifest({"name": "a"})  # type: ignore[arg-type]
        with self.assertRaises(ManifestError):
            validate_manifest([], policy={"max_member_size": 1})  # type: ignore[arg-type]
        with self.assertRaises(ManifestError):
            validate_manifest([MemberRecord("a"), 42])  # type: ignore[list-item]

    def test_name_without_components(self) -> None:
        for name in ("/", "./", "."):
            with self.subTest(name=name), self.assertRaises(ManifestError):
                validate_manifest([MemberRecord(name)])

    def test_manifest_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(ManifestError, ValueError))


if __name__ == "__main__":
    unittest.main()
