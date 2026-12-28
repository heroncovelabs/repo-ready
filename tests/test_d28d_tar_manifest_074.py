import unittest

from repo_ready.d28d_tar_manifest_074 import (
    Budget,
    ManifestReport,
    MemberRecord,
    TarManifestError,
    Violation,
    validate_manifest,
)


def codes(*members: object, budget: Budget | None = None) -> list[str]:
    return [v.code for v in validate_manifest(list(members), budget).violations]


def file(path: str, size: int = 1) -> MemberRecord:
    return MemberRecord(path, size)


class TestRules(unittest.TestCase):
    def test_clean_manifest(self) -> None:
        members = [
            MemberRecord(".", 0, "dir"),
            MemberRecord("pkg/", 0, "dir"),
            {"path": "pkg/a.txt", "size": 3},
            file("./pkg/b.txt", 4),
        ]
        report = validate_manifest(members)
        self.assertTrue(report.ok)
        self.assertEqual(report, ManifestReport(4, 7, ()))

    def test_empty(self) -> None:
        self.assertEqual(validate_manifest([]), ManifestReport(0, 0, ()))
        self.assertTrue(validate_manifest((), Budget(0, 0, 0)).ok)

    def test_traversal_and_absolute(self) -> None:
        for path in ("../a", "a/../b", "a\\..\\b", "a/.."):
            with self.subTest(path=path):
                self.assertEqual(codes(file(path)), ["path_traversal"])
        for path in ("/a", "\\a", "C:\\a", "c:a", "//host/a"):
            with self.subTest(path=path):
                self.assertEqual(codes(file(path)), ["absolute_path"])

    def test_lookalikes_are_not_flagged(self) -> None:
        for path in ("..a", "a..", "a/.../b", "ab:c", "symlink"):
            with self.subTest(path=path):
                self.assertEqual(codes(file(path)), [])

    def test_links(self) -> None:
        for kind in ("symlink", "hardlink"):
            with self.subTest(kind=kind):
                self.assertEqual(codes(MemberRecord("l", 0, kind, "t")), [kind])

    def test_duplicates_use_normalised_paths(self) -> None:
        self.assertEqual(
            codes(file("a/b"), file("./a//b"), file("a\\b")),
            ["duplicate_path", "duplicate_path"],
        )
        self.assertEqual(
            codes(MemberRecord("d", 0, "dir"), MemberRecord("d/", 0, "dir")),
            ["duplicate_path"],
        )
        self.assertEqual(codes(file("a"), file("A")), [])
        self.assertEqual(codes(file("a"), file("/a")), ["absolute_path"])

    def test_budget_boundaries(self) -> None:
        budget = Budget(max_members=2, max_member_size=5, max_total_size=8)
        self.assertEqual(codes(file("a", 5), file("b", 3), budget=budget), [])
        self.assertEqual(codes(file("a", 6), budget=budget), ["member_too_large"])
        self.assertEqual(
            codes(file("a", 5), file("b", 4), budget=budget), ["total_too_large"]
        )
        self.assertEqual(
            codes(file("a", 0), file("b", 0), file("c", 0), budget=budget),
            ["too_many_members"],
        )

    def test_violation_order_is_deterministic(self) -> None:
        members = [file("/../z", 2), file("/../z", 0), file("a", 0)]
        budget = Budget(max_members=2, max_member_size=1, max_total_size=1)
        report = validate_manifest(members, budget)
        self.assertEqual(report, validate_manifest(members, budget))
        self.assertEqual(
            report.violations,
            (
                Violation("absolute_path", 0, "/../z"),
                Violation("path_traversal", 0, "/../z"),
                Violation("member_too_large", 0, "/../z"),
                Violation("absolute_path", 1, "/../z"),
                Violation("path_traversal", 1, "/../z"),
                Violation("duplicate_path", 1, "/../z"),
                Violation("total_too_large"),
                Violation("too_many_members"),
            ),
        )


class TestInvalidInput(unittest.TestCase):
    def test_malformed_records(self) -> None:
        bad: list[object] = [
            None,
            "a",
            {},
            {"path": "a"},
            {"size": 1},
            {"path": "a", "size": 1, "mode": 0},
            {"path": "a", "size": 1, 2: 3},
            {"path": "", "size": 0},
            {"path": "a\0", "size": 0},
            {"path": b"a", "size": 0},
            {"path": ".", "size": 0},
            {"path": "a/", "size": 0},
            {"path": "a/.", "size": 0},
            {"path": "a", "size": -1},
            {"path": "a", "size": -0.004},
            {"path": "a", "size": 1.0},
            {"path": "a", "size": True},
            {"path": "a", "size": 0, "kind": "fifo"},
            {"path": "a", "size": 0, "kind": ["file"]},
            {"path": "a", "size": 1, "kind": "dir"},
            {"path": "a", "size": 0, "kind": "symlink"},
            {"path": "a", "size": 0, "kind": "symlink", "linkname": "b\0"},
            {"path": "a", "size": 0, "linkname": "b"},
            {"path": "a", "size": 0, "linkname": None},
        ]
        for item in bad:
            with self.subTest(item=item):
                with self.assertRaises(TarManifestError):
                    validate_manifest([item])  # type: ignore[list-item]

    def test_error_names_the_member(self) -> None:
        with self.assertRaisesRegex(TarManifestError, "^member 1: size"):
            validate_manifest([file("a"), {"path": "b", "size": -1}])

    def test_bad_containers_and_budgets(self) -> None:
        for members in (None, "a", {"path": "a", "size": 1}, set()):
            with self.subTest(members=members):
                with self.assertRaises(TarManifestError):
                    validate_manifest(members)  # type: ignore[arg-type]
        with self.assertRaises(TarManifestError):
            validate_manifest([], {})  # type: ignore[arg-type]
        for name in ("max_members", "max_member_size", "max_total_size"):
            for value in (-1, 1.5, True, None):
                with self.subTest(name=name, value=value):
                    with self.assertRaises(TarManifestError):
                        Budget(**{name: value})


if __name__ == "__main__":
    unittest.main()
