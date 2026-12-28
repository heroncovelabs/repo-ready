import dataclasses
import unittest

from repo_ready.d28d_tar_manifest_054 import (
    ARCHIVE_SCOPE,
    PROBLEM_DUPLICATE,
    PROBLEM_LINK,
    PROBLEM_MEMBER_SIZE,
    PROBLEM_TOTAL_SIZE,
    PROBLEM_TRAVERSAL,
    ArchiveReport,
    MemberProblem,
    TarManifestError,
    TarMember,
    validate_members,
)


def check(members, max_member_size=100, max_total_size=1000):
    return validate_members(
        members, max_member_size=max_member_size, max_total_size=max_total_size
    )


def codes(report: ArchiveReport):
    return [(p.name, p.code) for p in report.problems]


class TestHappyPath(unittest.TestCase):
    def test_empty_list_is_ok(self) -> None:
        report = check([])
        self.assertTrue(report.ok)
        self.assertEqual(report, ArchiveReport((), 0, 0))

    def test_regular_members_are_ok(self) -> None:
        report = check([TarMember("pkg/", "dir"), TarMember("pkg/a.txt", size=10)])
        self.assertTrue(report.ok)
        self.assertEqual(report.member_count, 2)
        self.assertEqual(report.total_size, 10)

    def test_default_kind_is_file(self) -> None:
        self.assertEqual(TarMember("a").kind, "file")
        self.assertEqual(TarMember("a").size, 0)

    def test_boundaries_are_inclusive(self) -> None:
        report = check([TarMember("a", size=100), TarMember("b", size=900)], 900, 1000)
        self.assertTrue(report.ok)
        self.assertEqual(report.total_size, 1000)

    def test_zero_budgets_allow_empty_members(self) -> None:
        self.assertTrue(check([TarMember("a", size=0)], 0, 0).ok)

    def test_trailing_slash_does_not_hide_duplicate_dirs(self) -> None:
        report = check([TarMember("d", "dir"), TarMember("d/", "dir")])
        self.assertEqual(codes(report), [("d/", PROBLEM_DUPLICATE)])


class TestTraversal(unittest.TestCase):
    def test_parent_components_are_flagged(self) -> None:
        for name in ("../x", "a/../../x", "a/..", "a\\..\\x"):
            with self.subTest(name=name):
                report = check([TarMember(name)])
                self.assertEqual(codes(report), [(name, PROBLEM_TRAVERSAL)])

    def test_absolute_and_drive_paths_are_flagged(self) -> None:
        for name in ("/etc/passwd", "\\evil", "C:/x", "c:evil"):
            with self.subTest(name=name):
                self.assertEqual(codes(check([TarMember(name)])), [(name, PROBLEM_TRAVERSAL)])

    def test_names_containing_dots_are_safe(self) -> None:
        self.assertTrue(check([TarMember("a..b"), TarMember("./x.txt"), TarMember("..x")]).ok)


class TestLinks(unittest.TestCase):
    def test_symlink_and_hardlink_are_refused(self) -> None:
        report = check([TarMember("l1", "symlink"), TarMember("l2", "hardlink")])
        self.assertEqual(codes(report), [("l1", PROBLEM_LINK), ("l2", PROBLEM_LINK)])
        self.assertEqual(report.problems[0].detail, "symlink members are refused")

    def test_plain_file_is_not_a_link(self) -> None:
        self.assertTrue(check([TarMember("f", "file")]).ok)


class TestSizeBudgets(unittest.TestCase):
    def test_member_over_budget(self) -> None:
        report = check([TarMember("big", size=101)])
        self.assertEqual(codes(report), [("big", PROBLEM_MEMBER_SIZE)])
        self.assertEqual(
            report.problems[0].detail, "101 bytes exceeds the member budget of 100"
        )

    def test_total_over_budget_is_archive_scoped(self) -> None:
        report = check([TarMember("a", size=600), TarMember("b", size=401)], 1000, 1000)
        self.assertEqual(codes(report), [(ARCHIVE_SCOPE, PROBLEM_TOTAL_SIZE)])
        self.assertEqual(report.total_size, 1001)
        self.assertEqual(
            report.problems[0].detail, "1001 bytes exceeds the total budget of 1000"
        )

    def test_both_budgets_reported_sorted(self) -> None:
        report = check([TarMember("z", size=150), TarMember("a", size=950)], 100, 1000)
        self.assertEqual(
            codes(report),
            [
                (ARCHIVE_SCOPE, PROBLEM_TOTAL_SIZE),
                ("a", PROBLEM_MEMBER_SIZE),
                ("z", PROBLEM_MEMBER_SIZE),
            ],
        )

    def test_negative_size_is_rejected(self) -> None:
        with self.assertRaises(TarManifestError):
            TarMember("a", size=-1)

    def test_bad_budgets_are_rejected(self) -> None:
        with self.assertRaises(TarManifestError):
            check([], max_member_size=-1)
        with self.assertRaises(TypeError):
            check([], max_total_size=True)
        with self.assertRaises(TypeError):
            check([], max_member_size=1.5)


class TestDuplicates(unittest.TestCase):
    def test_second_occurrence_is_reported(self) -> None:
        report = check([TarMember("a"), TarMember("b"), TarMember("a")])
        self.assertEqual(codes(report), [("a", PROBLEM_DUPLICATE)])
        self.assertEqual(report.member_count, 3)

    def test_triplicate_reports_twice(self) -> None:
        report = check([TarMember("a")] * 3)
        self.assertEqual(codes(report), [("a", PROBLEM_DUPLICATE), ("a", PROBLEM_DUPLICATE)])

    def test_case_sensitive_names_are_distinct(self) -> None:
        self.assertTrue(check([TarMember("A"), TarMember("a")]).ok)


class TestOrderingAndCombinations(unittest.TestCase):
    def test_problems_sorted_by_name_then_code(self) -> None:
        report = check(
            [
                TarMember("m", "symlink", size=200),
                TarMember("b/../c"),
                TarMember("b/../c"),
            ],
            100,
            1000,
        )
        self.assertEqual(
            codes(report),
            [
                ("b/../c", PROBLEM_DUPLICATE),
                ("b/../c", PROBLEM_TRAVERSAL),
                ("b/../c", PROBLEM_TRAVERSAL),
                ("m", PROBLEM_LINK),
                ("m", PROBLEM_MEMBER_SIZE),
            ],
        )

    def test_result_is_deterministic(self) -> None:
        members = [TarMember("z", "symlink"), TarMember("../a")]
        self.assertEqual(check(members), check(members))

    def test_report_is_frozen(self) -> None:
        report = check([])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.total_size = 5  # type: ignore[misc]
        self.assertEqual(MemberProblem("a", "x", "y").name, "a")


class TestPathStrings(unittest.TestCase):
    def test_plain_paths_are_regular_files_of_size_zero(self) -> None:
        report = check(["pkg/", "pkg/a.txt"], max_member_size=0, max_total_size=0)
        self.assertTrue(report.ok)
        self.assertEqual(report.member_count, 2)
        self.assertEqual(report.total_size, 0)

    def test_tuple_of_paths_and_mixed_items(self) -> None:
        report = check(("a.txt", TarMember("big", size=500), "b.txt"), 100, 1000)
        self.assertEqual(codes(report), [("big", PROBLEM_MEMBER_SIZE)])
        self.assertEqual(report.total_size, 500)

    def test_traversal_path_string_is_flagged(self) -> None:
        self.assertEqual(codes(check(["ok", "../escape"])), [("../escape", PROBLEM_TRAVERSAL)])

    def test_duplicate_path_strings_are_flagged(self) -> None:
        self.assertEqual(codes(check(["x", "x/"])), [("x/", PROBLEM_DUPLICATE)])

    def test_empty_path_string_is_rejected(self) -> None:
        with self.assertRaises(TarManifestError):
            check(["ok", ""])

    def test_bare_parent_component_is_flagged(self) -> None:
        self.assertEqual(codes(check([".."])), [("..", PROBLEM_TRAVERSAL)])

    def test_findings_are_fully_populated(self) -> None:
        report = check(["/abs", "l", "l", "x" * 3], 2, 5)
        for problem in report.problems:
            self.assertIsInstance(problem.name, str)
            self.assertTrue(problem.name)
            self.assertIsInstance(problem.code, str)
            self.assertTrue(problem.code)
            self.assertIsInstance(problem.detail, str)
            self.assertTrue(problem.detail)


class TestInvalidInputs(unittest.TestCase):
    def test_members_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            check("abc")
        with self.assertRaises(TypeError):
            check(None)  # type: ignore[arg-type]

    def test_members_must_be_records_or_strings(self) -> None:
        with self.assertRaises(TypeError):
            check([b"a.txt"])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            check([None])  # type: ignore[list-item]

    def test_bad_item_after_valid_one_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            check(["fine", 3])  # type: ignore[list-item]

    def test_empty_name_is_rejected(self) -> None:
        with self.assertRaises(TarManifestError):
            TarMember("")

    def test_non_string_name_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            TarMember(b"a")  # type: ignore[arg-type]

    def test_nul_in_name_is_rejected(self) -> None:
        with self.assertRaises(TarManifestError):
            TarMember("a\x00b")

    def test_unknown_kind_is_rejected(self) -> None:
        with self.assertRaises(TarManifestError):
            TarMember("a", "fifo")

    def test_non_int_size_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            TarMember("a", size="10")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            TarMember("a", size=True)


if __name__ == "__main__":
    unittest.main()
