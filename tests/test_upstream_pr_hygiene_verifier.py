import unittest

from repo_ready.upstream_pr_hygiene_verifier import (
    HygieneIssue,
    PrFile,
    verify_pr,
)

CLEAN_TITLE = "fix(parser): handle empty input"


def codes(issues: list[HygieneIssue]) -> list[str]:
    return [issue.code for issue in issues]


class TestVerifyPr(unittest.TestCase):
    def test_clean_pr_has_no_issues(self) -> None:
        files = [PrFile("src/app.py", 10, 2, False), PrFile("tests/test_app.py", 20, 0, False)]
        self.assertEqual(verify_pr(files, CLEAN_TITLE), [])

    def test_limits_are_inclusive(self) -> None:
        files = [PrFile(f"src/m{i}.py", 40, 0, False) for i in range(10)]
        self.assertEqual(verify_pr(files, CLEAN_TITLE), [])

    def test_too_many_files(self) -> None:
        files = [PrFile(f"src/m{i}.py", 1, 0, False) for i in range(3)]
        self.assertEqual(
            verify_pr(files, CLEAN_TITLE, max_files=2),
            [HygieneIssue("too_many_files", "")],
        )

    def test_too_many_lines_counts_added_and_removed(self) -> None:
        files = [PrFile("src/app.py", 300, 101, False)]
        self.assertEqual(verify_pr(files, CLEAN_TITLE), [HygieneIssue("too_many_lines", "")])
        self.assertEqual(
            verify_pr([PrFile("src/app.py", 5, 6, False)], CLEAN_TITLE, max_changed_lines=10),
            [HygieneIssue("too_many_lines", "")],
        )

    def test_generated_file_patterns(self) -> None:
        for path in ("poetry.lock", "web/yarn.lock", "dist/app.js", "pkg/dist/index.js", "static/app.min.js"):
            with self.subTest(path=path):
                self.assertEqual(
                    verify_pr([PrFile(path, 1, 0, False)], CLEAN_TITLE),
                    [HygieneIssue("generated_file_committed", path)],
                )

    def test_generated_flag_marks_file(self) -> None:
        files = [PrFile("src/schema_pb2.py", 1, 0, True)]
        self.assertEqual(
            verify_pr(files, CLEAN_TITLE),
            [HygieneIssue("generated_file_committed", "src/schema_pb2.py")],
        )

    def test_source_files_are_not_generated(self) -> None:
        files = [PrFile("src/distance.py", 1, 0, False), PrFile("docs/lockfiles.md", 1, 0, False)]
        self.assertEqual(verify_pr(files, CLEAN_TITLE), [])

    def test_empty_title(self) -> None:
        for title in ("", "   "):
            with self.subTest(title=title):
                self.assertEqual(verify_pr([], title), [HygieneIssue("empty_title", "")])

    def test_non_conventional_title(self) -> None:
        for title in (
            "Fix the parser",
            "fix: missing scope",
            "fix(): empty scope",
            "fix(parser):no space",
            "fix(parser): ",
            "oops(parser): unknown type",
            "Fix(parser): capitalised type",
        ):
            with self.subTest(title=title):
                self.assertEqual(
                    verify_pr([], title), [HygieneIssue("non_conventional_title", "")]
                )

    def test_conventional_titles_accepted(self) -> None:
        for title in ("feat(cli): add flag", "docs(readme): typo", "refactor(core)!: drop py38"):
            with self.subTest(title=title):
                self.assertEqual(verify_pr([], title), [])

    def test_issues_sorted_by_code_then_path(self) -> None:
        files = [
            PrFile("zeta/dist/b.js", 200, 0, False),
            PrFile("alpha.min.js", 150, 0, False),
            PrFile("src/app.py", 100, 0, False),
        ]
        issues = verify_pr(files, "update stuff", max_files=2)
        self.assertEqual(
            issues,
            [
                HygieneIssue("generated_file_committed", "alpha.min.js"),
                HygieneIssue("generated_file_committed", "zeta/dist/b.js"),
                HygieneIssue("non_conventional_title", ""),
                HygieneIssue("too_many_files", ""),
                HygieneIssue("too_many_lines", ""),
            ],
        )
        self.assertEqual(codes(issues), sorted(codes(issues)))

    def test_deterministic(self) -> None:
        files = [PrFile("b.lock", 500, 0, False), PrFile("a.lock", 1, 0, False)]
        self.assertEqual(verify_pr(files, ""), verify_pr(list(reversed(files)), ""))


if __name__ == "__main__":
    unittest.main()
