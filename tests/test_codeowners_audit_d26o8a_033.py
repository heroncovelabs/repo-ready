import unittest

from repo_ready.codeowners_audit_d26o8a_033 import (
    CodeownersRule,
    InvalidOwner,
    audit_coverage,
    match_path,
    parse_codeowners,
    resolve_file_owners,
)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners("# top\n\n*.py @py  # trailing\n/docs/ @org/docs\n")
        self.assertEqual(
            rules,
            (
                CodeownersRule(3, "*.py", ("@py",)),
                CodeownersRule(4, "/docs/", ("@org/docs",)),
            ),
        )


class TestMatching(unittest.TestCase):
    def test_anchored_and_unanchored(self) -> None:
        self.assertTrue(match_path("build", "a/build/x.o"))
        self.assertTrue(match_path("/build", "build/x.o"))
        self.assertFalse(match_path("/build", "a/build/x.o"))
        self.assertFalse(match_path("src/app", "lib/src/app/x.py"))

    def test_directory_prefix(self) -> None:
        self.assertTrue(match_path("docs/", "a/docs/guide/x.md"))
        self.assertFalse(match_path("docs/", "docs"))

    def test_globs(self) -> None:
        self.assertTrue(match_path("*.js", "web/app.js"))
        self.assertTrue(match_path("docs/*", "docs/a.md"))
        self.assertFalse(match_path("docs/*", "docs/sub/a.md"))
        self.assertTrue(match_path("src/**/test_?.py", "src/a/b/test_1.py"))

    def test_rejects_paths_outside_repository(self) -> None:
        for path in ("/etc/passwd", "../x"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                match_path("*", path)


class TestResolve(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @all\n*.py @py\n/src/ @src\n"
        result = resolve_file_owners(content, ["src/a.py", "b.py", "README", "./b.py"])
        self.assertEqual(
            list(result.items()),
            [("README", ("@all",)), ("b.py", ("@py",)), ("src/a.py", ("@src",))],
        )

    def test_order_reversal_changes_winner(self) -> None:
        result = resolve_file_owners("/src/ @src\n*.py @py\n", ["src/a.py"])
        self.assertEqual(result, {"src/a.py": ("@py",)})


class TestAudit(unittest.TestCase):
    def test_unowned_counts_and_percentage(self) -> None:
        content = "*.py @b @a @a\n/docs/ @a\n/docs/private/\n"
        report = audit_coverage(content, ["x.py", "docs/a.md", "docs/private/k", "LICENSE"])
        self.assertEqual(report.unowned, ("LICENSE", "docs/private/k"))
        self.assertEqual(report.owner_file_counts, (("@a", 2), ("@b", 1)))
        self.assertEqual((report.total_files, report.owned_files), (4, 2))
        self.assertEqual(report.coverage_percent, 50.0)

    def test_percentage_is_rounded(self) -> None:
        report = audit_coverage("*.py @a\n", iter(["a.py", "b.py", "c"]))
        self.assertEqual(report.coverage_percent, 66.67)

    def test_dead_rules(self) -> None:
        content = "/src/app.py @old\n/unused @x\n*.py @new\n"
        report = audit_coverage(content, ["src/app.py"])
        self.assertEqual(report.dead_rules, (CodeownersRule(1, "/src/app.py", ("@old",)),))

    def test_invalid_owners_are_reported_and_line_skipped(self) -> None:
        report = audit_coverage("* @ok\n*.py nobody @-bad\n", ["a.py"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(2, "nobody"), InvalidOwner(2, "@-bad")),
        )
        self.assertEqual(report.file_owners, (("a.py", ("@ok",)),))

    def test_empty_file_list(self) -> None:
        report = audit_coverage("* @a\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_file_counts, ())
        self.assertEqual(report.dead_rules, ())


if __name__ == "__main__":
    unittest.main()
