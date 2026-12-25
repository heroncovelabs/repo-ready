import unittest

from repo_ready.codeowners_audit_d25o1_065 import (
    CodeownersRule,
    InvalidOwner,
    audit_coverage,
    match_path,
    parse_codeowners,
)


class TestParseAndMatch(unittest.TestCase):
    def test_parses_comments(self) -> None:
        self.assertEqual(
            parse_codeowners("# head\n\n*.py @py # tail\n"),
            (CodeownersRule(3, "*.py", ("@py",)),),
        )

    def test_anchored_and_unanchored(self) -> None:
        self.assertTrue(match_path("build/", "src/build/out.o"))
        self.assertFalse(match_path("/build/", "src/build/out.o"))
        self.assertTrue(match_path("/build/", "build/out.o"))
        self.assertFalse(match_path("src/app", "lib/src/app"))

    def test_globs_and_directory_prefixes(self) -> None:
        self.assertTrue(match_path("*.js", "a/b/c.js"))
        self.assertTrue(match_path("docs/*", "docs/a.md"))
        self.assertFalse(match_path("docs/*", "docs/sub/a.md"))
        self.assertTrue(match_path("docs/**", "docs/sub/a.md"))
        self.assertTrue(match_path("a/**/z", "a/b/c/z"))
        self.assertFalse(match_path("build/", "build"))

    def test_escaping_path_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            match_path("*", "../x")


class TestAuditCoverage(unittest.TestCase):
    def test_precedence_counts_and_unowned(self) -> None:
        report = audit_coverage(
            "*.py @py\n/src/ @src @src\n/src/vendor/\n",
            ["tool.py", "src/a.py", "src/vendor/v.py", "README.md", "tool.py"],
        )
        self.assertEqual(
            report.files,
            (
                ("README.md", ()),
                ("src/a.py", ("@src", "@src")),
                ("src/vendor/v.py", ()),
                ("tool.py", ("@py",)),
            ),
        )
        self.assertEqual(report.unowned, ("README.md", "src/vendor/v.py"))
        self.assertEqual(report.owner_counts, (("@py", 1), ("@src", 1)))
        self.assertEqual(report.coverage_percent, 50.0)
        self.assertEqual(report.dead_rules, ())
        self.assertEqual(report.invalid_owners, ())

    def test_dead_rules(self) -> None:
        report = audit_coverage(
            "/docs/ @docs\n*.go @go\n* @all\n", ["docs/a.md", "b.txt"]
        )
        # ``*.go`` matches no file, so nothing shadows it.
        self.assertEqual(
            report.dead_rules, (CodeownersRule(1, "/docs/", ("@docs",)),)
        )
        self.assertEqual(report.owner_counts, (("@all", 2),))

    def test_invalid_owner_line_is_skipped(self) -> None:
        report = audit_coverage("* @ok\n*.py nobody @fine\n", ["a.py"])
        self.assertEqual(report.invalid_owners, (InvalidOwner(2, "nobody"),))
        self.assertEqual(report.files, (("a.py", ("@ok",)),))

    def test_percentage_is_rounded_and_order_independent(self) -> None:
        content = "/a @a\n/b @b\n"
        report = audit_coverage(content, ["a", "b", "c"])
        self.assertEqual(report.coverage_percent, 66.67)
        self.assertEqual(report, audit_coverage(content, ["c", "b", "a"]))

    def test_empty_file_list(self) -> None:
        report = audit_coverage("* @a\n", [])
        self.assertEqual(report.files, ())
        self.assertEqual(report.owner_counts, ())
        self.assertEqual(report.coverage_percent, 100.0)

    def test_bad_paths_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            audit_coverage("* @a\n", "a.py")
        with self.assertRaises(ValueError):
            audit_coverage("* @a\n", ["/etc/passwd"])


if __name__ == "__main__":
    unittest.main()
