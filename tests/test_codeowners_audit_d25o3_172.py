import unittest

from repo_ready.codeowners_audit_d25o3_172 import (
    CodeownersRule,
    DeadRule,
    FileOwnership,
    InvalidOwner,
    audit_ownership,
    match_path,
    parse_codeowners,
)


class TestParse(unittest.TestCase):
    def test_comments_and_blank_lines(self) -> None:
        self.assertEqual(
            parse_codeowners("# top\n\n*.py @py # trailing\n/docs/ @org/docs\n"),
            (
                CodeownersRule(3, "*.py", ("@py",)),
                CodeownersRule(4, "/docs/", ("@org/docs",)),
            ),
        )


class TestMatching(unittest.TestCase):
    def test_anchored_and_unanchored(self) -> None:
        self.assertTrue(match_path("/build/", "build/a.o"))
        self.assertFalse(match_path("/build/", "src/build/a.o"))
        self.assertTrue(match_path("build/", "src/build/a.o"))
        self.assertTrue(match_path("*.js", "web/lib/app.js"))
        self.assertTrue(match_path("docs/*.md", "docs/a.md"))
        self.assertFalse(match_path("docs/*.md", "src/docs/a.md"))

    def test_directory_prefix_and_globs(self) -> None:
        self.assertFalse(match_path("build/", "build"))
        self.assertTrue(match_path("docs/*", "docs/a.md"))
        self.assertFalse(match_path("docs/*", "docs/sub/a.md"))
        self.assertTrue(match_path("src/**/test_?.py", "src/a/b/test_1.py"))

    def test_rejects_escaping_path(self) -> None:
        with self.assertRaises(ValueError):
            match_path("*", "../x")


class TestAudit(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        report = audit_ownership(
            "* @all\n*.js @js\n/web/ @web\n", ["web/a.js", "b.js", "README"]
        )
        self.assertEqual(
            report.files,
            (
                FileOwnership("README", ("@all",), 1),
                FileOwnership("b.js", ("@js",), 2),
                FileOwnership("web/a.js", ("@web",), 3),
            ),
        )
        self.assertEqual(report.dead_rules, ())

    def test_dead_rules(self) -> None:
        report = audit_ownership(
            "/src/a.py @a\n/src/ @src\n/none/ @x\n/none/ @y\n", ["src/a.py"]
        )
        self.assertEqual(
            report.dead_rules,
            (DeadRule(1, "/src/a.py", (2,)), DeadRule(3, "/none/", (4,))),
        )

    def test_unmatched_rule_is_not_dead(self) -> None:
        self.assertEqual(audit_ownership("/none/ @x\n", ["a"]).dead_rules, ())

    def test_unowned_files_and_coverage(self) -> None:
        report = audit_ownership(
            "/src/ @a\n/src/gen/\n", ["src/x", "src/gen/y", "z"]
        )
        self.assertEqual(report.unowned, ("src/gen/y", "z"))
        self.assertEqual(report.files[0], FileOwnership("src/gen/y", (), 2))
        self.assertEqual(report.files[2], FileOwnership("z", (), None))
        self.assertEqual(report.coverage_percent, 33.33)

    def test_invalid_owners_are_reported_and_line_skipped(self) -> None:
        report = audit_ownership("* @ok\n*.py nope @fine @bad_\n", ["a.py"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(2, "nope"), InvalidOwner(2, "@bad_")),
        )
        self.assertEqual(report.files, (FileOwnership("a.py", ("@ok",), 1),))
        self.assertEqual(report.dead_rules, ())

    def test_owner_counts_are_sorted_and_deterministic(self) -> None:
        content = "* @z @a @a\n*.md @m\n"
        report = audit_ownership(content, ["b", "a", "c.md", "./a"])
        self.assertEqual(report.owner_counts, (("@a", 2), ("@m", 1), ("@z", 2)))
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report, audit_ownership(content, ["c.md", "a", "b"]))

    def test_empty_inputs(self) -> None:
        self.assertEqual(audit_ownership("", []).coverage_percent, 100.0)
        self.assertEqual(audit_ownership("", ["a"]).coverage_percent, 0.0)

    def test_input_errors(self) -> None:
        with self.assertRaises(TypeError):
            audit_ownership(None, [])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            audit_ownership("", "a.py")
        with self.assertRaises(ValueError):
            audit_ownership("", ["/abs"])


if __name__ == "__main__":
    unittest.main()
