import unittest

from repo_ready.codeowners_audit_d27o9a_045 import (
    DeadRule,
    InvalidOwner,
    audit_coverage,
    match_path,
    parse_codeowners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return audit_coverage(content, [path]).file_owners[0][1]


class TestParsing(unittest.TestCase):
    def test_comments_and_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners("# top\n\n*.py @py # trailing\ndocs/ @org/docs\n")
        self.assertEqual(
            [(rule.line, rule.pattern, rule.owners) for rule in rules],
            [(3, "*.py", ("@py",)), (4, "docs/", ("@org/docs",))],
        )


class TestMatching(unittest.TestCase):
    def test_anchored_vs_unanchored(self) -> None:
        self.assertTrue(match_path("build/", "src/build/out.o"))
        self.assertFalse(match_path("/build/", "src/build/out.o"))
        self.assertTrue(match_path("/build/", "build/out.o"))
        self.assertTrue(match_path("*.md", "a/b/c.md"))
        self.assertFalse(match_path("/*.md", "a/c.md"))

    def test_directory_prefix_and_globs(self) -> None:
        self.assertTrue(match_path("src/app", "src/app/x/y.py"))
        self.assertTrue(match_path("docs/*", "docs/a.md"))
        self.assertFalse(match_path("docs/*", "docs/sub/a.md"))
        self.assertTrue(match_path("src/**/test?.py", "src/a/b/test1.py"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @all\n*.py @py\n/src/ @src\n"
        self.assertEqual(owners_of(content, "README"), ("@all",))
        self.assertEqual(owners_of(content, "tool.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/tool.py"), ("@src",))

    def test_later_general_rule_overrides_specific_one(self) -> None:
        self.assertEqual(owners_of("/src/ @src\n* @all\n", "src/a.py"), ("@all",))

    def test_ownerless_rule_unsets_ownership(self) -> None:
        report = audit_coverage("* @all\n/vendor/\n", ["vendor/x.c", "a.c"])
        self.assertEqual(report.unowned, ("vendor/x.c",))


class TestDeadRules(unittest.TestCase):
    def test_shadowed_rule_is_reported_with_overriding_lines(self) -> None:
        report = audit_coverage(
            "/src/ @src\n*.py @py\n*.c @c\n", ["src/a.py", "src/b.c"]
        )
        self.assertEqual(report.dead_rules, (DeadRule(1, "/src/", (2, 3)),))

    def test_repeated_pattern_is_dead_without_matching_files(self) -> None:
        report = audit_coverage("*.go @a\n*.go @b\n", [])
        self.assertEqual(report.dead_rules, (DeadRule(1, "*.go", (2,)),))

    def test_partially_overridden_or_unmatched_rule_is_not_dead(self) -> None:
        report = audit_coverage("* @all\n*.py @py\n*.rs @rs\n", ["a.py", "b.txt"])
        self.assertEqual(report.dead_rules, ())


class TestInvalidOwners(unittest.TestCase):
    def test_invalid_line_is_reported_and_ignored(self) -> None:
        report = audit_coverage("* @all\n*.py nobody @ok @-bad\n", ["a.py"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(2, "nobody"), InvalidOwner(2, "@-bad")),
        )
        self.assertEqual(report.file_owners, (("a.py", ("@all",)),))
        self.assertEqual(report.dead_rules, ())


class TestCoverage(unittest.TestCase):
    def test_counts_percentage_and_unowned_are_deterministic(self) -> None:
        content = "*.py @zed @amy @amy\n*.md @amy\n"
        files = ["z.txt", "b.md", "a.py", "./a.py"]
        report = audit_coverage(content, files)
        self.assertEqual(report.owner_counts, (("@amy", 2), ("@zed", 1)))
        self.assertEqual(report.unowned, ("z.txt",))
        self.assertEqual(report.coverage_percent, 66.67)
        self.assertEqual(report, audit_coverage(content, reversed(files)))

    def test_empty_inputs(self) -> None:
        self.assertEqual(audit_coverage("", []).coverage_percent, 100.0)
        report = audit_coverage("", ["a"])
        self.assertEqual(report.unowned, ("a",))
        self.assertEqual(report.coverage_percent, 0.0)
        self.assertEqual(report.owner_counts, ())


class TestErrors(unittest.TestCase):
    def test_bad_paths_raise_value_error(self) -> None:
        for path in ("", ".", "/etc/passwd", "../x"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                audit_coverage("* @a", [path])

    def test_bad_types_raise_type_error(self) -> None:
        for files in ("a.py", [1]):
            with self.subTest(files=files), self.assertRaises(TypeError):
                audit_coverage("* @a", files)


if __name__ == "__main__":
    unittest.main()
