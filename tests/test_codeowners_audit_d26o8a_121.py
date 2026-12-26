import unittest

from repo_ready.codeowners_audit_d26o8a_121 import (
    CodeownersRule,
    DeadRule,
    InvalidOwner,
    audit_coverage,
    parse_codeowners,
)


def owners_of(content: str, *files: str) -> dict[str, tuple[str, ...]]:
    return dict(audit_coverage(content, files).owners)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        self.assertEqual(
            parse_codeowners("# top\n\n*.py @py # trailing\ndocs/ @org/docs\n"),
            (
                CodeownersRule(3, "*.py", ("@py",)),
                CodeownersRule(4, "docs/", ("@org/docs",)),
            ),
        )


class TestMatching(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        self.assertEqual(
            owners_of("* @all\n*.py @py\n/src/ @src\n", "a.md", "a.py", "src/a.py"),
            {"a.md": ("@all",), "a.py": ("@py",), "src/a.py": ("@src",)},
        )
        self.assertEqual(
            owners_of("/src/ @src\n* @all\n", "src/a.py"), {"src/a.py": ("@all",)}
        )

    def test_anchored_and_unanchored_patterns(self) -> None:
        files = ("build/x", "lib/build/x")
        self.assertEqual(
            owners_of("/build/ @b\n", *files), {"build/x": ("@b",), "lib/build/x": ()}
        )
        self.assertEqual(
            owners_of("build/ @b\n", *files),
            {"build/x": ("@b",), "lib/build/x": ("@b",)},
        )

    def test_wildcards_do_not_cross_directories(self) -> None:
        self.assertEqual(
            owners_of("docs/* @d\n", "docs/a.md", "docs/sub/b.md"),
            {"docs/a.md": ("@d",), "docs/sub/b.md": ()},
        )


class TestDeadRules(unittest.TestCase):
    def test_rule_overridden_for_every_match(self) -> None:
        report = audit_coverage("*.py @py\n* @all\n", ["a.py", "b.md"])
        self.assertEqual(report.dead_rules, (DeadRule(1, "*.py", (2,)),))

    def test_partially_overridden_rule_is_alive(self) -> None:
        report = audit_coverage("*.py @py\n/src/ @src\n", ["a.py", "src/b.py"])
        self.assertEqual(report.dead_rules, ())

    def test_repeated_pattern_is_dead_without_files(self) -> None:
        report = audit_coverage("*.py @a\n*.py @b\n", [])
        self.assertEqual(report.dead_rules, (DeadRule(1, "*.py", (2,)),))

    def test_broader_later_pattern_shadows_without_matching_files(self) -> None:
        for files in (["a.py"], []):
            with self.subTest(files=files):
                report = audit_coverage("/docs/ @d\n* @all\n", files)
                self.assertEqual(report.dead_rules, (DeadRule(1, "/docs/", (2,)),))

    def test_statically_covered_patterns(self) -> None:
        cases = (
            ("/docs/a.md", "docs/"),
            ("/docs/*", "/docs/"),
            ("/src/*.py", "*.py"),
            ("a/b?", "a/b*"),
            ("a/x/b", "a/**/b"),
            ("/build/", "build/"),
        )
        for earlier, later in cases:
            with self.subTest(earlier=earlier, later=later):
                report = audit_coverage(f"{earlier} @a\n{later} @b\n", [])
                self.assertEqual(report.dead_rules, (DeadRule(1, earlier, (2,)),))

    def test_partly_covered_patterns_are_alive(self) -> None:
        cases = (
            ("docs/", "/docs/"),
            ("/docs/", "/docs/*"),
            ("*.py", "/*.py"),
            ("*", "/*"),
            ("a/b*", "a/b?"),
            ("docs", "docs/"),
        )
        for earlier, later in cases:
            with self.subTest(earlier=earlier, later=later):
                report = audit_coverage(f"{earlier} @a\n{later} @b\n", [])
                self.assertEqual(report.dead_rules, ())

    def test_several_later_rules_together_shadow(self) -> None:
        report = audit_coverage("/x/ @a\n/x/* @b\n/x/*/ @c\n", [])
        self.assertEqual(report.dead_rules, (DeadRule(1, "/x/", (2, 3)),))

    def test_redundant_covering_rules_are_not_listed(self) -> None:
        report = audit_coverage("a @1\na @2\na @3\n", [])
        self.assertEqual(
            report.dead_rules, (DeadRule(1, "a", (3,)), DeadRule(2, "a", (3,)))
        )

    def test_invalid_later_rule_does_not_shadow(self) -> None:
        self.assertEqual(audit_coverage("/docs/ @d\n* nobody\n", []).dead_rules, ())

    def test_pattern_matching_no_possible_path_is_not_dead(self) -> None:
        self.assertEqual(audit_coverage("/ @a\n* @b\n", []).dead_rules, ())

    def test_unmatched_rule_is_not_dead(self) -> None:
        self.assertEqual(audit_coverage("*.go @go\n", ["a.py"]).dead_rules, ())


class TestCoverage(unittest.TestCase):
    def test_unowned_counts_and_percentage(self) -> None:
        report = audit_coverage(
            "*.py @zed @amy\n*.md @amy\n/vendor/\n",
            ["b.md", "a.py", "vendor/c.py", "./a.py"],
        )
        self.assertEqual(report.unowned, ("vendor/c.py",))
        self.assertEqual(report.file_counts, (("@amy", 2), ("@zed", 1)))
        self.assertEqual(report.coverage_percent, 66.67)

    def test_input_order_does_not_matter(self) -> None:
        content = "*.py @py\n"
        self.assertEqual(
            audit_coverage(content, ["b.py", "a.py"]),
            audit_coverage(content, ["a.py", "b.py"]),
        )

    def test_invalid_owner_is_reported_and_line_ignored(self) -> None:
        report = audit_coverage("* @all\n*.md @docs nobody\n", ["a.md"])
        self.assertEqual(report.invalid_owners, (InvalidOwner(2, "nobody"),))
        self.assertEqual(report.owners, (("a.md", ("@all",)),))
        self.assertEqual(report.dead_rules, ())

    def test_duplicate_owner_counts_file_once(self) -> None:
        report = audit_coverage("* @a @a\n", ["x"])
        self.assertEqual(report.file_counts, (("@a", 1),))

    def test_empty_inputs(self) -> None:
        self.assertEqual(audit_coverage("", []).coverage_percent, 100.0)
        report = audit_coverage("", ["a"])
        self.assertEqual(report.unowned, ("a",))
        self.assertEqual(report.coverage_percent, 0.0)


class TestErrors(unittest.TestCase):
    def test_single_string_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            audit_coverage("", "a.py")

    def test_paths_outside_repository_are_rejected(self) -> None:
        for path in ("/etc/passwd", "../x"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                audit_coverage("", [path])


if __name__ == "__main__":
    unittest.main()
