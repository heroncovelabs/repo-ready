import unittest

from repo_ready.codeowners_audit_d27o10c_183 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    effective_owners,
    is_valid_owner,
    match_pattern,
    parse_rules,
)


class TestParseRules(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        content = "# header\n\n*.py @py-team # inline comment\n\\#notes.txt @writer\n"
        self.assertEqual(
            parse_rules(content),
            (
                OwnerRule(3, "*.py", ("@py-team",)),
                OwnerRule(4, "\\#notes.txt", ("@writer",)),
            ),
        )

    def test_rule_without_owners_is_kept(self) -> None:
        self.assertEqual(parse_rules("vendor/\n"), (OwnerRule(1, "vendor/", ()),))


class TestMatchPattern(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("build", "build/out.txt"))
        self.assertTrue(match_pattern("build", "app/build/out.txt"))
        self.assertTrue(match_pattern("*.md", "docs/guide/intro.md"))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        self.assertTrue(match_pattern("/build", "build/out.txt"))
        self.assertFalse(match_pattern("/build", "app/build/out.txt"))
        self.assertTrue(match_pattern("src/api", "src/api/views.py"))
        self.assertFalse(match_pattern("src/api", "lib/src/api/views.py"))

    def test_directory_prefix_matches_only_directories(self) -> None:
        self.assertTrue(match_pattern("logs/", "app/logs/today.txt"))
        self.assertFalse(match_pattern("logs/", "logs"))

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/readme.md"))
        self.assertFalse(match_pattern("docs/*", "docs/guide/intro.md"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(match_pattern("docs/**/api.md", "docs/api.md"))
        self.assertTrue(match_pattern("docs/**/api.md", "docs/v1/ref/api.md"))
        self.assertTrue(match_pattern("**/tests", "pkg/tests/test_x.py"))
        self.assertTrue(match_pattern("assets/**", "assets/img/logo.png"))

    def test_question_mark_does_not_cross_slash(self) -> None:
        self.assertTrue(match_pattern("v?.txt", "v1.txt"))
        self.assertFalse(match_pattern("a?b", "a/b"))

    def test_escaped_hash_pattern(self) -> None:
        self.assertTrue(match_pattern("\\#notes.txt", "#notes.txt"))


class TestOwners(unittest.TestCase):
    def test_owner_handle_validation(self) -> None:
        for token in ("@alice", "@org/core-team", "dev@example.com"):
            self.assertTrue(is_valid_owner(token), token)
        for token in ("alice", "@-bad", "@org/", "@" + "a" * 40):
            self.assertFalse(is_valid_owner(token), token)

    def test_last_match_wins(self) -> None:
        rules = parse_rules("* @default\n*.py @py\nsrc/ @src\n")
        self.assertEqual(effective_owners(rules, "src/app.py"), ("@src",))
        self.assertEqual(effective_owners(rules, "tools/run.py"), ("@py",))
        self.assertEqual(effective_owners(rules, "README.md"), ("@default",))

    def test_order_reversal_changes_winner(self) -> None:
        rules = parse_rules("src/ @src\n*.py @py\n")
        self.assertEqual(effective_owners(rules, "src/app.py"), ("@py",))

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        rules = parse_rules("* @default\n*.py not-a-handle\n")
        self.assertEqual(effective_owners(rules, "app.py"), ("@default",))

    def test_empty_owner_rule_unowns_paths(self) -> None:
        rules = parse_rules("* @default\nvendor/\n")
        self.assertEqual(effective_owners(rules, "vendor/lib.js"), ())


class TestAuditCoverage(unittest.TestCase):
    CONTENT = (
        "# owners\n"
        "*.py @py\n"
        "/src/ @src @py\n"
        "docs/ @docs\n"
        "*.rs @rust\n"
        "src/legacy/*.py @old bad-handle\n"
        "src/*.py @src\n"
    )
    PATHS = [
        "src/main.py",
        "src/util.py",
        "tools/build.py",
        "README.md",
        "docs/a.md",
        "src/main.py",
    ]

    def test_unowned_paths(self) -> None:
        report = audit_coverage(self.CONTENT, self.PATHS)
        self.assertEqual(report.unowned, ("README.md",))
        self.assertEqual(report.owners["src/main.py"], ("@src",))
        self.assertEqual(report.owners["tools/build.py"], ("@py",))

    def test_dead_rules_are_shadowed_or_unmatched(self) -> None:
        report = audit_coverage(self.CONTENT, self.PATHS)
        rules = parse_rules(self.CONTENT)
        self.assertEqual(
            report.dead_rules,
            (DeadRule(rules[1], "shadowed", (7,)), DeadRule(rules[3], "unmatched")),
        )

    def test_invalid_owner_handles(self) -> None:
        report = audit_coverage(self.CONTENT, self.PATHS)
        self.assertEqual(report.invalid_owners, (InvalidOwner(6, "bad-handle"),))

    def test_owner_counts_and_coverage(self) -> None:
        report = audit_coverage(self.CONTENT, self.PATHS)
        self.assertEqual(report.owner_counts, (("@docs", 1), ("@py", 1), ("@src", 2)))
        self.assertEqual(report.coverage_percent, 80.0)

    def test_report_is_independent_of_path_order(self) -> None:
        forward = audit_coverage(self.CONTENT, self.PATHS)
        backward = audit_coverage(self.CONTENT, reversed(self.PATHS))
        self.assertEqual(forward, backward)

    def test_partial_coverage_is_rounded(self) -> None:
        report = audit_coverage("a/ @a\n", ["a/x", "b/y", "c/z"])
        self.assertEqual(report.coverage_percent, 33.33)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_coverage("* @all\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_counts, ())


if __name__ == "__main__":
    unittest.main()
