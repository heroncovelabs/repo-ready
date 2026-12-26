import unittest

from repo_ready.codeowners_audit_d25o6b_097 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    effective_owners,
    is_valid_owner,
    match_pattern,
    parse_rules,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return effective_owners(parse_rules(content), path)


class TestParseRules(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_rules(
            "# header comment\n\n*.py @py  # trailing comment\n"
            "docs/ @org/docs dev@example.com\n\\#notes @me\n/orphan\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py",)),
                OwnerRule(4, "docs/", ("@org/docs", "dev@example.com")),
                OwnerRule(5, "\\#notes", ("@me",)),
                OwnerRule(6, "/orphan", ()),
            ),
        )

    def test_escaped_hash_pattern_matches_literal_name(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "#notes"), ("@me",))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @all\n*.py @py\n/src/legacy/ @legacy\n"
        self.assertEqual(owners_of(content, "README.md"), ("@all",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@legacy",))

    def test_order_matters(self) -> None:
        content = "/src/legacy/ @legacy\n*.py @py\n* @all\n"
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@all",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        self.assertEqual(owners_of("* @all\n/vendor/\n", "vendor/lib.js"), ())

    def test_invalid_owner_line_is_skipped(self) -> None:
        self.assertEqual(owners_of("* @all\n*.py not-a-handle\n", "a.py"), ("@all",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("build", "build/out.txt"))
        self.assertTrue(match_pattern("build", "pkg/build/out.txt"))
        self.assertTrue(match_pattern("*.md", "docs/guide/intro.md"))

    def test_leading_slash_anchors_to_root(self) -> None:
        self.assertTrue(match_pattern("/build", "build/out.txt"))
        self.assertFalse(match_pattern("/build", "pkg/build/out.txt"))

    def test_inner_slash_anchors_to_root(self) -> None:
        self.assertTrue(match_pattern("docs/api", "docs/api/index.md"))
        self.assertFalse(match_pattern("docs/api", "site/docs/api/index.md"))

    def test_trailing_slash_matches_directories_only(self) -> None:
        self.assertTrue(match_pattern("logs/", "app/logs/today.txt"))
        self.assertFalse(match_pattern("logs/", "logs"))

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/readme.md"))
        self.assertFalse(match_pattern("docs/*", "docs/guide/readme.md"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(match_pattern("**/tests/*.py", "a/b/tests/test_x.py"))
        self.assertTrue(match_pattern("docs/**", "docs/guide/readme.md"))
        self.assertTrue(match_pattern("src/**/conf.yml", "src/conf.yml"))

    def test_question_mark_matches_one_non_slash_character(self) -> None:
        self.assertTrue(match_pattern("v?.txt", "v1.txt"))
        self.assertFalse(match_pattern("v?.txt", "v10.txt"))


class TestOwnerHandles(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for token in ("@alice", "@my-org/core_team", "dev@example.com"):
            self.assertTrue(is_valid_owner(token), token)
        for token in ("alice", "@-alice", "@alice-", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(token), token)


class TestAuditCoverage(unittest.TestCase):
    CONTENT = (
        "# owners\n"
        "* @all\n"
        "*.py @py\n"
        "/src/ @src @py\n"
        "/missing/ @ghost\n"
        "*.md bad_handle\n"
        "/vendor/\n"
    )
    FILES = [
        "src/app.py",
        "src/util.py",
        "tools/run.py",
        "README.md",
        "vendor/lib.js",
        "src/app.py",
    ]

    def setUp(self) -> None:
        self.report = audit_coverage(self.CONTENT, self.FILES)

    def test_assignments_are_sorted_and_deduplicated(self) -> None:
        self.assertEqual(
            self.report.assignments,
            {
                "README.md": ("@all",),
                "src/app.py": ("@src", "@py"),
                "src/util.py": ("@src", "@py"),
                "tools/run.py": ("@py",),
                "vendor/lib.js": (),
            },
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("vendor/lib.js",))

    def test_dead_rules(self) -> None:
        rules = parse_rules(self.CONTENT)
        self.assertEqual(
            self.report.dead_rules,
            (DeadRule(rules[3], "unmatched"),),
        )

    def test_shadowed_rule_reports_overriding_lines(self) -> None:
        report = audit_coverage("a.py @a\n*.py @py\n/src/ @src\n", ["a.py", "src/b.py"])
        rules = parse_rules("a.py @a\n*.py @py\n/src/ @src\n")
        self.assertEqual(report.dead_rules, (DeadRule(rules[0], "shadowed", (2,)),))

    def test_invalid_owners(self) -> None:
        self.assertEqual(self.report.invalid_owners, (InvalidOwner(6, "bad_handle"),))

    def test_owner_counts_are_sorted(self) -> None:
        self.assertEqual(self.report.owner_counts, {"@all": 1, "@py": 3, "@src": 2})
        self.assertEqual(list(self.report.owner_counts), ["@all", "@py", "@src"])

    def test_coverage_percent(self) -> None:
        self.assertEqual(self.report.coverage_percent, 80.0)

    def test_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(audit_coverage(self.CONTENT, reversed(self.FILES)), self.report)

    def test_no_rules_leaves_everything_unowned(self) -> None:
        report = audit_coverage("# empty\n", ["b.txt", "a.txt"])
        self.assertEqual(report.unowned, ("a.txt", "b.txt"))
        self.assertEqual(report.coverage_percent, 0.0)
        self.assertEqual(report.owner_counts, {})

    def test_empty_file_list_is_fully_covered(self) -> None:
        self.assertEqual(audit_coverage("* @all\n", []).coverage_percent, 100.0)

    def test_coverage_is_rounded(self) -> None:
        report = audit_coverage("a @a\n", ["a", "b", "c"])
        self.assertEqual(report.coverage_percent, 33.33)


if __name__ == "__main__":
    unittest.main()
