import unittest

from repo_ready.codeowners_audit_d26o8a_172 import (
    InvalidOwner,
    Rule,
    audit,
    effective_owners,
    is_valid_owner,
    match_pattern,
    parse_rules,
)


class TestParseRules(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        content = "# header\n\n*.py @py  # trailing comment\n\\#notes @docs\n"
        self.assertEqual(
            parse_rules(content),
            (Rule(3, "*.py", ("@py",)), Rule(4, "\\#notes", ("@docs",))),
        )

    def test_rule_without_owners(self) -> None:
        self.assertEqual(parse_rules("vendor/\n"), (Rule(1, "vendor/", ()),))


class TestMatchPattern(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("build", "build/out.txt"))
        self.assertTrue(match_pattern("build", "pkg/build/out.txt"))
        self.assertTrue(match_pattern("*.js", "web/app/index.js"))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        self.assertTrue(match_pattern("/build", "build/out.txt"))
        self.assertFalse(match_pattern("/build", "pkg/build/out.txt"))
        self.assertTrue(match_pattern("docs/api", "docs/api/index.md"))
        self.assertFalse(match_pattern("docs/api", "src/docs/api/index.md"))

    def test_directory_prefix_owns_nested_files(self) -> None:
        self.assertTrue(match_pattern("src/", "src/a/b/c.py"))
        self.assertFalse(match_pattern("src/", "src"))

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/readme.md"))
        self.assertFalse(match_pattern("docs/*", "docs/guide/intro.md"))

    def test_double_star_and_question_mark(self) -> None:
        self.assertTrue(match_pattern("**/logs", "a/b/logs/x.log"))
        self.assertTrue(match_pattern("data/**", "data/x/y.csv"))
        self.assertTrue(match_pattern("v?.txt", "v1.txt"))
        self.assertFalse(match_pattern("v?.txt", "v10.txt"))

    def test_escaped_hash_pattern(self) -> None:
        self.assertTrue(match_pattern("\\#notes", "#notes"))


class TestEffectiveOwners(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_rules("* @all\n*.py @py\nsrc/legacy/ @legacy\n")
        self.assertEqual(effective_owners(rules, "README.md"), ("@all",))
        self.assertEqual(effective_owners(rules, "src/app.py"), ("@py",))
        self.assertEqual(effective_owners(rules, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_winner(self) -> None:
        rules = parse_rules("src/legacy/ @legacy\n*.py @py\n")
        self.assertEqual(effective_owners(rules, "src/legacy/old.py"), ("@py",))

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        rules = parse_rules("* @all\n*.py not-a-handle\n")
        self.assertEqual(effective_owners(rules, "a.py"), ("@all",))

    def test_empty_owner_rule_unassigns(self) -> None:
        rules = parse_rules("* @all\nvendor/\n")
        self.assertEqual(effective_owners(rules, "vendor/lib.js"), ())


class TestOwnerHandles(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for handle in ("@octocat", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("octocat", "@-bad", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestAudit(unittest.TestCase):
    CONTENT = "\n".join(
        [
            "# owners",
            "*.md @docs",
            "/docs/ @writers",
            "*.py @py @lead",
            "src/ @core",
            "/missing/ @ghost",
            "*.sh bad-handle",
        ]
    )
    FILES = [
        "README.md",
        "docs/guide.md",
        "src/app.py",
        "tools/run.py",
        "tools/build.sh",
        "Makefile",
    ]

    def test_unowned_files(self) -> None:
        report = audit(self.CONTENT, self.FILES)
        self.assertEqual(report.unowned, ("Makefile", "tools/build.sh"))
        self.assertEqual(report.owners["src/app.py"], ("@core",))
        self.assertEqual(report.owners["docs/guide.md"], ("@writers",))

    def test_dead_rules(self) -> None:
        content = "*.py @py\nsrc/ @core\n/missing/ @ghost\n"
        report = audit(content, ["src/app.py", "src/lib.py"])
        dead = [(d.rule.line, d.reason, d.shadowed_by) for d in report.dead_rules]
        self.assertEqual(dead, [(1, "shadowed", (2,)), (3, "unmatched", ())])

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit(self.CONTENT, self.FILES)
        self.assertEqual(
            [(d.rule.pattern, d.reason) for d in report.dead_rules],
            [("/missing/", "unmatched")],
        )

    def test_invalid_owner_handles(self) -> None:
        report = audit(self.CONTENT, self.FILES)
        self.assertEqual(report.invalid_owners, (InvalidOwner(7, "bad-handle"),))

    def test_owner_counts_and_coverage(self) -> None:
        report = audit(self.CONTENT, list(reversed(self.FILES)))
        self.assertEqual(
            report.owner_file_counts,
            (("@core", 1), ("@docs", 1), ("@lead", 1), ("@py", 1), ("@writers", 1)),
        )
        self.assertEqual(report.coverage_percent, 66.67)
        self.assertEqual(report, audit(self.CONTENT, self.FILES))

    def test_empty_file_list_is_fully_covered(self) -> None:
        self.assertEqual(audit("* @all\n", []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
