import unittest

from repo_ready.codeowners_audit_d25o6b_197 import (
    DeadRule,
    InvalidOwner,
    Rule,
    audit_codeowners,
    is_valid_owner,
    match_pattern,
    parse_codeowners,
    resolve_owners,
)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        text = "# header\n\n*.py @py  # trailing comment\n\\#notes @docs\n"
        self.assertEqual(
            parse_codeowners(text),
            (Rule(3, "*.py", ("@py",)), Rule(4, "\\#notes", ("@docs",))),
        )

    def test_rule_without_owners(self) -> None:
        self.assertEqual(parse_codeowners("vendor/"), (Rule(1, "vendor/", ()),))


class TestMatchPattern(unittest.TestCase):
    def test_unanchored_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("build", "build/out.txt"))
        self.assertTrue(match_pattern("build", "src/build/out.txt"))
        self.assertTrue(match_pattern("*.md", "docs/guide/intro.md"))

    def test_anchored_matches_only_at_root(self) -> None:
        self.assertTrue(match_pattern("/build", "build/out.txt"))
        self.assertFalse(match_pattern("/build", "src/build/out.txt"))
        self.assertTrue(match_pattern("src/app", "src/app/main.py"))
        self.assertFalse(match_pattern("src/app", "lib/src/app/main.py"))

    def test_directory_prefix(self) -> None:
        self.assertTrue(match_pattern("docs/", "docs/a/b.md"))
        self.assertFalse(match_pattern("docs/", "docs"))

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/a.md"))
        self.assertFalse(match_pattern("docs/*", "docs/sub/a.md"))

    def test_double_star(self) -> None:
        self.assertTrue(match_pattern("**/logs", "a/b/logs/x.log"))
        self.assertTrue(match_pattern("docs/**", "docs/a/b.md"))
        self.assertTrue(match_pattern("a/**/z.txt", "a/z.txt"))
        self.assertTrue(match_pattern("a/**/z.txt", "a/b/c/z.txt"))

    def test_question_mark_does_not_cross_slash(self) -> None:
        self.assertTrue(match_pattern("file?.txt", "file1.txt"))
        self.assertFalse(match_pattern("a?b", "a/b"))


class TestOwners(unittest.TestCase):
    def test_valid_handles(self) -> None:
        self.assertTrue(is_valid_owner("@octocat"))
        self.assertTrue(is_valid_owner("@org/team-name"))
        self.assertTrue(is_valid_owner("dev@example.com"))
        for token in ("octocat", "@-bad", "@a/", "user@", "@" + "a" * 40):
            self.assertFalse(is_valid_owner(token), token)

    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @all\n*.py @py\nsrc/ @src\n")
        self.assertEqual(resolve_owners(rules, "src/app.py"), ("@src",))
        self.assertEqual(resolve_owners(rules, "tools/run.py"), ("@py",))
        self.assertEqual(resolve_owners(rules, "README"), ("@all",))

    def test_order_reversed_changes_winner(self) -> None:
        rules = parse_codeowners("src/ @src\n*.py @py\n")
        self.assertEqual(resolve_owners(rules, "src/app.py"), ("@py",))

    def test_invalid_rule_is_ignored(self) -> None:
        rules = parse_codeowners("* @all\n*.py not-a-handle\n")
        self.assertEqual(resolve_owners(rules, "app.py"), ("@all",))

    def test_ownerless_rule_unowns(self) -> None:
        rules = parse_codeowners("* @all\nvendor/\n")
        self.assertEqual(resolve_owners(rules, "vendor/lib.c"), ())


class TestAudit(unittest.TestCase):
    TEXT = "\n".join(
        [
            "# owners",
            "*.py @py",
            "src/ @src @org/core",
            "/docs/ @docs",
            "legacy/ @old",
            "*.rs @rust",
            "src/ @src @org/core",
            "scripts/ bad-handle",
        ]
    )
    FILES = [
        "src/app.py",
        "src/util.py",
        "docs/index.md",
        "tools/build.py",
        "README.md",
        "scripts/run.sh",
        "src/app.py",
    ]

    def setUp(self) -> None:
        self.report = audit_codeowners(self.TEXT, self.FILES)

    def test_effective_owners_and_unowned(self) -> None:
        self.assertEqual(
            self.report.owners_by_file,
            {
                "README.md": (),
                "docs/index.md": ("@docs",),
                "scripts/run.sh": (),
                "src/app.py": ("@src", "@org/core"),
                "src/util.py": ("@src", "@org/core"),
                "tools/build.py": ("@py",),
            },
        )
        self.assertEqual(self.report.unowned, ("README.md", "scripts/run.sh"))

    def test_dead_rules(self) -> None:
        rules = parse_codeowners(self.TEXT)
        by_line = {rule.line: rule for rule in rules}
        self.assertEqual(
            self.report.dead_rules,
            (
                DeadRule(by_line[3], "shadowed", (7,)),
                DeadRule(by_line[5], "no-match"),
                DeadRule(by_line[6], "no-match"),
            ),
        )

    def test_invalid_owners(self) -> None:
        self.assertEqual(
            self.report.invalid_owners, (InvalidOwner(8, "scripts/", "bad-handle"),)
        )

    def test_counts_and_coverage(self) -> None:
        self.assertEqual(
            self.report.owner_counts,
            {"@docs": 1, "@org/core": 2, "@py": 1, "@src": 2},
        )
        self.assertEqual(list(self.report.owner_counts), sorted(self.report.owner_counts))
        self.assertEqual(self.report.coverage_percent, 66.67)

    def test_deterministic_regardless_of_input_order(self) -> None:
        reordered = audit_codeowners(self.TEXT, list(reversed(self.FILES)))
        self.assertEqual(reordered.to_dict(), self.report.to_dict())

    def test_empty_file_list(self) -> None:
        report = audit_codeowners("* @all", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_counts, {})


if __name__ == "__main__":
    unittest.main()
