import unittest

from repo_ready.codeowners_audit_d25o5_172 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_ownership,
    effective_rule,
    is_valid_owner,
    parse_codeowners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    rule = effective_rule(parse_codeowners(content), path)
    return rule.owners if rule else ()


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# header\n\n*.py @py  # trailing comment\n"
            "docs/ @org/docs dev@example.com\n\\#notes @me\n/empty\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py",)),
                OwnerRule(4, "docs/", ("@org/docs", "dev@example.com")),
                OwnerRule(5, "\\#notes", ("@me",)),
                OwnerRule(6, "/empty", ()),
            ),
        )

    def test_escaped_hash_matches_literal_name(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))

    def test_order_reversal_changes_winner(self) -> None:
        content = "/web/ @web\n*.js @js\n* @default\n"
        self.assertEqual(owners_of(content, "web/app.js"), ("@default",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        content = "* @default\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        content = "* @default\n*.md @docs not-a-handle\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))


class TestMatching(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        rule = OwnerRule(1, "build", ("@a",))
        self.assertFalse(rule.anchored)
        self.assertTrue(rule.matches("build/out.o"))
        self.assertTrue(rule.matches("src/build/out.o"))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        rule = OwnerRule(1, "/build", ("@a",))
        self.assertTrue(rule.anchored)
        self.assertTrue(rule.matches("build/out.o"))
        self.assertFalse(rule.matches("src/build/out.o"))

    def test_inner_slash_anchors_pattern(self) -> None:
        rule = OwnerRule(1, "docs/api", ("@a",))
        self.assertTrue(rule.anchored)
        self.assertTrue(rule.matches("docs/api/index.md"))
        self.assertFalse(rule.matches("site/docs/api/index.md"))

    def test_directory_prefix_requires_contents(self) -> None:
        rule = OwnerRule(1, "logs/", ("@a",))
        self.assertTrue(rule.matches("app/logs/today.txt"))
        self.assertFalse(rule.matches("logs"))

    def test_single_star_matches_direct_children_only(self) -> None:
        rule = OwnerRule(1, "docs/*", ("@a",))
        self.assertTrue(rule.matches("docs/readme.md"))
        self.assertFalse(rule.matches("docs/guide/intro.md"))

    def test_globs_do_not_cross_slashes(self) -> None:
        self.assertTrue(OwnerRule(1, "/src/*.py", ()).matches("src/a.py"))
        self.assertFalse(OwnerRule(1, "/src/*.py", ()).matches("src/pkg/a.py"))
        self.assertTrue(OwnerRule(1, "file?.txt", ()).matches("x/file1.txt"))
        self.assertFalse(OwnerRule(1, "file?.txt", ()).matches("file10.txt"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(OwnerRule(1, "**/tests/*.py", ()).matches("a/b/tests/t.py"))
        self.assertTrue(OwnerRule(1, "/src/**", ()).matches("src/a/b/c.py"))
        self.assertTrue(OwnerRule(1, "/a/**/z.txt", ()).matches("a/z.txt"))
        self.assertTrue(OwnerRule(1, "/a/**/z.txt", ()).matches("a/b/c/z.txt"))


class TestOwnerHandles(unittest.TestCase):
    def test_valid_handles(self) -> None:
        for handle in ("@octocat", "@my-org/core_team", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)

    def test_invalid_handles(self) -> None:
        for handle in ("octocat", "@-bad", "@a--b", "@org/", "@" + "a" * 40, "dev@local"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestAudit(unittest.TestCase):
    FILES = ["README.md", "src/app.py", "src/util.py", "docs/guide.md", "scripts/run.sh"]

    def test_unowned_files_and_coverage(self) -> None:
        audit = audit_ownership("*.py @py\n/docs/ @docs\n", self.FILES)
        self.assertEqual(audit.unowned, ("README.md", "scripts/run.sh"))
        self.assertEqual(audit.coverage_percent, 60.0)
        self.assertEqual(
            dict(audit.assignments),
            {
                "README.md": (),
                "docs/guide.md": ("@docs",),
                "scripts/run.sh": (),
                "src/app.py": ("@py",),
                "src/util.py": ("@py",),
            },
        )

    def test_coverage_rounds_and_handles_empty_list(self) -> None:
        audit = audit_ownership("*.py @py\n", ["a.py", "b.txt", "c.txt"])
        self.assertEqual(audit.coverage_percent, 33.33)
        self.assertEqual(audit_ownership("* @a\n", []).coverage_percent, 100.0)

    def test_owner_counts_are_deterministic(self) -> None:
        content = "* @all\n*.py @py @all\n/docs/ @docs\n"
        audit = audit_ownership(content, reversed(self.FILES + ["./src/app.py"]))
        self.assertEqual(audit.owner_counts, (("@all", 4), ("@py", 2), ("@docs", 1)))
        self.assertEqual(audit, audit_ownership(content, self.FILES))

    def test_dead_rules_shadowed_and_unmatched(self) -> None:
        content = "/src/app.py @a\n*.go @go\n/src/ @src\n* @all\n"
        audit = audit_ownership(content, self.FILES)
        rules = parse_codeowners(content)
        self.assertEqual(
            audit.dead_rules,
            (
                DeadRule(rules[0], "shadowed", (4,)),
                DeadRule(rules[1], "unmatched"),
                DeadRule(rules[2], "shadowed", (4,)),
            ),
        )

    def test_invalid_owners_reported_and_not_marked_dead(self) -> None:
        content = "* @all\n*.md @docs bad-handle @x/\n"
        audit = audit_ownership(content, self.FILES)
        self.assertEqual(
            audit.invalid_owners,
            (InvalidOwner(2, "bad-handle"), InvalidOwner(2, "@x/")),
        )
        self.assertEqual(audit.dead_rules, ())
        self.assertEqual(dict(audit.assignments)["README.md"], ("@all",))


if __name__ == "__main__":
    unittest.main()
