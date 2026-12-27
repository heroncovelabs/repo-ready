import unittest

from repo_ready.codeowners_audit_d27o9b_133 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    effective_owners,
    is_valid_owner,
    match_pattern,
    parse_codeowners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return effective_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# header\n\n*.py @py  # inline comment\n"
            "docs/ @org/docs dev@example.com\n\\#notes @me\n/vendor/\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py",)),
                OwnerRule(4, "docs/", ("@org/docs", "dev@example.com")),
                OwnerRule(5, "\\#notes", ("@me",)),
                OwnerRule(6, "/vendor/", ()),
            ),
        )

    def test_escaped_hash_matches_literal_name(self) -> None:
        self.assertTrue(match_pattern("\\#notes", "a/#notes"))

    def test_owner_handles(self) -> None:
        for handle in ("@alice", "@my-org/core_team", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestPatterns(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("build", "build/out.o"))
        self.assertTrue(match_pattern("build", "src/build/out.o"))
        self.assertTrue(match_pattern("*.md", "docs/guide/intro.md"))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        self.assertTrue(match_pattern("/build", "build/out.o"))
        self.assertFalse(match_pattern("/build", "src/build/out.o"))
        self.assertTrue(match_pattern("src/build", "src/build/out.o"))
        self.assertFalse(match_pattern("src/build", "lib/src/build/out.o"))

    def test_directory_prefix(self) -> None:
        self.assertTrue(match_pattern("docs/", "docs/a/b.md"))
        self.assertTrue(match_pattern("docs/", "src/docs/a.md"))
        self.assertFalse(match_pattern("docs/", "docs"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/a.md"))
        self.assertFalse(match_pattern("docs/*", "docs/sub/a.md"))
        self.assertTrue(match_pattern("src/?.c", "src/a.c"))
        self.assertFalse(match_pattern("src/?.c", "src/ab.c"))
        self.assertTrue(match_pattern("**/logs", "a/b/logs/x.log"))
        self.assertTrue(match_pattern("apps/**", "apps/web/index.js"))
        self.assertTrue(match_pattern("a/**/z.txt", "a/z.txt"))
        self.assertTrue(match_pattern("a/**/z.txt", "a/b/c/z.txt"))
        self.assertFalse(match_pattern("*.js", "app.jsx"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))

    def test_order_reversed_lets_catch_all_win(self) -> None:
        self.assertEqual(owners_of("/web/ @web\n* @default\n", "web/app.js"), ("@default",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        content = "* @default\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())
        self.assertEqual(owners_of(content, "main.c"), ("@default",))

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        self.assertEqual(owners_of("* @default\n*.md @docs bogus\n", "README.md"), ("@default",))


class TestAudit(unittest.TestCase):
    def test_unowned_files_counts_and_coverage(self) -> None:
        content = "*.py @py @lead\n/docs/ @docs\n/docs/drafts/\n"
        report = audit_coverage(
            content,
            ["src/app.py", "docs/a.md", "docs/drafts/b.md", "Makefile", "./src/app.py"],
        )
        self.assertEqual(
            report.assignments,
            {
                "Makefile": (),
                "docs/a.md": ("@docs",),
                "docs/drafts/b.md": (),
                "src/app.py": ("@py", "@lead"),
            },
        )
        self.assertEqual(report.unowned, ("Makefile", "docs/drafts/b.md"))
        self.assertEqual(report.owner_counts, {"@docs": 1, "@lead": 1, "@py": 1})
        self.assertEqual(list(report.owner_counts), ["@docs", "@lead", "@py"])
        self.assertEqual(report.coverage_percent, 50.0)

    def test_coverage_is_rounded_and_empty_list_is_full(self) -> None:
        report = audit_coverage("a @x\n", ["a", "b", "c"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(audit_coverage("* @x\n", []).coverage_percent, 100.0)

    def test_dead_rules(self) -> None:
        content = "*.js @js\n/web/ @web\n* @default\n/missing/ @ghost\n"
        report = audit_coverage(content, ["web/app.js", "lib/util.js"])
        rules = parse_codeowners(content)
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(rules[0], "shadowed", (3,)),
                DeadRule(rules[1], "shadowed", (3,)),
                DeadRule(rules[3], "unmatched"),
            ),
        )

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_coverage("* @default\n/web/ @web\n", ["web/a.js", "b.js"])
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owner_handles(self) -> None:
        report = audit_coverage("* @ok not-a-handle\n/x/ @bad_name @org/\n", ["x/y"])
        self.assertEqual(
            report.invalid_owners,
            (
                InvalidOwner(1, "not-a-handle"),
                InvalidOwner(2, "@bad_name"),
                InvalidOwner(2, "@org/"),
            ),
        )
        self.assertEqual(report.unowned, ("x/y",))
        self.assertEqual(report.dead_rules, ())

    def test_report_is_deterministic(self) -> None:
        content = "* @b\n*.py @a\n"
        first = audit_coverage(content, ["z.py", "a.txt", "m.py"])
        second = audit_coverage(content, ["m.py", "z.py", "a.txt"])
        self.assertEqual(first, second)
        self.assertEqual(list(first.assignments), ["a.txt", "m.py", "z.py"])


if __name__ == "__main__":
    unittest.main()
