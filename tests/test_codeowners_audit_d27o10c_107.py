import unittest

from repo_ready.codeowners_audit_d27o10c_107 import (
    DeadRule,
    InvalidOwner,
    Rule,
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


def owners_of(text: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(text), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# header\n\n*.py @py  # trailing\n"
            "docs/ @org/docs dev@example.com\n\\#notes @me\n/empty\n"
        )
        self.assertEqual(
            rules,
            (
                Rule(3, "*.py", ("@py",)),
                Rule(4, "docs/", ("@org/docs", "dev@example.com")),
                Rule(5, "\\#notes", ("@me",)),
                Rule(6, "/empty", ()),
            ),
        )

    def test_escaped_hash_matches_literal_name(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))

    def test_owner_handle_validation(self) -> None:
        for handle in ("@octocat", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("octocat", "@-bad", "@org/", "@" + "a" * 40, "dev@localhost"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        text = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(text, "README.md"), ("@default",))
        self.assertEqual(owners_of(text, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(text, "web/app.js"), ("@web",))

    def test_order_reversal_changes_winner(self) -> None:
        text = "/web/ @web\n*.js @js\n"
        self.assertEqual(owners_of(text, "web/app.js"), ("@js",))

    def test_later_rule_without_owners_unowns(self) -> None:
        self.assertEqual(owners_of("* @default\n/vendor/\n", "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        self.assertEqual(owners_of("* @default\n*.md not-a-handle\n", "a.md"), ("@default",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        rule = Rule(1, "build", ("@x",))
        self.assertFalse(rule.anchored)
        self.assertTrue(rule.matches("build/out.o"))
        self.assertTrue(rule.matches("src/build/out.o"))
        self.assertTrue(rule.matches("src/build"))

    def test_leading_slash_anchors_to_root(self) -> None:
        rule = Rule(1, "/build", ("@x",))
        self.assertTrue(rule.anchored)
        self.assertTrue(rule.matches("build/out.o"))
        self.assertFalse(rule.matches("src/build/out.o"))

    def test_inner_slash_anchors_to_root(self) -> None:
        rule = Rule(1, "src/app", ("@x",))
        self.assertTrue(rule.anchored)
        self.assertTrue(rule.matches("src/app/main.py"))
        self.assertFalse(rule.matches("lib/src/app/main.py"))

    def test_trailing_slash_matches_directories_only(self) -> None:
        rule = Rule(1, "logs/", ("@x",))
        self.assertTrue(rule.matches("a/logs/today.txt"))
        self.assertFalse(rule.matches("logs"))

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        rule = Rule(1, "docs/*", ("@x",))
        self.assertTrue(rule.matches("docs/index.md"))
        self.assertFalse(rule.matches("docs/guide/intro.md"))

    def test_wildcards_do_not_cross_slashes(self) -> None:
        rule = Rule(1, "/src/*.py", ("@x",))
        self.assertTrue(rule.matches("src/a.py"))
        self.assertFalse(rule.matches("src/pkg/a.py"))
        self.assertTrue(Rule(1, "file?.txt", ()).matches("dir/file1.txt"))
        self.assertFalse(Rule(1, "file?.txt", ()).matches("dir/file12.txt"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(Rule(1, "**/logs", ()).matches("a/b/logs/x"))
        self.assertTrue(Rule(1, "docs/**", ()).matches("docs/a/b.md"))
        self.assertTrue(Rule(1, "/a/**/z.txt", ()).matches("a/z.txt"))
        self.assertTrue(Rule(1, "/a/**/z.txt", ()).matches("a/b/c/z.txt"))


class TestAudit(unittest.TestCase):
    TEXT = (
        "# global\n"
        "* @default\n"
        "*.md @docs\n"
        "/docs/ @docs @writers\n"
        "/docs/ @writers\n"
        "/missing/ @ghost\n"
        "/vendor/\n"
        "*.cfg bad-handle\n"
    )
    FILES = ["src/app.py", "README.md", "docs/guide.md", "vendor/lib.c", "src/app.py"]

    def test_resolves_owners_and_unowned_paths(self) -> None:
        report = audit_codeowners(self.TEXT, self.FILES)
        self.assertEqual(
            report.owners,
            {
                "README.md": ("@docs",),
                "docs/guide.md": ("@writers",),
                "src/app.py": ("@default",),
                "vendor/lib.c": (),
            },
        )
        self.assertEqual(list(report.owners), sorted(report.owners))
        self.assertEqual(report.unowned, ("vendor/lib.c",))

    def test_detects_dead_rules(self) -> None:
        report = audit_codeowners(self.TEXT, self.FILES)
        self.assertEqual(
            report.dead_rules,
            (DeadRule(4, "/docs/", "shadowed"), DeadRule(6, "/missing/", "no-match")),
        )

    def test_detects_invalid_owner_handles(self) -> None:
        report = audit_codeowners(self.TEXT, self.FILES)
        self.assertEqual(report.invalid_owners, (InvalidOwner(8, "bad-handle"),))

    def test_owner_counts_and_coverage(self) -> None:
        report = audit_codeowners(self.TEXT, self.FILES)
        self.assertEqual(
            report.owner_counts, (("@default", 1), ("@docs", 1), ("@writers", 1))
        )
        self.assertEqual(report.coverage_percent, 75.0)

    def test_result_is_independent_of_input_order(self) -> None:
        first = audit_codeowners(self.TEXT, self.FILES)
        second = audit_codeowners(self.TEXT, list(reversed(self.FILES)))
        self.assertEqual(first, second)

    def test_coverage_rounds_and_handles_empty_input(self) -> None:
        report = audit_codeowners("/a @x\n", ["a", "b", "c"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(report.unowned, ("b", "c"))
        self.assertEqual(audit_codeowners("", []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
