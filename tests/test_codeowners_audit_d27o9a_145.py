import unittest

from repo_ready.codeowners_audit_d27o9a_145 import (
    DeadRule,
    InvalidOwner,
    Rule,
    audit_coverage,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


def owners_of(text: str, path: str) -> tuple[str, ...] | None:
    rule = resolve_owners(parse_codeowners(text), path)
    return None if rule is None else rule.owners


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        text = "# header\n\n*.py @py  # trailing comment\n  # indented\n\\#notes @docs\n"
        self.assertEqual(
            parse_codeowners(text),
            [Rule(3, "*.py", ("@py",)), Rule(5, "#notes", ("@docs",))],
        )

    def test_pattern_without_owners(self) -> None:
        self.assertEqual(parse_codeowners("/vendor/\n"), [Rule(1, "/vendor/", ())])


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        text = "* @everyone\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(text, "web/app.js"), ("@web",))
        self.assertEqual(owners_of(text, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(text, "README.md"), ("@everyone",))

    def test_order_reversal_changes_owner(self) -> None:
        text = "/web/ @web\n*.js @js\n"
        self.assertEqual(owners_of(text, "web/app.js"), ("@js",))

    def test_rule_with_invalid_owner_is_skipped(self) -> None:
        text = "* @everyone\n*.js not-a-handle\n"
        self.assertEqual(owners_of(text, "app.js"), ("@everyone",))


class TestAnchoring(unittest.TestCase):
    def test_leading_slash_anchors_at_root(self) -> None:
        text = "/build/ @ci\n"
        self.assertEqual(owners_of(text, "build/out.txt"), ("@ci",))
        self.assertIsNone(owners_of(text, "src/build/out.txt"))

    def test_bare_name_matches_at_any_depth(self) -> None:
        text = "build/ @ci\nMakefile @make\n"
        self.assertEqual(owners_of(text, "src/build/out.txt"), ("@ci",))
        self.assertEqual(owners_of(text, "a/b/Makefile"), ("@make",))
        self.assertIsNone(owners_of(text, "build"))

    def test_inner_slash_anchors(self) -> None:
        text = "docs/api @docs\n"
        self.assertEqual(owners_of(text, "docs/api/index.md"), ("@docs",))
        self.assertIsNone(owners_of(text, "site/docs/api/index.md"))


class TestWildcards(unittest.TestCase):
    def test_single_star_does_not_cross_directories(self) -> None:
        text = "docs/* @docs\n"
        self.assertEqual(owners_of(text, "docs/guide.md"), ("@docs",))
        self.assertIsNone(owners_of(text, "docs/deep/guide.md"))

    def test_double_star_spans_directories(self) -> None:
        text = "**/logs @ops\n/apps/**/test @qa\n/data/** @data\n"
        self.assertEqual(owners_of(text, "x/y/logs/a.log"), ("@ops",))
        self.assertEqual(owners_of(text, "apps/test/a.py"), ("@qa",))
        self.assertEqual(owners_of(text, "apps/a/b/test/a.py"), ("@qa",))
        self.assertEqual(owners_of(text, "data/raw/x.csv"), ("@data",))

    def test_question_mark_matches_one_character(self) -> None:
        text = "file?.txt @f\n"
        self.assertEqual(owners_of(text, "file1.txt"), ("@f",))
        self.assertIsNone(owners_of(text, "file10.txt"))


class TestOwnerHandles(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for owner in ("@octocat", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(owner), owner)
        for owner in ("octocat", "@-bad", "@a--b", "@org/", "@" + "a" * 40):
            self.assertFalse(is_valid_owner(owner), owner)


class TestAudit(unittest.TestCase):
    TEXT = (
        "* @everyone\n"  # line 1: effective only for src/main.c
        "/docs/ @docs\n"  # line 2: shadowed by line 5
        "*.go @gophers\n"  # line 3: matches nothing
        "/src/ @dev bad_handle\n"  # line 4: invalid owner, skipped
        "/docs/ @writers\n"  # line 5
        "/vendor/\n"  # line 6: explicitly unowned
        "*.py @py @dev\n"  # line 7
    )
    FILES = ["src/app.py", "docs/index.md", "vendor/lib.c", "src/main.c", "tool.py", "src/app.py"]

    def setUp(self) -> None:
        self.report = audit_coverage(parse_codeowners(self.TEXT), self.FILES)

    def test_effective_owners_per_file(self) -> None:
        self.assertEqual(
            self.report.owners,
            {
                "docs/index.md": ("@writers",),
                "src/app.py": ("@py", "@dev"),
                "src/main.c": ("@everyone",),
                "tool.py": ("@py", "@dev"),
            },
        )

    def test_unowned_paths(self) -> None:
        self.assertEqual(self.report.unowned, ("vendor/lib.c",))
        no_rules = audit_coverage(parse_codeowners("/docs/ @docs\n"), ["docs/a.md", "b.txt"])
        self.assertEqual(no_rules.unowned, ("b.txt",))

    def test_dead_rules(self) -> None:
        rules = parse_codeowners(self.TEXT)
        self.assertEqual(
            self.report.dead_rules,
            (
                DeadRule(rules[1], "shadowed", (5,)),
                DeadRule(rules[2], "unmatched"),
            ),
        )

    def test_universal_rule_is_dead_when_always_overridden(self) -> None:
        report = audit_coverage(parse_codeowners("* @all\n*.py @py\n"), ["a.py", "b/c.py"])
        self.assertEqual(report.dead_rules, (DeadRule(Rule(1, "*", ("@all",)), "shadowed", (2,)),))

    def test_invalid_owners(self) -> None:
        self.assertEqual(self.report.invalid_owners, (InvalidOwner(4, "bad_handle"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(
            list(self.report.owner_file_counts.items()),
            [("@dev", 2), ("@py", 2), ("@everyone", 1), ("@writers", 1)],
        )
        self.assertEqual(self.report.coverage_percent, 80.0)

    def test_deterministic_regardless_of_input_order(self) -> None:
        reordered = audit_coverage(parse_codeowners(self.TEXT), reversed(self.FILES))
        self.assertEqual(reordered, self.report)

    def test_empty_file_list(self) -> None:
        report = audit_coverage(parse_codeowners("* @all\n"), [])
        self.assertEqual(report.coverage_percent, 0.0)
        self.assertEqual(report.unowned, ())


if __name__ == "__main__":
    unittest.main()
