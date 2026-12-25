import unittest

from repo_ready.codeowners_audit_d25o1_128 import (
    DeadRule,
    InvalidOwner,
    Rule,
    audit_coverage,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


def owners_of(text: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(text), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# heading\n\n*.py @py  # trailing comment\n"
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
        for handle in ("octocat", "@-bad", "@a--b", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        text = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(text, "README.md"), ("@default",))
        self.assertEqual(owners_of(text, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(text, "web/app.js"), ("@web",))

    def test_order_reversal_changes_owner(self) -> None:
        text = "/web/ @web\n*.js @js\n"
        self.assertEqual(owners_of(text, "web/app.js"), ("@js",))

    def test_empty_owner_rule_unowns_paths(self) -> None:
        text = "* @default\n/vendor/\n"
        self.assertEqual(owners_of(text, "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        text = "* @default\n/web/ not-a-handle\n"
        self.assertEqual(owners_of(text, "web/app.js"), ("@default",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("logs @ops\n", "a/b/logs/x.txt"), ("@ops",))
        self.assertEqual(owners_of("apps/ @ops\n", "src/apps/main.py"), ("@ops",))

    def test_anchored_patterns_match_only_from_root(self) -> None:
        self.assertEqual(owners_of("/logs @ops\n", "logs/x.txt"), ("@ops",))
        self.assertEqual(owners_of("/logs @ops\n", "a/logs/x.txt"), ())
        self.assertEqual(owners_of("build/logs @ops\n", "build/logs/x"), ("@ops",))
        self.assertEqual(owners_of("build/logs @ops\n", "src/build/logs/x"), ())

    def test_trailing_slash_matches_directories_only(self) -> None:
        self.assertEqual(owners_of("docs/ @docs\n", "docs"), ())
        self.assertEqual(owners_of("docs/ @docs\n", "docs/a/b.md"), ("@docs",))

    def test_single_star_segment_matches_direct_children(self) -> None:
        self.assertEqual(owners_of("docs/* @docs\n", "docs/intro.md"), ("@docs",))
        self.assertEqual(owners_of("docs/* @docs\n", "docs/guide/intro.md"), ())

    def test_wildcards_do_not_cross_slashes(self) -> None:
        self.assertEqual(owners_of("/src/*.py @py\n", "src/a.py"), ("@py",))
        self.assertEqual(owners_of("/src/*.py @py\n", "src/pkg/a.py"), ())
        self.assertEqual(owners_of("/v?.txt @v\n", "v1.txt"), ("@v",))

    def test_double_star_spans_directories(self) -> None:
        self.assertEqual(owners_of("**/logs @ops\n", "a/b/logs/x"), ("@ops",))
        self.assertEqual(owners_of("/a/**/z.txt @z\n", "a/z.txt"), ("@z",))
        self.assertEqual(owners_of("/a/**/z.txt @z\n", "a/b/c/z.txt"), ("@z",))
        self.assertEqual(owners_of("/a/** @a\n", "a/b/c.txt"), ("@a",))


class TestAudit(unittest.TestCase):
    TEXT = (
        "* @default\n"
        "/docs/ @docs\n"
        "*.md @writers\n"
        "/web/ bad-handle @web\n"
        "/missing/ @ghost\n"
        "/vendor/\n"
    )
    FILES = ["README.md", "docs/guide.md", "src/main.py", "./vendor/lib.c", "src/main.py"]

    def test_resolves_owners_and_unowned_paths(self) -> None:
        report = audit_coverage(self.TEXT, self.FILES)
        self.assertEqual(
            report.owners,
            {
                "README.md": ("@writers",),
                "docs/guide.md": ("@writers",),
                "src/main.py": ("@default",),
                "vendor/lib.c": (),
            },
        )
        self.assertEqual(report.unowned, ("vendor/lib.c",))

    def test_detects_dead_rules(self) -> None:
        report = audit_coverage(self.TEXT, self.FILES)
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(Rule(2, "/docs/", ("@docs",)), "shadowed", (3,)),
                DeadRule(Rule(5, "/missing/", ("@ghost",)), "unmatched"),
            ),
        )

    def test_reports_invalid_owner_handles(self) -> None:
        report = audit_coverage(self.TEXT, self.FILES)
        self.assertEqual(report.invalid_owners, (InvalidOwner(4, "/web/", "bad-handle"),))

    def test_owner_counts_and_coverage_are_deterministic(self) -> None:
        report = audit_coverage(self.TEXT, self.FILES)
        self.assertEqual(report.owner_counts, (("@writers", 2), ("@default", 1)))
        self.assertEqual(report.coverage_percent, 75.0)
        self.assertEqual(audit_coverage(self.TEXT, reversed(self.FILES)), report)

    def test_coverage_rounds_and_handles_empty_input(self) -> None:
        report = audit_coverage("/a @x\n", ["a", "b", "c"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(report.unowned, ("b", "c"))
        self.assertEqual(audit_coverage("", []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
