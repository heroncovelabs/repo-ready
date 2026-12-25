import unittest

from repo_ready.codeowners_audit_d25o4_157 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_ownership,
    effective_owners,
    is_valid_owner,
    parse_codeowners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return effective_owners(parse_codeowners(content), path)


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

    def test_owner_handle_validation(self) -> None:
        for handle in ("@alice", "@org/team-1", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@org/", "@" + "a" * 40, "user@host"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestPrecedence(unittest.TestCase):
    content = "* @default\n*.js @js\n/web/ @web\n/web/legacy.js @legacy\n"

    def test_last_match_wins(self) -> None:
        self.assertEqual(owners_of(self.content, "README.md"), ("@default",))
        self.assertEqual(owners_of(self.content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(self.content, "web/app.js"), ("@web",))
        self.assertEqual(owners_of(self.content, "web/legacy.js"), ("@legacy",))

    def test_order_reversal_changes_winner(self) -> None:
        self.assertEqual(owners_of("/web/ @web\n*.js @js\n", "web/app.js"), ("@js",))

    def test_empty_owner_rule_unowns_paths(self) -> None:
        self.assertEqual(owners_of("* @default\n/vendor/\n", "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        self.assertEqual(owners_of("* @default\n*.md not-a-handle\n", "a.md"), ("@default",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("build @b\n", "build/x"), ("@b",))
        self.assertEqual(owners_of("build @b\n", "src/build/x"), ("@b",))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        self.assertEqual(owners_of("/build @b\n", "build/x"), ("@b",))
        self.assertEqual(owners_of("/build @b\n", "src/build/x"), ())
        self.assertEqual(owners_of("app/build @b\n", "app/build/x"), ("@b",))
        self.assertEqual(owners_of("app/build @b\n", "src/app/build/x"), ())

    def test_trailing_slash_matches_directories_only(self) -> None:
        self.assertEqual(owners_of("logs/ @l\n", "a/logs/today.txt"), ("@l",))
        self.assertEqual(owners_of("logs/ @l\n", "logs"), ())

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        self.assertEqual(owners_of("docs/* @d\n", "docs/index.md"), ("@d",))
        self.assertEqual(owners_of("docs/* @d\n", "docs/api/index.md"), ())

    def test_glob_wildcards(self) -> None:
        self.assertEqual(owners_of("*.py @py\n", "src/pkg/mod.py"), ("@py",))
        self.assertEqual(owners_of("file?.txt @f\n", "file1.txt"), ("@f",))
        self.assertEqual(owners_of("file?.txt @f\n", "file10.txt"), ())
        self.assertEqual(owners_of("src/**/test_*.py @t\n", "src/test_a.py"), ("@t",))
        self.assertEqual(owners_of("src/**/test_*.py @t\n", "src/a/b/test_a.py"), ("@t",))
        self.assertEqual(owners_of("**/fixtures @fx\n", "a/b/fixtures/x.json"), ("@fx",))
        self.assertEqual(owners_of("/assets/** @a\n", "assets/img/logo.png"), ("@a",))


class TestAudit(unittest.TestCase):
    def test_reports_unowned_counts_and_coverage(self) -> None:
        audit = audit_ownership(
            "*.py @py @lead\n/docs/ @docs\n",
            ["src/b.py", "docs/a.md", "README.md", "src/a.py", "./src/a.py"],
        )
        self.assertEqual(
            audit.owners,
            {
                "README.md": (),
                "docs/a.md": ("@docs",),
                "src/a.py": ("@py", "@lead"),
                "src/b.py": ("@py", "@lead"),
            },
        )
        self.assertEqual(audit.unowned, ("README.md",))
        self.assertEqual(audit.owner_counts, {"@docs": 1, "@lead": 2, "@py": 2})
        self.assertEqual(list(audit.owner_counts), ["@docs", "@lead", "@py"])
        self.assertEqual(audit.coverage_percent, 75.0)

    def test_output_is_independent_of_input_order(self) -> None:
        files = ["c/x.py", "a.md", "b/y.py", "z.txt"]
        content = "*.py @py\n*.md @md\n"
        self.assertEqual(audit_ownership(content, files), audit_ownership(content, files[::-1]))

    def test_coverage_rounds_and_handles_empty_file_list(self) -> None:
        self.assertEqual(audit_ownership("a @a\n", ["a", "b", "c"]).coverage_percent, 33.33)
        self.assertEqual(audit_ownership("a @a\n", []).coverage_percent, 100.0)

    def test_dead_rules(self) -> None:
        content = "*.js @js\n/web/ @web\n*.go @go\n* @default\n"
        audit = audit_ownership(content, ["web/app.js", "lib/util.js"])
        self.assertEqual(
            audit.dead_rules,
            (
                DeadRule(OwnerRule(1, "*.js", ("@js",)), "shadowed", (4,)),
                DeadRule(OwnerRule(2, "/web/", ("@web",)), "shadowed", (4,)),
                DeadRule(OwnerRule(3, "*.go", ("@go",)), "unmatched"),
            ),
        )

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        audit = audit_ownership("*.js @js\n/web/ @web\n", ["web/app.js", "lib/util.js"])
        self.assertEqual(audit.dead_rules, ())

    def test_invalid_owner_handles(self) -> None:
        audit = audit_ownership("* @ok bad-handle\n/docs/ @org/ user@host\n", ["docs/a.md"])
        self.assertEqual(
            audit.invalid_owners,
            (
                InvalidOwner(1, "bad-handle"),
                InvalidOwner(2, "@org/"),
                InvalidOwner(2, "user@host"),
            ),
        )
        self.assertEqual(audit.unowned, ("docs/a.md",))
        self.assertEqual(audit.dead_rules, ())


if __name__ == "__main__":
    unittest.main()
