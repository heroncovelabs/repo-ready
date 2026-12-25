import unittest

from repo_ready.codeowners_audit_d24e1_190 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_ownership,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# header\n\n*.py @py-team  # trailing comment\n\\#notes @alice\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py-team",)),
                OwnerRule(4, "\\#notes", ("@alice",)),
            ),
        )

    def test_escaped_hash_pattern_matches_literal_file(self) -> None:
        self.assertEqual(owners_of("\\#notes @alice\n", "#notes"), ("@alice",))

    def test_owner_handle_validation(self) -> None:
        for handle in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@org/", "not-an-email@"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestMatching(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @everyone\n*.js @js-team\n/src/legacy/ @legacy\n"
        self.assertEqual(owners_of(content, "README.md"), ("@everyone",))
        self.assertEqual(owners_of(content, "src/app.js"), ("@js-team",))
        self.assertEqual(owners_of(content, "src/legacy/old.js"), ("@legacy",))

    def test_precedence_follows_file_order_not_specificity(self) -> None:
        content = "/src/legacy/ @legacy\n*.js @js-team\n"
        self.assertEqual(owners_of(content, "src/legacy/old.js"), ("@js-team",))

    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        content = "build/ @builders\n"
        self.assertEqual(owners_of(content, "build/out.txt"), ("@builders",))
        self.assertEqual(owners_of(content, "pkg/a/build/out.txt"), ("@builders",))
        self.assertEqual(owners_of(content, "build"), ())

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        content = "/build/ @builders\n"
        self.assertEqual(owners_of(content, "build/out.txt"), ("@builders",))
        self.assertEqual(owners_of(content, "pkg/build/out.txt"), ())

    def test_inner_slash_anchors_pattern(self) -> None:
        content = "docs/api @writers\n"
        self.assertEqual(owners_of(content, "docs/api/index.md"), ("@writers",))
        self.assertEqual(owners_of(content, "site/docs/api/index.md"), ())

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        content = "docs/* @writers\n"
        self.assertEqual(owners_of(content, "docs/intro.md"), ("@writers",))
        self.assertEqual(owners_of(content, "docs/guide/intro.md"), ())

    def test_wildcards_do_not_cross_slashes(self) -> None:
        self.assertEqual(owners_of("/src/*.py @py\n", "src/a.py"), ("@py",))
        self.assertEqual(owners_of("/src/*.py @py\n", "src/pkg/a.py"), ())
        self.assertEqual(owners_of("/v?/api @api\n", "v1/api/x"), ("@api",))
        self.assertEqual(owners_of("/v?/api @api\n", "v10/api/x"), ())

    def test_double_star_spans_directories(self) -> None:
        content = "src/**/tests @qa\n"
        self.assertEqual(owners_of(content, "src/tests/a.py"), ("@qa",))
        self.assertEqual(owners_of(content, "src/a/b/tests/a.py"), ("@qa",))
        self.assertEqual(owners_of("/logs/** @ops\n", "logs/a/b.log"), ("@ops",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        content = "* @everyone\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_skipped(self) -> None:
        content = "* @everyone\n*.md @docs not-a-handle\n"
        self.assertEqual(owners_of(content, "README.md"), ("@everyone",))


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# global fallback is missing on purpose\n"
        "*.py @py-team\n"
        "/src/ @core @py-team\n"
        "/docs/ @writers\n"
        "*.md @docs bogus\n"
        "/scripts/ @ops\n"
    )
    FILES = ["src/a.py", "./src/b.py", "src/a.py", "tools/c.py", "README.md", "Makefile"]

    def test_assignments_and_unowned(self) -> None:
        audit = audit_ownership(self.CONTENT, self.FILES)
        self.assertEqual(
            audit.assignments,
            {
                "Makefile": (),
                "README.md": (),
                "src/a.py": ("@core", "@py-team"),
                "src/b.py": ("@core", "@py-team"),
                "tools/c.py": ("@py-team",),
            },
        )
        self.assertEqual(audit.unowned, ("Makefile", "README.md"))

    def test_owner_counts_and_coverage(self) -> None:
        audit = audit_ownership(self.CONTENT, self.FILES)
        self.assertEqual(audit.owner_counts, {"@core": 2, "@py-team": 3})
        self.assertEqual(list(audit.owner_counts), ["@core", "@py-team"])
        self.assertEqual(audit.coverage_percent, 60.0)

    def test_coverage_rounds_and_handles_empty_list(self) -> None:
        self.assertEqual(audit_ownership("/a/ @x\n", ["a/1", "b", "c"]).coverage_percent, 33.33)
        self.assertEqual(audit_ownership("* @x\n", []).coverage_percent, 100.0)

    def test_invalid_owner_handles(self) -> None:
        audit = audit_ownership(self.CONTENT, self.FILES)
        self.assertEqual(audit.invalid_owners, (InvalidOwner(5, "bogus"),))

    def test_dead_rules(self) -> None:
        audit = audit_ownership(self.CONTENT, self.FILES)
        rules = {rule.line: rule for rule in audit.rules}
        self.assertEqual(
            audit.dead_rules,
            (
                DeadRule(rules[4], "unmatched"),
                DeadRule(rules[6], "unmatched"),
            ),
        )

    def test_shadowed_rule_reports_overriding_lines(self) -> None:
        content = "/src/*.py @a\n/src/ @b\n*.py @c\n"
        audit = audit_ownership(content, ["src/x.py", "src/y.txt"])
        rules = {rule.line: rule for rule in audit.rules}
        self.assertEqual(audit.dead_rules, (DeadRule(rules[1], "shadowed", (3,)),))
        self.assertEqual(audit.assignments["src/y.txt"], ("@b",))

    def test_audit_is_deterministic_regardless_of_input_order(self) -> None:
        first = audit_ownership(self.CONTENT, self.FILES)
        second = audit_ownership(self.CONTENT, list(reversed(self.FILES)))
        self.assertEqual(first, second)
        self.assertEqual(list(first.assignments), sorted(first.assignments))


if __name__ == "__main__":
    unittest.main()
