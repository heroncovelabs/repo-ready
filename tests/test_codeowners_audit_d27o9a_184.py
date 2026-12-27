import unittest

from repo_ready.codeowners_audit_d27o9a_184 import (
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

    def test_escaped_hash_pattern_matches_literal_name(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "#notes"), ("@me",))

    def test_owner_handle_validation(self) -> None:
        for handle in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@org/", "@" + "a" * 40, "user@host"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @all\n*.py @py\n/src/legacy/ @legacy\n"
        self.assertEqual(owners_of(content, "README.md"), ("@all",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversed_changes_winner(self) -> None:
        content = "/src/legacy/ @legacy\n*.py @py\n* @all\n"
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@all",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        self.assertEqual(owners_of("* @all\n/vendor/\n", "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        self.assertEqual(owners_of("* @all\n*.py not-a-handle\n", "a.py"), ("@all",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("build/ @b\n", "pkg/build/out.o"), ("@b",))
        self.assertEqual(owners_of("*.md @docs\n", "a/b/c.md"), ("@docs",))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        self.assertEqual(owners_of("/build/ @b\n", "build/out.o"), ("@b",))
        self.assertEqual(owners_of("/build/ @b\n", "pkg/build/out.o"), ())
        self.assertEqual(owners_of("docs/api @d\n", "docs/api/x.md"), ("@d",))
        self.assertEqual(owners_of("docs/api @d\n", "site/docs/api/x.md"), ())

    def test_directory_prefix_does_not_match_similar_names(self) -> None:
        self.assertEqual(owners_of("/src/ @s\n", "src2/a.py"), ())
        self.assertEqual(owners_of("/src/ @s\n", "src"), ())

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        content = "docs/* @d\n"
        self.assertEqual(owners_of(content, "docs/index.md"), ("@d",))
        self.assertEqual(owners_of(content, "docs/guide/intro.md"), ())

    def test_double_star_and_question_mark(self) -> None:
        self.assertEqual(owners_of("**/logs @l\n", "a/b/logs/x.txt"), ("@l",))
        self.assertEqual(owners_of("/data/** @d\n", "data/x/y.csv"), ("@d",))
        self.assertEqual(owners_of("v?.txt @v\n", "v1.txt"), ("@v",))
        self.assertEqual(owners_of("v?.txt @v\n", "v10.txt"), ())


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# owners\n"
        "*.py @py\n"
        "/src/ @src\n"
        "*.rs @rust\n"
        "/docs/ @org/docs bad handle\n"
        "README.md @alice @org/docs\n"
    )
    FILES = ["src/app.py", "src/util.py", "README.md", "docs/guide.md", "setup.py", "src/app.py"]

    def test_resolves_effective_owners_and_unowned(self) -> None:
        report = audit_ownership(self.CONTENT, self.FILES)
        self.assertEqual(
            report.owners,
            {
                "README.md": ("@alice", "@org/docs"),
                "docs/guide.md": (),
                "setup.py": ("@py",),
                "src/app.py": ("@src",),
                "src/util.py": ("@src",),
            },
        )
        self.assertEqual(report.unowned, ("docs/guide.md",))

    def test_detects_dead_rules(self) -> None:
        report = audit_ownership("/src/ @a\n/src/ @b\n*.go @go\n", ["src/a.py"])
        first, _, go = parse_codeowners("/src/ @a\n/src/ @b\n*.go @go\n")
        self.assertEqual(
            report.dead_rules,
            (DeadRule(first, "shadowed", (2,)), DeadRule(go, "no-match")),
        )

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_ownership(self.CONTENT, self.FILES)
        self.assertEqual(
            [(dead.rule.line, dead.reason) for dead in report.dead_rules],
            [(4, "no-match")],
        )

    def test_reports_invalid_owner_handles(self) -> None:
        report = audit_ownership(self.CONTENT, self.FILES)
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(5, "bad"), InvalidOwner(5, "handle")),
        )

    def test_owner_counts_and_coverage_are_deterministic(self) -> None:
        report = audit_ownership(self.CONTENT, self.FILES)
        self.assertEqual(
            report.owner_counts,
            (("@alice", 1), ("@org/docs", 1), ("@py", 1), ("@src", 2)),
        )
        self.assertEqual(report.coverage_percent, 80.0)
        reordered = audit_ownership(self.CONTENT, reversed(self.FILES))
        self.assertEqual(reordered, report)

    def test_coverage_rounding_and_empty_listing(self) -> None:
        report = audit_ownership("/a/ @x\n", ["a/1", "b/2", "c/3"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(report.unowned, ("b/2", "c/3"))
        self.assertEqual(audit_ownership("* @x\n", []).coverage_percent, 100.0)

    def test_rejects_paths_outside_repository(self) -> None:
        with self.assertRaises(ValueError):
            audit_ownership("* @x\n", ["../secret"])


if __name__ == "__main__":
    unittest.main()
