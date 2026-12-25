import unittest

from repo_ready.codeowners_audit_d25o2_169 import (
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
            "# leading comment\n\n*.py @py-team  # trailing comment\n"
            "   \ndocs/ @org/docs dev@example.com\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py-team",)),
                OwnerRule(5, "docs/", ("@org/docs", "dev@example.com")),
            ),
        )

    def test_escaped_hash_pattern_is_a_rule(self) -> None:
        rules = parse_codeowners("\\#notes.md @alice\n")
        self.assertEqual(rules, (OwnerRule(1, "\\#notes.md", ("@alice",)),))
        self.assertEqual(owners_of("\\#notes.md @alice\n", "#notes.md"), ("@alice",))

    def test_owner_handle_validation(self) -> None:
        for handle in ("@alice", "@my-org/core_team", "dev.ops@example.co.uk"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@a--b", "@org/", "@" + "a" * 40, "user@host"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @everyone\n*.js @js\n/src/ @src\n"
        self.assertEqual(owners_of(content, "src/app.js"), ("@src",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "README.md"), ("@everyone",))

    def test_order_reversal_changes_owner(self) -> None:
        content = "/src/ @src\n*.js @js\n* @everyone\n"
        self.assertEqual(owners_of(content, "src/app.js"), ("@everyone",))

    def test_later_rule_without_owners_unowns(self) -> None:
        content = "* @everyone\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())
        self.assertEqual(owners_of(content, "main.c"), ("@everyone",))

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        content = "* @everyone\n*.md not-a-handle\n"
        self.assertEqual(owners_of(content, "README.md"), ("@everyone",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        content = "build/ @build\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@build",))
        self.assertEqual(owners_of(content, "pkg/build/out.o"), ("@build",))
        self.assertEqual(owners_of(content, "build"), ())

    def test_leading_slash_anchors_to_root(self) -> None:
        content = "/build/ @build\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@build",))
        self.assertEqual(owners_of(content, "pkg/build/out.o"), ())

    def test_inner_slash_anchors_to_root(self) -> None:
        content = "docs/api @api\n"
        self.assertEqual(owners_of(content, "docs/api/index.md"), ("@api",))
        self.assertEqual(owners_of(content, "site/docs/api/index.md"), ())

    def test_directory_prefix_without_trailing_slash(self) -> None:
        content = "/apps/github @gh\n"
        self.assertEqual(owners_of(content, "apps/github"), ("@gh",))
        self.assertEqual(owners_of(content, "apps/github/x/y.py"), ("@gh",))
        self.assertEqual(owners_of(content, "apps/githubber.py"), ())

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        content = "docs/* @docs\n"
        self.assertEqual(owners_of(content, "docs/guide.md"), ("@docs",))
        self.assertEqual(owners_of(content, "docs/deep/guide.md"), ())

    def test_wildcards(self) -> None:
        content = "*.py @py\n/src/**/test_?.py @tests\n**/logs @logs\n"
        self.assertEqual(owners_of(content, "a/b/c.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/test_a.py"), ("@tests",))
        self.assertEqual(owners_of(content, "src/x/y/test_b.py"), ("@tests",))
        self.assertEqual(owners_of(content, "src/x/test_ab.py"), ("@py",))
        self.assertEqual(owners_of(content, "deep/logs/today.txt"), ("@logs",))

    def test_path_normalization(self) -> None:
        self.assertEqual(owners_of("/src/ @src\n", "./src/a.py"), ("@src",))
        self.assertEqual(owners_of("/src/ @src\n", "/src/a.py"), ("@src",))


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# global fallback\n"
        "*.md @docs\n"
        "* @core\n"
        "/src/ @backend @org/reviewers\n"
        "/legacy/ @old\n"
        "/vendor/\n"
        "*.rs bad-handle\n"
    )
    PATHS = [
        "src/api.py",
        "README.md",
        "vendor/lib.c",
        "src/api.py",
        "setup.cfg",
        "src/util.py",
    ]

    def test_resolves_owners_for_every_path(self) -> None:
        audit = audit_ownership(self.CONTENT, self.PATHS)
        self.assertEqual(
            audit.owners_by_path,
            (
                ("README.md", ("@core",)),
                ("setup.cfg", ("@core",)),
                ("src/api.py", ("@backend", "@org/reviewers")),
                ("src/util.py", ("@backend", "@org/reviewers")),
                ("vendor/lib.c", ()),
            ),
        )

    def test_unowned_files(self) -> None:
        audit = audit_ownership(self.CONTENT, self.PATHS)
        self.assertEqual(audit.unowned, ("vendor/lib.c",))
        self.assertEqual(audit_ownership("", ["a.py", "b.py"]).unowned, ("a.py", "b.py"))

    def test_dead_rules(self) -> None:
        audit = audit_ownership(self.CONTENT, self.PATHS)
        rules = parse_codeowners(self.CONTENT)
        self.assertEqual(
            audit.dead_rules,
            (DeadRule(rules[0], "shadowed"), DeadRule(rules[3], "unmatched")),
        )

    def test_invalid_owner_handles(self) -> None:
        audit = audit_ownership(self.CONTENT, self.PATHS)
        self.assertEqual(audit.invalid_owners, (InvalidOwner(7, "bad-handle"),))

    def test_owner_counts_and_coverage(self) -> None:
        audit = audit_ownership(self.CONTENT, self.PATHS)
        self.assertEqual(
            audit.owner_counts,
            (("@backend", 2), ("@core", 2), ("@org/reviewers", 2)),
        )
        self.assertEqual(audit.coverage_percent, 80.0)

    def test_deterministic_regardless_of_input_order(self) -> None:
        forward = audit_ownership(self.CONTENT, self.PATHS)
        backward = audit_ownership(self.CONTENT, list(reversed(self.PATHS)))
        self.assertEqual(forward, backward)

    def test_coverage_rounding_and_empty_paths(self) -> None:
        audit = audit_ownership("/a/ @x\n", ["a/1", "b/2", "c/3"])
        self.assertEqual(audit.coverage_percent, 33.33)
        self.assertEqual(audit_ownership("* @x\n", []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
