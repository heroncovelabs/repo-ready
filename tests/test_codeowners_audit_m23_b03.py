import unittest

from repo_ready.codeowners_audit_m23_b03 import (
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
    def test_skips_comments_and_keeps_line_numbers(self) -> None:
        rules = parse_codeowners(
            "# header\n\n*.py @py  # trailing\ndocs/ @org/docs dev@example.com\n"
            "\\#notes @me\n/empty\n"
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
        for token in ("@alice", "@my-org/web_team", "dev@example.com"):
            self.assertTrue(is_valid_owner(token), token)
        for token in ("alice", "@-bad", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(token), token)


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @all\n*.py @py\n/src/ @src\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@src",))
        self.assertEqual(owners_of(content, "tools/run.py"), ("@py",))
        self.assertEqual(owners_of(content, "README.md"), ("@all",))

    def test_order_reversal_changes_owner(self) -> None:
        self.assertEqual(owners_of("/src/ @src\n*.py @py\n", "src/app.py"), ("@py",))

    def test_ownerless_rule_clears_ownership(self) -> None:
        self.assertEqual(owners_of("* @all\n/vendor/\n", "vendor/lib.js"), ())

    def test_rule_with_invalid_owner_is_skipped(self) -> None:
        self.assertEqual(owners_of("* @all\n*.py @ok not-a-handle\n", "a.py"), ("@all",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("build/ @b\n", "pkg/build/out.o"), ("@b",))
        self.assertEqual(owners_of("*.md @d\n", "a/b/c.md"), ("@d",))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        content = "/build/ @b\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@b",))
        self.assertEqual(owners_of(content, "pkg/build/out.o"), ())

    def test_inner_slash_anchors_pattern(self) -> None:
        content = "docs/api @a\n"
        self.assertEqual(owners_of(content, "docs/api/index.md"), ("@a",))
        self.assertEqual(owners_of(content, "x/docs/api/index.md"), ())

    def test_directory_prefix_owns_nested_files(self) -> None:
        self.assertEqual(owners_of("/apps @a\n", "apps/web/src/main.ts"), ("@a",))

    def test_trailing_slash_matches_directories_only(self) -> None:
        self.assertEqual(owners_of("logs/ @l\n", "logs"), ())
        self.assertEqual(owners_of("logs/ @l\n", "logs/today.txt"), ("@l",))

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        content = "docs/* @d\n"
        self.assertEqual(owners_of(content, "docs/intro.md"), ("@d",))
        self.assertEqual(owners_of(content, "docs/guide/setup.md"), ())

    def test_wildcards_do_not_cross_slash(self) -> None:
        self.assertEqual(owners_of("/src/*.py @p\n", "src/pkg/mod.py"), ())
        self.assertEqual(owners_of("/v?.txt @v\n", "v1.txt"), ("@v",))

    def test_double_star_spans_directories(self) -> None:
        self.assertEqual(owners_of("/src/**/test_*.py @t\n", "src/test_a.py"), ("@t",))
        self.assertEqual(owners_of("/src/**/test_*.py @t\n", "src/a/b/test_c.py"), ("@t",))
        self.assertEqual(owners_of("/assets/** @a\n", "assets/img/x.png"), ("@a",))


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# owners\n"
        "*.js @web\n"
        "* @all\n"
        "/docs/ @docs dev@example.com\n"
        "/legacy/ @old\n"
        "/scripts/ @ops bad_handle\n"
        "/vendor/\n"
    )
    FILES = ["docs/a.md", "src/app.js", "README.md", "scripts/x.sh", "vendor/v.js", "docs/a.md"]

    def setUp(self) -> None:
        self.audit = audit_ownership(self.CONTENT, self.FILES)

    def test_effective_owners_per_file(self) -> None:
        self.assertEqual(
            self.audit.owners,
            {
                "README.md": ("@all",),
                "docs/a.md": ("@docs", "dev@example.com"),
                "scripts/x.sh": ("@all",),
                "src/app.js": ("@all",),
                "vendor/v.js": (),
            },
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(self.audit.unowned, ("vendor/v.js",))

    def test_dead_rules(self) -> None:
        self.assertEqual(
            self.audit.dead_rules,
            (
                DeadRule(2, "*.js", "shadowed", (3, 7)),
                DeadRule(5, "/legacy/", "unmatched"),
            ),
        )

    def test_invalid_owner_handles(self) -> None:
        self.assertEqual(self.audit.invalid_owners, (InvalidOwner(6, "bad_handle"),))

    def test_owner_counts_are_sorted_and_deterministic(self) -> None:
        self.assertEqual(
            list(self.audit.owner_counts.items()),
            [("@all", 3), ("@docs", 1), ("dev@example.com", 1)],
        )
        shuffled = audit_ownership(self.CONTENT, list(reversed(self.FILES)))
        self.assertEqual(shuffled, self.audit)

    def test_coverage_percent(self) -> None:
        self.assertEqual(self.audit.coverage_percent, 80.0)
        self.assertEqual(audit_ownership("/a @x\n", ["a", "b", "c"]).coverage_percent, 33.33)

    def test_empty_file_list_is_fully_covered(self) -> None:
        self.assertEqual(audit_ownership("* @all\n", []).coverage_percent, 100.0)

    def test_no_rules_leaves_everything_unowned(self) -> None:
        audit = audit_ownership("# nothing yet\n", ["a.txt"])
        self.assertEqual(audit.unowned, ("a.txt",))
        self.assertEqual(audit.coverage_percent, 0.0)


if __name__ == "__main__":
    unittest.main()
