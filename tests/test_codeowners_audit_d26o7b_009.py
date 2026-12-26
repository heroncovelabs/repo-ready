import unittest

from repo_ready.codeowners_audit_d26o7b_009 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    effective_owners,
    is_valid_owner,
    parse_codeowners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return effective_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# heading\n\n*.py @py-team  # trailing\n"
            "docs/ @org/docs dev@example.com\n\\#notes @me\n/empty\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py-team",)),
                OwnerRule(4, "docs/", ("@org/docs", "dev@example.com")),
                OwnerRule(5, "\\#notes", ("@me",)),
                OwnerRule(6, "/empty", ()),
            ),
        )

    def test_escaped_hash_pattern_matches_literal_name(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "#notes"), ("@me",))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @all\n*.py @py\n/src/ @src\n"
        self.assertEqual(owners_of(content, "README.md"), ("@all",))
        self.assertEqual(owners_of(content, "tools/run.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@src",))

    def test_order_reversal_changes_winner(self) -> None:
        content = "/src/ @src\n*.py @py\n* @all\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@all",))

    def test_empty_owner_rule_unowns_matches(self) -> None:
        self.assertEqual(owners_of("* @all\n/vendor/\n", "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        content = "* @all\n*.py @py not-a-handle\n"
        self.assertEqual(owners_of(content, "app.py"), ("@all",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("build/ @b\n", "a/b/build/out.o"), ("@b",))
        self.assertEqual(owners_of("Makefile @m\n", "pkg/Makefile"), ("@m",))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        self.assertEqual(owners_of("/build/ @b\n", "build/out.o"), ("@b",))
        self.assertEqual(owners_of("/build/ @b\n", "a/build/out.o"), ())
        self.assertEqual(owners_of("docs/api @d\n", "docs/api/x.md"), ("@d",))
        self.assertEqual(owners_of("docs/api @d\n", "site/docs/api/x.md"), ())

    def test_anchored_property(self) -> None:
        anchored = [rule.anchored for rule in parse_codeowners("/a @x\na/b @x\nc/ @x\n*.js @x\n")]
        self.assertEqual(anchored, [True, True, False, False])

    def test_directory_prefix_owns_descendants_only(self) -> None:
        self.assertEqual(owners_of("docs/ @d\n", "docs/a/b.md"), ("@d",))
        self.assertEqual(owners_of("docs/ @d\n", "docs"), ())

    def test_single_star_segment_matches_direct_children(self) -> None:
        self.assertEqual(owners_of("docs/* @d\n", "docs/a.md"), ("@d",))
        self.assertEqual(owners_of("docs/* @d\n", "docs/sub/a.md"), ())

    def test_wildcards(self) -> None:
        self.assertEqual(owners_of("*.js @js\n", "web/app.js"), ("@js",))
        self.assertEqual(owners_of("src/*.js @js\n", "src/lib/app.js"), ())
        self.assertEqual(owners_of("src/**/test_?.py @t\n", "src/a/b/test_x.py"), ("@t",))
        self.assertEqual(owners_of("src/**/test_?.py @t\n", "src/test_x.py"), ("@t",))
        self.assertEqual(owners_of("**/logs @l\n", "a/logs/x.log"), ("@l",))
        self.assertEqual(owners_of("/assets/** @a\n", "assets/i/x.png"), ("@a",))


class TestOwnerHandles(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for handle in ("@octocat", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("octocat", "@-bad", "@a--b", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# global fallback\n"
        "*.md @docs\n"
        "/legacy/ @old\n"
        "* @core\n"
        "/src/ @core @org/backend\n"
        "/vendor/\n"
        "/missing/ @ghost\n"
        "*.txt bad-handle\n"
    )
    FILES = [
        "README.md",
        "src/app.py",
        "src/util.py",
        "vendor/lib.c",
        "legacy/old.py",
        "./README.md",
    ]

    def setUp(self) -> None:
        self.report = audit_coverage(self.CONTENT, self.FILES)

    def test_resolves_owners_for_deduplicated_files(self) -> None:
        self.assertEqual(
            self.report.owners_by_path,
            {
                "README.md": ("@core",),
                "legacy/old.py": ("@core",),
                "src/app.py": ("@core", "@org/backend"),
                "src/util.py": ("@core", "@org/backend"),
                "vendor/lib.c": (),
            },
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("vendor/lib.c",))

    def test_dead_rules(self) -> None:
        self.assertEqual(
            self.report.dead_rules,
            (
                DeadRule(2, "*.md", "shadowed", (4,)),
                DeadRule(3, "/legacy/", "shadowed", (4,)),
                DeadRule(7, "/missing/", "no-match"),
            ),
        )

    def test_invalid_owner_handles(self) -> None:
        self.assertEqual(self.report.invalid_owners, (InvalidOwner(8, "*.txt", "bad-handle"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(self.report.owner_counts, (("@core", 4), ("@org/backend", 2)))
        self.assertEqual(self.report.total_files, 5)
        self.assertEqual(self.report.owned_files, 4)
        self.assertEqual(self.report.coverage_percent, 80.0)

    def test_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(audit_coverage(self.CONTENT, reversed(self.FILES)), self.report)

    def test_coverage_rounding_and_empty_inputs(self) -> None:
        self.assertEqual(audit_coverage("a @x\n", ["a", "b", "c"]).coverage_percent, 33.33)
        empty = audit_coverage("", [])
        self.assertEqual(empty.coverage_percent, 100.0)
        self.assertEqual(empty.owner_counts, ())

    def test_no_rules_leaves_everything_unowned(self) -> None:
        report = audit_coverage("# nothing yet\n", ["b.py", "a.py"])
        self.assertEqual(report.unowned, ("a.py", "b.py"))
        self.assertEqual(report.coverage_percent, 0.0)


if __name__ == "__main__":
    unittest.main()
