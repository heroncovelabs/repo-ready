import unittest

from repo_ready.codeowners_audit_d26o8a_184 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    effective_owners,
    is_valid_owner,
    parse_rules,
    pattern_matches,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return effective_owners(parse_rules(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_rules(
            "# header\n\n*.py @py  # trailing\n  \ndocs/ @org/docs dev@example.com\n"
            "\\#notes @me\n/vendor\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py",)),
                OwnerRule(5, "docs/", ("@org/docs", "dev@example.com")),
                OwnerRule(6, "\\#notes", ("@me",)),
                OwnerRule(7, "/vendor", ()),
            ),
        )

    def test_owner_handles(self) -> None:
        for handle in ("@alice", "@my-org/core_team", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@org/", "@" + "a" * 40, "dev@local"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestMatching(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("*.md", "README.md"))
        self.assertTrue(pattern_matches("*.md", "docs/guide/intro.md"))
        self.assertTrue(pattern_matches("build/", "pkg/build/out.o"))
        self.assertFalse(pattern_matches("build/", "build"))

    def test_anchored_pattern_matches_from_root_only(self) -> None:
        self.assertTrue(pattern_matches("/build/", "build/out.o"))
        self.assertFalse(pattern_matches("/build/", "pkg/build/out.o"))
        self.assertTrue(pattern_matches("docs/api", "docs/api/index.md"))
        self.assertFalse(pattern_matches("docs/api", "src/docs/api/index.md"))

    def test_directory_prefix_and_single_level_star(self) -> None:
        self.assertTrue(pattern_matches("/src", "src/a/b.py"))
        self.assertTrue(pattern_matches("docs/*", "docs/a.md"))
        self.assertFalse(pattern_matches("docs/*", "docs/sub/a.md"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(pattern_matches("**/logs", "a/b/logs/x.log"))
        self.assertTrue(pattern_matches("src/**/test_*.py", "src/test_a.py"))
        self.assertTrue(pattern_matches("src/**/test_*.py", "src/x/y/test_a.py"))
        self.assertTrue(pattern_matches("/lib/**", "lib/a/b.c"))
        self.assertTrue(pattern_matches("file?.txt", "file1.txt"))
        self.assertFalse(pattern_matches("file?.txt", "file12.txt"))
        self.assertFalse(pattern_matches("src/*.py", "src/pkg/a.py"))

    def test_escaped_hash(self) -> None:
        self.assertTrue(pattern_matches("\\#notes", "a/#notes"))


class TestPrecedence(unittest.TestCase):
    CONTENT = "* @default\n*.js @js\n/web/ @web\n/web/vendor/\n"

    def test_last_match_wins(self) -> None:
        self.assertEqual(owners_of(self.CONTENT, "README.md"), ("@default",))
        self.assertEqual(owners_of(self.CONTENT, "lib/a.js"), ("@js",))
        self.assertEqual(owners_of(self.CONTENT, "web/app.js"), ("@web",))

    def test_later_ownerless_rule_unowns(self) -> None:
        self.assertEqual(owners_of(self.CONTENT, "web/vendor/x.js"), ())

    def test_order_reversal_changes_winner(self) -> None:
        self.assertEqual(owners_of("/web/ @web\n*.js @js\n", "web/app.js"), ("@js",))

    def test_rule_with_invalid_owner_is_skipped(self) -> None:
        self.assertEqual(owners_of("* @default\n*.py nobody\n", "a.py"), ("@default",))


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# ownership\n"
        "*.py @py\n"
        "/src/ @core @py\n"
        "/docs/ @docs\n"
        "/legacy/ @old\n"
        "*.cfg bad-handle\n"
    )
    FILES = ["src/b.py", "src/a.py", "docs/index.md", "tools/run.py", "setup.cfg", "LICENSE"]

    def setUp(self) -> None:
        self.report = audit_coverage(self.CONTENT, self.FILES)

    def test_effective_owners_and_unowned(self) -> None:
        self.assertEqual(self.report.owners["src/a.py"], ("@core", "@py"))
        self.assertEqual(self.report.owners["tools/run.py"], ("@py",))
        self.assertEqual(self.report.unowned, ("LICENSE", "setup.cfg"))
        self.assertEqual(list(self.report.owners), sorted(self.FILES))

    def test_dead_rules(self) -> None:
        self.assertEqual(
            self.report.dead_rules,
            (DeadRule(5, "/legacy/", "unmatched"),),
        )
        shadowed = audit_coverage("/src/*.py @a\n/src/ @b\n", ["src/x.py"])
        self.assertEqual(shadowed.dead_rules, (DeadRule(1, "/src/*.py", "shadowed", (2,)),))

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_coverage("* @all\n/src/ @src\n", ["src/a.py", "README"])
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owner_handles(self) -> None:
        self.assertEqual(self.report.invalid_owners, (InvalidOwner(6, "bad-handle"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(
            self.report.owner_counts,
            (("@py", 3), ("@core", 2), ("@docs", 1)),
        )
        self.assertEqual(self.report.coverage_percent, 66.67)

    def test_deterministic_regardless_of_input_order(self) -> None:
        reordered = audit_coverage(self.CONTENT, reversed(self.FILES + ["src/a.py"]))
        self.assertEqual(reordered, self.report)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_coverage("* @all\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.unowned, ())
        self.assertEqual(report.dead_rules, (DeadRule(1, "*", "unmatched"),))

    def test_no_rules_leaves_everything_unowned(self) -> None:
        report = audit_coverage("# nothing yet\n", ["a.txt", "b/c.txt"])
        self.assertEqual(report.unowned, ("a.txt", "b/c.txt"))
        self.assertEqual(report.coverage_percent, 0.0)
        self.assertEqual(report.owner_counts, ())


if __name__ == "__main__":
    unittest.main()
