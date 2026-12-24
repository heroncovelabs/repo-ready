import unittest

from repo_ready.codeowners_audit_d24a6_151 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_codeowners,
    effective_owners,
    is_valid_owner,
    parse_codeowners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return effective_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# heading\n\n*.py @py  # trailing comment\n"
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


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))

    def test_order_matters(self) -> None:
        content = "/web/ @web\n*.js @js\n"
        self.assertEqual(owners_of(content, "web/app.js"), ("@js",))

    def test_later_rule_without_owners_clears_ownership(self) -> None:
        self.assertEqual(owners_of("* @default\n/vendor/\n", "vendor/lib.c"), ())


class TestPatterns(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("build/ @b\n", "build/out.o"), ("@b",))
        self.assertEqual(owners_of("build/ @b\n", "src/build/out.o"), ("@b",))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        self.assertEqual(owners_of("/build/ @b\n", "build/out.o"), ("@b",))
        self.assertEqual(owners_of("/build/ @b\n", "src/build/out.o"), ())
        self.assertEqual(owners_of("src/build @b\n", "lib/src/build/x"), ())

    def test_directory_prefix_owns_nested_files(self) -> None:
        self.assertEqual(owners_of("/apps @a\n", "apps/web/index.ts"), ("@a",))
        self.assertEqual(owners_of("logs/ @l\n", "logs"), ())

    def test_single_star_does_not_cross_directories(self) -> None:
        content = "docs/* @docs\n"
        self.assertEqual(owners_of(content, "docs/intro.md"), ("@docs",))
        self.assertEqual(owners_of(content, "docs/guide/setup.md"), ())

    def test_wildcards(self) -> None:
        self.assertEqual(owners_of("*.md @w\n", "a/b/README.md"), ("@w",))
        self.assertEqual(owners_of("file?.txt @w\n", "file1.txt"), ("@w",))
        self.assertEqual(owners_of("file?.txt @w\n", "file10.txt"), ())
        self.assertEqual(owners_of("**/logs @w\n", "x/y/logs/a"), ("@w",))
        self.assertEqual(owners_of("/docs/** @w\n", "docs/a/b.md"), ("@w",))


class TestOwnerHandles(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for handle in ("@octocat", "@my-org/core_team", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("octocat", "@-bad", "@a--b", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# owners\n"
        "*.py @py\n"
        "/src/ @core @py\n"
        "/docs/ @docs\n"
        "*.rs @rust\n"
        "/scripts/ bad-handle\n"
    )
    FILES = ["README.md", "src/app.py", "src/util.py", "tools/run.py", "scripts/x.sh"]

    def test_unowned_files_and_coverage(self) -> None:
        audit = audit_codeowners(self.CONTENT, self.FILES)
        self.assertEqual(audit.unowned, ("README.md",))
        self.assertEqual(audit.owners["src/app.py"], ("@core", "@py"))
        self.assertEqual(audit.owners["README.md"], ())
        self.assertEqual(audit.coverage_percent, 80.0)

    def test_per_owner_counts_are_sorted(self) -> None:
        audit = audit_codeowners(self.CONTENT, reversed(self.FILES))
        self.assertEqual(
            list(audit.owner_file_counts.items()),
            [("@core", 2), ("@py", 3), ("bad-handle", 1)],
        )

    def test_dead_rules(self) -> None:
        audit = audit_codeowners(self.CONTENT, self.FILES)
        rules = parse_codeowners(self.CONTENT)
        self.assertEqual(
            audit.dead_rules,
            (DeadRule(rules[2], ()), DeadRule(rules[3], ())),
        )

    def test_shadowed_rule_reports_overriding_lines(self) -> None:
        content = "/src/a.py @a\n/src/b.py @b\n/src/ @core\n"
        audit = audit_codeowners(content, ["src/a.py", "src/b.py"])
        rules = parse_codeowners(content)
        self.assertEqual(
            audit.dead_rules,
            (DeadRule(rules[0], (3,)), DeadRule(rules[1], (3,))),
        )

    def test_invalid_owner_handles(self) -> None:
        audit = audit_codeowners(self.CONTENT, self.FILES)
        self.assertEqual(audit.invalid_owners, (InvalidOwner(6, "bad-handle"),))

    def test_paths_are_normalized_and_deduplicated(self) -> None:
        audit = audit_codeowners("* @all\n", ["a.txt", "./a.txt", "b\\c.txt"])
        self.assertEqual(list(audit.owners), ["a.txt", "b/c.txt"])
        self.assertEqual(audit.owner_file_counts, {"@all": 2})

    def test_empty_file_list_is_fully_covered(self) -> None:
        audit = audit_codeowners("* @all\n", [])
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertEqual(audit.unowned, ())

    def test_coverage_is_rounded(self) -> None:
        audit = audit_codeowners("a @x\n", ["a", "b", "c"])
        self.assertEqual(audit.coverage_percent, 33.33)


if __name__ == "__main__":
    unittest.main()
