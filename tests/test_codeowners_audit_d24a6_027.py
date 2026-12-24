import unittest

from repo_ready.codeowners_audit_d24a6_027 import (
    CodeownersRule,
    DeadRule,
    InvalidOwner,
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# header\n\n*.py @py  # trailing\ndocs/ @org/docs dev@example.com\n"
            "\\#notes @me\n/empty\n"
        )
        self.assertEqual(
            rules,
            (
                CodeownersRule(3, "*.py", ("@py",)),
                CodeownersRule(4, "docs/", ("@org/docs", "dev@example.com")),
                CodeownersRule(5, "\\#notes", ("@me",)),
                CodeownersRule(6, "/empty", ()),
            ),
        )

    def test_escaped_hash_matches_literal_file(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "#notes"), ("@me",))

    def test_owner_validation(self) -> None:
        for owner in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(owner), owner)
        for owner in ("alice", "@-bad", "@org/", "@a--b", "not-an-email@"):
            self.assertFalse(is_valid_owner(owner), owner)


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @all\n*.js @js\n/src/ @src\n"
        self.assertEqual(owners_of(content, "src/app.js"), ("@src",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "README.md"), ("@all",))

    def test_order_reversal_changes_owner(self) -> None:
        self.assertEqual(owners_of("/src/ @src\n*.js @js\n", "src/app.js"), ("@js",))

    def test_later_rule_without_owners_unowns(self) -> None:
        self.assertEqual(owners_of("* @all\n/vendor/\n", "vendor/lib.c"), ())

    def test_invalid_owner_rule_is_ignored(self) -> None:
        self.assertEqual(owners_of("* @all\n*.md bad-handle\n", "a.md"), ("@all",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_matches_any_depth(self) -> None:
        self.assertEqual(owners_of("build/ @b\n", "pkg/build/out.o"), ("@b",))
        self.assertEqual(owners_of("Makefile @m\n", "a/b/Makefile"), ("@m",))

    def test_anchored_matches_only_at_root(self) -> None:
        content = "/build/ @b\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@b",))
        self.assertEqual(owners_of(content, "pkg/build/out.o"), ())

    def test_inner_slash_anchors(self) -> None:
        content = "docs/api @d\n"
        self.assertEqual(owners_of(content, "docs/api/index.md"), ("@d",))
        self.assertEqual(owners_of(content, "x/docs/api/index.md"), ())

    def test_directory_only_pattern_ignores_same_named_file(self) -> None:
        self.assertEqual(owners_of("logs/ @l\n", "logs"), ())
        self.assertEqual(owners_of("logs @l\n", "logs"), ("@l",))

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        content = "docs/* @d\n"
        self.assertEqual(owners_of(content, "docs/a.md"), ("@d",))
        self.assertEqual(owners_of(content, "docs/sub/a.md"), ())

    def test_wildcards(self) -> None:
        self.assertEqual(owners_of("*.py @p\n", "a/b/c.py"), ("@p",))
        self.assertEqual(owners_of("/src/*.py @p\n", "src/sub/c.py"), ())
        self.assertEqual(owners_of("file?.txt @f\n", "file1.txt"), ("@f",))
        self.assertEqual(owners_of("file?.txt @f\n", "file10.txt"), ())
        self.assertEqual(owners_of("**/logs @l\n", "a/b/logs/x"), ("@l",))
        self.assertEqual(owners_of("/a/**/z @z\n", "a/z"), ("@z",))
        self.assertEqual(owners_of("/a/**/z @z\n", "a/b/c/z"), ("@z",))
        self.assertEqual(owners_of("/a/** @a\n", "a/b/c"), ("@a",))


class TestAudit(unittest.TestCase):
    CONTENT = (
        "* @all\n"
        "*.md @docs\n"
        "/src/ @src @all\n"
        "/src/legacy/ @legacy\n"
        "*.rs @rust\n"
        "/vendor/\n"
        "*.txt nobody\n"
    )
    FILES = [
        "src/main.py",
        "./src/util.py",
        "README.md",
        "vendor/lib.c",
        "notes.txt",
        "src/main.py",
    ]

    def setUp(self) -> None:
        self.rules = parse_codeowners(self.CONTENT)
        self.audit = audit_codeowners(self.rules, self.FILES)

    def test_effective_owners(self) -> None:
        self.assertEqual(
            self.audit.owners_by_path,
            {
                "README.md": ("@docs",),
                "notes.txt": ("@all",),
                "src/main.py": ("@src", "@all"),
                "src/util.py": ("@src", "@all"),
                "vendor/lib.c": (),
            },
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(self.audit.unowned, ("vendor/lib.c",))

    def test_dead_rules(self) -> None:
        self.assertEqual(
            self.audit.dead_rules,
            (
                DeadRule(self.rules[3], "no-match"),
                DeadRule(self.rules[4], "no-match"),
            ),
        )

    def test_shadowed_rule(self) -> None:
        rules = parse_codeowners("/src/a.py @a\n/src/ @src\n")
        audit = audit_codeowners(rules, ["src/a.py", "src/b.py"])
        self.assertEqual(audit.dead_rules, (DeadRule(rules[0], "shadowed"),))

    def test_invalid_owners(self) -> None:
        self.assertEqual(self.audit.invalid_owners, (InvalidOwner(7, "nobody"),))

    def test_counts_and_coverage(self) -> None:
        self.assertEqual(
            list(self.audit.owner_file_counts.items()),
            [("@all", 3), ("@docs", 1), ("@src", 2)],
        )
        self.assertEqual(self.audit.coverage_percent, 80.0)

    def test_deterministic_regardless_of_input_order(self) -> None:
        reordered = audit_codeowners(self.rules, list(reversed(self.FILES)))
        self.assertEqual(reordered, self.audit)
        self.assertEqual(list(reordered.owners_by_path), list(self.audit.owners_by_path))

    def test_no_rules_leaves_everything_unowned(self) -> None:
        audit = audit_codeowners((), ["b", "a"])
        self.assertEqual(audit.unowned, ("a", "b"))
        self.assertEqual(audit.coverage_percent, 0.0)
        self.assertEqual(audit.owner_file_counts, {})

    def test_empty_file_list_is_fully_covered(self) -> None:
        self.assertEqual(audit_codeowners(self.rules, []).coverage_percent, 100.0)

    def test_coverage_rounds_to_two_decimals(self) -> None:
        audit = audit_codeowners(parse_codeowners("/a @x\n"), ["a", "b", "c"])
        self.assertEqual(audit.coverage_percent, 33.33)


if __name__ == "__main__":
    unittest.main()
