import unittest

from repo_ready.codeowners_audit_d27o10c_047 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    effective_owners,
    is_valid_owner,
    parse_codeowners,
)


def owners_of(text: str, path: str) -> tuple[str, ...]:
    return effective_owners(parse_codeowners(text), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_keeps_line_numbers(self) -> None:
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
        for handle in ("@octocat", "@org/team-name", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("octocat", "@-bad", "@org/", "@" + "a" * 40, "dev@localhost"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        text = "* @all\n*.js @js\n/src/ @src\n"
        self.assertEqual(owners_of(text, "README.md"), ("@all",))
        self.assertEqual(owners_of(text, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(text, "src/app.js"), ("@src",))

    def test_order_reversed_changes_winner(self) -> None:
        text = "/src/ @src\n*.js @js\n* @all\n"
        self.assertEqual(owners_of(text, "src/app.js"), ("@all",))

    def test_later_rule_without_owners_unowns(self) -> None:
        self.assertEqual(owners_of("* @all\n/vendor/\n", "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        self.assertEqual(owners_of("* @all\n*.md not-a-handle\n", "a.md"), ("@all",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("build/ @b\n", "pkg/build/out.o"), ("@b",))
        self.assertEqual(owners_of("Makefile @m\n", "a/b/Makefile"), ("@m",))

    def test_anchored_matches_only_from_root(self) -> None:
        text = "/build/ @b\n"
        self.assertEqual(owners_of(text, "build/out.o"), ("@b",))
        self.assertEqual(owners_of(text, "pkg/build/out.o"), ())
        self.assertEqual(owners_of("docs/api @d\n", "x/docs/api/a.md"), ())
        self.assertTrue(parse_codeowners("docs/api @d\n")[0].anchored)
        self.assertFalse(parse_codeowners("build/ @b\n")[0].anchored)

    def test_directory_prefix_owns_nested_files(self) -> None:
        self.assertEqual(owners_of("/docs @d\n", "docs/a/b/c.md"), ("@d",))

    def test_trailing_slash_does_not_match_file(self) -> None:
        self.assertEqual(owners_of("logs/ @l\n", "logs"), ())

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        text = "docs/* @d\n"
        self.assertEqual(owners_of(text, "docs/a.md"), ("@d",))
        self.assertEqual(owners_of(text, "docs/sub/a.md"), ())

    def test_wildcards(self) -> None:
        self.assertEqual(owners_of("*.py @p\n", "a/b/c.py"), ("@p",))
        self.assertEqual(owners_of("file?.txt @f\n", "file1.txt"), ("@f",))
        self.assertEqual(owners_of("file?.txt @f\n", "file12.txt"), ())
        self.assertEqual(owners_of("/src/*.py @p\n", "src/sub/c.py"), ())
        self.assertEqual(owners_of("**/logs @l\n", "a/b/logs/x"), ("@l",))
        self.assertEqual(owners_of("/docs/** @d\n", "docs/a/b.md"), ("@d",))


class TestAudit(unittest.TestCase):
    TEXT = (
        "# owners\n"
        "*.md @docs\n"
        "/src/ @core @org/reviewers\n"
        "/src/legacy/ @old\n"
        "/src/legacy/ @legacy\n"
        "/missing/ @ghost\n"
        "*.cfg bad_handle\n"
    )
    FILES = ["src/app.py", "src/legacy/x.py", "README.md", "setup.cfg", "src/app.py"]

    def test_unowned_and_owner_map(self) -> None:
        report = audit_coverage(self.TEXT, self.FILES)
        self.assertEqual(
            report.owners,
            {
                "README.md": ("@docs",),
                "setup.cfg": (),
                "src/app.py": ("@core", "@org/reviewers"),
                "src/legacy/x.py": ("@legacy",),
            },
        )
        self.assertEqual(report.unowned, ("setup.cfg",))

    def test_dead_rules(self) -> None:
        rules = parse_codeowners(self.TEXT)
        report = audit_coverage(self.TEXT, self.FILES)
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(rules[2], "shadowed", (5,)),
                DeadRule(rules[4], "unmatched"),
            ),
        )

    def test_invalid_owners(self) -> None:
        report = audit_coverage(self.TEXT, self.FILES)
        self.assertEqual(report.invalid_owners, (InvalidOwner(7, "bad_handle"),))

    def test_owner_counts_and_coverage(self) -> None:
        report = audit_coverage(self.TEXT + "/src/ @core\n", self.FILES)
        self.assertEqual(report.owner_counts, (("@core", 2), ("@docs", 1)))
        self.assertEqual(report.coverage_percent, 75.0)

    def test_counts_are_deterministic_regardless_of_input_order(self) -> None:
        first = audit_coverage(self.TEXT, self.FILES)
        second = audit_coverage(self.TEXT, list(reversed(self.FILES)))
        self.assertEqual(first, second)
        self.assertEqual(
            first.owner_counts,
            (("@core", 1), ("@docs", 1), ("@legacy", 1), ("@org/reviewers", 1)),
        )

    def test_coverage_rounding_and_empty(self) -> None:
        report = audit_coverage("a @x\n", ["a", "b", "c"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(report.unowned, ("b", "c"))
        self.assertEqual(audit_coverage("", []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
