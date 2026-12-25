import unittest

from repo_ready.codeowners_audit_d24e1_363 import (
    DeadRule,
    OwnerRule,
    audit_coverage,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# comment\n\n*.py @py  # trailing\ndocs/ @org/docs dev@example.com\n"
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

    def test_owner_handles(self) -> None:
        for handle in ("@user", "@a-b", "@org/team.x", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("user", "@-bad", "@a--b", "@org/", "dev@", "@" + "a" * 40):
            self.assertFalse(is_valid_owner(handle), handle)


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @all\n*.js @js\n/src/ @src\n"
        self.assertEqual(owners_of(content, "src/app.js"), ("@src",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "README.md"), ("@all",))

    def test_order_reversed_changes_winner(self) -> None:
        self.assertEqual(owners_of("/src/ @src\n*.js @js\n", "src/app.js"), ("@js",))

    def test_empty_owner_rule_unowns_paths(self) -> None:
        self.assertEqual(owners_of("* @all\n/vendor/\n", "vendor/lib.c"), ())

    def test_invalid_owner_line_is_ignored(self) -> None:
        self.assertEqual(owners_of("* @all\n*.md docs-team\n", "a.md"), ("@all",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_matches_at_any_depth(self) -> None:
        self.assertTrue(owners_of("build/ @b\n", "a/build/out.o"))
        self.assertTrue(owners_of("*.py @p\n", "a/b/c.py"))

    def test_anchored_matches_only_at_root(self) -> None:
        self.assertTrue(owners_of("/build/ @b\n", "build/out.o"))
        self.assertFalse(owners_of("/build/ @b\n", "a/build/out.o"))
        self.assertFalse(owners_of("docs/api @d\n", "x/docs/api/a.md"))

    def test_directory_prefix_owns_descendants(self) -> None:
        self.assertTrue(owners_of("/docs @d\n", "docs/a/b.md"))
        self.assertFalse(owners_of("/docs/ @d\n", "docs"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(owners_of("docs/* @d\n", "docs/a.md"))
        self.assertFalse(owners_of("docs/* @d\n", "docs/sub/a.md"))
        self.assertTrue(owners_of("docs/** @d\n", "docs/sub/a.md"))
        self.assertTrue(owners_of("**/logs @l\n", "a/b/logs/x"))
        self.assertTrue(owners_of("file?.txt @f\n", "file1.txt"))
        self.assertFalse(owners_of("file?.txt @f\n", "file10.txt"))


class TestAudit(unittest.TestCase):
    CONTENT = (
        "*.md @docs\n"
        "/src/ @core @org/reviewers\n"
        "/src/legacy/ @old\n"
        "/src/ @core\n"
        "/missing/ @ghost\n"
        "*.sh not-a-handle\n"
    )
    PATHS = ["src/main.py", "src/legacy/x.py", "README.md", "scripts/run.sh", "src/main.py"]

    def test_resolves_owners_and_unowned(self) -> None:
        report = audit_coverage(self.CONTENT, self.PATHS)
        self.assertEqual(
            report.owners,
            {
                "README.md": ("@docs",),
                "scripts/run.sh": (),
                "src/legacy/x.py": ("@core",),
                "src/main.py": ("@core",),
            },
        )
        self.assertEqual(report.unowned, ("scripts/run.sh",))

    def test_dead_rules(self) -> None:
        report = audit_coverage(self.CONTENT, self.PATHS)
        rules = parse_codeowners(self.CONTENT)
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(rules[1], "shadowed"),
                DeadRule(rules[2], "shadowed"),
                DeadRule(rules[4], "unmatched"),
            ),
        )

    def test_invalid_owners(self) -> None:
        report = audit_coverage(self.CONTENT, self.PATHS)
        self.assertEqual(report.invalid_owners, ((6, "not-a-handle"),))

    def test_owner_counts_and_coverage(self) -> None:
        report = audit_coverage(self.CONTENT, self.PATHS)
        self.assertEqual(list(report.owner_counts.items()), [("@core", 2), ("@docs", 1)])
        self.assertEqual(report.coverage_percent, 75.0)

    def test_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(
            audit_coverage(self.CONTENT, self.PATHS),
            audit_coverage(self.CONTENT, list(reversed(self.PATHS))),
        )

    def test_rounding_and_empty_file_list(self) -> None:
        self.assertEqual(audit_coverage("/a @x\n", ["a/1", "b", "c"]).coverage_percent, 33.33)
        self.assertEqual(audit_coverage("* @x\n", []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
