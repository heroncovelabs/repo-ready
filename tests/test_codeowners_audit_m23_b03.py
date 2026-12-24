import unittest

from repo_ready.codeowners_audit_m23_b03 import (
    DeadRule,
    InvalidOwner,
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

    def test_owner_handle_validation(self) -> None:
        for token in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(token), token)
        for token in ("alice", "@-bad", "@org/", "@" + "a" * 40, "@a--b"):
            self.assertFalse(is_valid_owner(token), token)


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @all\n*.py @py\nsrc/ @src\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@src",))
        self.assertEqual(owners_of(content, "tools/run.py"), ("@py",))
        self.assertEqual(owners_of(content, "README.md"), ("@all",))

    def test_order_reversal_changes_winner(self) -> None:
        self.assertEqual(owners_of("src/ @src\n*.py @py\n", "src/app.py"), ("@py",))

    def test_later_rule_without_owners_unowns(self) -> None:
        self.assertEqual(owners_of("* @all\n/vendor/\n", "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        self.assertEqual(owners_of("* @all\n*.py not-a-handle\n", "a.py"), ("@all",))


class TestPatterns(unittest.TestCase):
    def test_anchored_vs_unanchored(self) -> None:
        self.assertEqual(owners_of("/build/ @b\n", "build/out.o"), ("@b",))
        self.assertEqual(owners_of("/build/ @b\n", "src/build/out.o"), ())
        self.assertEqual(owners_of("build/ @b\n", "src/build/out.o"), ("@b",))
        self.assertEqual(owners_of("docs/api @d\n", "docs/api/x.md"), ("@d",))
        self.assertEqual(owners_of("docs/api @d\n", "pkg/docs/api/x.md"), ())

    def test_glob_wildcards(self) -> None:
        self.assertEqual(owners_of("*.md @d\n", "a/b/c.md"), ("@d",))
        self.assertEqual(owners_of("docs/* @d\n", "docs/a.md"), ("@d",))
        self.assertEqual(owners_of("docs/* @d\n", "docs/sub/a.md"), ())
        self.assertEqual(owners_of("docs/** @d\n", "docs/sub/a.md"), ("@d",))
        self.assertEqual(owners_of("**/logs @l\n", "a/b/logs/x.log"), ("@l",))
        self.assertEqual(owners_of("file?.txt @f\n", "file1.txt"), ("@f",))
        self.assertEqual(owners_of("file?.txt @f\n", "file10.txt"), ())

    def test_directory_prefix_matches_directories_only(self) -> None:
        self.assertEqual(owners_of("app/ @a\n", "app/main.py"), ("@a",))
        self.assertEqual(owners_of("app/ @a\n", "app"), ())


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# owners\n"
        "*.py @py\n"
        "/src/ @src @org/core\n"
        "*.rs @rust\n"
        "docs/ bad-handle\n"
        "/lib/ @lib\n"
    )
    PATHS = ["src/a.py", "src/b.py", "lib/c.py", "README.md", "tools/x.py", "src/a.py"]

    def test_unowned_paths_and_coverage(self) -> None:
        report = audit_coverage(self.CONTENT, self.PATHS)
        self.assertEqual(report.total, 5)
        self.assertEqual(report.unowned, ("README.md",))
        self.assertEqual(report.coverage_percent, 80.0)
        self.assertEqual(dict(report.owners)["src/a.py"], ("@src", "@org/core"))

    def test_dead_rules(self) -> None:
        report = audit_coverage(self.CONTENT + "/src/b.py @b\n", self.PATHS)
        self.assertEqual(
            report.dead_rules,
            (DeadRule(4, "*.rs", "unmatched"),),
        )
        shadowed = audit_coverage("src/a.py @a\nsrc/ @src\n", ["src/a.py", "src/b.py"])
        self.assertEqual(
            shadowed.dead_rules, (DeadRule(1, "src/a.py", "shadowed", (2,)),)
        )

    def test_invalid_owners_reported(self) -> None:
        report = audit_coverage(self.CONTENT, self.PATHS)
        self.assertEqual(report.invalid_owners, (InvalidOwner(5, "docs/", "bad-handle"),))

    def test_owner_counts_are_deterministic(self) -> None:
        report = audit_coverage(self.CONTENT, self.PATHS)
        self.assertEqual(
            report.owner_counts,
            (("@org/core", 2), ("@src", 2), ("@lib", 1), ("@py", 1)),
        )
        self.assertEqual(audit_coverage(self.CONTENT, reversed(self.PATHS)), report)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_coverage("* @all\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.dead_rules, (DeadRule(1, "*", "unmatched"),))

    def test_no_rules_leaves_everything_unowned(self) -> None:
        report = audit_coverage("# nothing\n", ["a.txt", "b/c.txt"])
        self.assertEqual(report.unowned, ("a.txt", "b/c.txt"))
        self.assertEqual(report.coverage_percent, 0.0)
        self.assertEqual(report.owner_counts, ())


if __name__ == "__main__":
    unittest.main()
