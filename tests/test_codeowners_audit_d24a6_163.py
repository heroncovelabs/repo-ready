import unittest

from repo_ready.codeowners_audit_d24a6_163 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    is_valid_owner,
    match_pattern,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# header comment\n\n*.py @py-team  # trailing comment\n"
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

    def test_owner_handle_validation(self) -> None:
        for handle in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@org/", "@" + "a" * 40, "user@host"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestMatchPattern(unittest.TestCase):
    def test_anchored_vs_unanchored(self) -> None:
        self.assertTrue(match_pattern("build", "build/out.txt"))
        self.assertTrue(match_pattern("build", "pkg/build/out.txt"))
        self.assertTrue(match_pattern("/build", "build/out.txt"))
        self.assertFalse(match_pattern("/build", "pkg/build/out.txt"))
        self.assertTrue(match_pattern("src/app", "src/app/main.py"))
        self.assertFalse(match_pattern("src/app", "lib/src/app/main.py"))

    def test_directory_prefixes(self) -> None:
        self.assertTrue(match_pattern("docs/", "docs/a/b.md"))
        self.assertTrue(match_pattern("docs/", "web/docs/index.md"))
        self.assertFalse(match_pattern("docs/", "docs"))
        self.assertFalse(match_pattern("docs/", "docsite/index.md"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(match_pattern("*.js", "web/app/index.js"))
        self.assertFalse(match_pattern("*.js", "web/app/index.jsx"))
        self.assertTrue(match_pattern("docs/*", "docs/readme.md"))
        self.assertFalse(match_pattern("docs/*", "docs/api/readme.md"))
        self.assertTrue(match_pattern("file?.txt", "file1.txt"))
        self.assertFalse(match_pattern("file?.txt", "file10.txt"))
        self.assertTrue(match_pattern("**/logs", "a/b/logs/x.log"))
        self.assertTrue(match_pattern("src/**/test_*.py", "src/a/b/test_x.py"))
        self.assertTrue(match_pattern("src/**/test_*.py", "src/test_x.py"))
        self.assertTrue(match_pattern("assets/**", "assets/img/logo.png"))
        self.assertTrue(match_pattern("*", "any/depth/file"))

    def test_escaped_hash(self) -> None:
        self.assertTrue(match_pattern("\\#notes", "#notes"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.py @python\n/src/legacy/ @legacy\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@python",))
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_owner(self) -> None:
        content = "/src/legacy/ @legacy\n*.py @python\n* @default\n"
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@default",))

    def test_rule_without_owners_unassigns(self) -> None:
        content = "* @default\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        content = "* @default\n*.py @python not-a-handle\n"
        self.assertEqual(owners_of(content, "app.py"), ("@default",))


class TestAudit(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        report = audit_coverage(
            "/src/ @core\n*.md @docs @core\n",
            ["src/a.py", "src/b.py", "README.md", "setup.cfg", "src/a.py"],
        )
        self.assertEqual(
            report.assignments,
            (
                ("README.md", ("@docs", "@core")),
                ("setup.cfg", ()),
                ("src/a.py", ("@core",)),
                ("src/b.py", ("@core",)),
            ),
        )
        self.assertEqual(report.unowned, ("setup.cfg",))
        self.assertEqual(report.owner_counts, (("@core", 3), ("@docs", 1)))
        self.assertEqual(report.coverage_percent, 75.0)

    def test_dead_rules(self) -> None:
        report = audit_coverage(
            "*.py @python\n/missing/ @ghost\n* @default\n/lib/ @lib\n",
            ["app.py", "lib/x.py", "README.md"],
        )
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(1, "*.py", "shadowed", (3, 4)),
                DeadRule(2, "/missing/", "unmatched"),
            ),
        )

    def test_partially_shadowed_rule_is_live(self) -> None:
        report = audit_coverage("*.py @python\n/lib/ @lib\n", ["app.py", "lib/x.py"])
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owner_handles(self) -> None:
        report = audit_coverage("* @ok bob\ndocs/ @org/\n", ["docs/a.md"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(1, "*", "bob"), InvalidOwner(2, "docs/", "@org/")),
        )
        self.assertEqual(report.unowned, ("docs/a.md",))
        self.assertEqual(report.dead_rules, ())

    def test_deterministic_regardless_of_input_order(self) -> None:
        content = "* @b\n*.py @a\n"
        files = ["z.py", "a.txt", "m.py", "b.txt"]
        first = audit_coverage(content, files)
        second = audit_coverage(content, list(reversed(files)))
        self.assertEqual(first, second)
        self.assertEqual(first.owner_counts, (("@a", 2), ("@b", 2)))

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_coverage("* @a\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.dead_rules, (DeadRule(1, "*", "unmatched"),))

    def test_rounds_coverage_percent(self) -> None:
        report = audit_coverage("a.txt @a\n", ["a.txt", "b.txt", "c.txt"])
        self.assertEqual(report.coverage_percent, 33.33)


if __name__ == "__main__":
    unittest.main()
