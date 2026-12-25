import unittest

from repo_ready.codeowners_audit_d25o3_084 import (
    OwnerRule,
    audit_coverage,
    effective_owners,
    is_valid_owner,
    match_pattern,
    parse_rules,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return effective_owners(parse_rules(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_rules(
            "# header\n\n*.py @py  # trailing comment\n"
            "docs/ @org/docs dev@example.com\n\\#notes @me\n/orphan\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py",)),
                OwnerRule(4, "docs/", ("@org/docs", "dev@example.com")),
                OwnerRule(5, "\\#notes", ("@me",)),
                OwnerRule(6, "/orphan", ()),
            ),
        )

    def test_owner_handle_validation(self) -> None:
        for token in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(token), token)
        for token in ("alice", "@-bad", "@org/", "@a--b", "nobody@"):
            self.assertFalse(is_valid_owner(token), token)


class TestMatching(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("*.js", "app.js"))
        self.assertTrue(match_pattern("*.js", "web/src/app.js"))
        self.assertTrue(match_pattern("logs", "a/logs/today.txt"))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        self.assertTrue(match_pattern("/logs", "logs/today.txt"))
        self.assertFalse(match_pattern("/logs", "a/logs/today.txt"))
        self.assertTrue(match_pattern("src/app", "src/app/main.py"))
        self.assertFalse(match_pattern("src/app", "lib/src/app/main.py"))

    def test_directory_prefix_owns_contents_but_not_same_named_file(self) -> None:
        self.assertTrue(match_pattern("docs/", "docs/a/b.md"))
        self.assertTrue(match_pattern("docs/", "site/docs/index.md"))
        self.assertFalse(match_pattern("docs/", "docs"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/intro.md"))
        self.assertFalse(match_pattern("docs/*", "docs/guide/intro.md"))
        self.assertTrue(match_pattern("docs/**", "docs/guide/intro.md"))
        self.assertTrue(match_pattern("**/build/*.log", "a/b/build/x.log"))
        self.assertTrue(match_pattern("src/**/test_?.py", "src/test_a.py"))
        self.assertTrue(match_pattern("src/**/test_?.py", "src/x/y/test_b.py"))
        self.assertFalse(match_pattern("src/**/test_?.py", "src/test_ab.py"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @all\n*.py @py\n/src/legacy/ @legacy\n"
        self.assertEqual(owners_of(content, "README.md"), ("@all",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_winner(self) -> None:
        content = "/src/legacy/ @legacy\n*.py @py\n"
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@py",))

    def test_empty_owner_rule_unassigns(self) -> None:
        self.assertEqual(owners_of("* @all\n/vendor/\n", "vendor/lib.c"), ())

    def test_invalid_owner_line_is_ignored(self) -> None:
        self.assertEqual(owners_of("* @all\n*.py not-a-handle\n", "a.py"), ("@all",))


class TestAudit(unittest.TestCase):
    CONTENT = (
        "*.md @docs\n"
        "/docs/ @writers\n"
        "*.py @py @all\n"
        "/src/ @core @all\n"
        "/tools/ bad_handle\n"
        "*.txt @text\n"
        "*.rs @rust\n"
    )
    PATHS = [
        "docs/guide.md",
        "src/main.py",
        "src\\util.py",
        "scripts/run.py",
        "tools/build.sh",
        "LICENSE",
        "docs/guide.md",
    ]

    def setUp(self) -> None:
        self.report = audit_coverage(self.CONTENT, self.PATHS)

    def test_assignments_are_deduplicated_and_sorted(self) -> None:
        self.assertEqual(
            self.report.assignments,
            {
                "LICENSE": (),
                "docs/guide.md": ("@writers",),
                "scripts/run.py": ("@py", "@all"),
                "src/main.py": ("@core", "@all"),
                "src/util.py": ("@core", "@all"),
                "tools/build.sh": (),
            },
        )
        self.assertEqual(list(self.report.assignments), sorted(self.report.assignments))

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("LICENSE", "tools/build.sh"))

    def test_dead_rules_are_shadowed_not_unmatched(self) -> None:
        self.assertEqual([rule.line for rule in self.report.dead_rules], [1])

    def test_invalid_owner_handles(self) -> None:
        self.assertEqual(self.report.invalid_owners, ((5, "bad_handle"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(
            self.report.owner_counts,
            (("@all", 3), ("@core", 2), ("@py", 1), ("@writers", 1)),
        )
        self.assertEqual(self.report.coverage_percent, 66.67)

    def test_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(audit_coverage(self.CONTENT, reversed(self.PATHS)), self.report)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_coverage("* @all\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_counts, ())


if __name__ == "__main__":
    unittest.main()
