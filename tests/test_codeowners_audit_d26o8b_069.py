import unittest

from repo_ready.codeowners_audit_d26o8b_069 import (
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
            "# leading comment\n\n*.py @py-team  # trailing @ignored\n   \n/docs/ @org/docs\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py-team",)),
                OwnerRule(5, "/docs/", ("@org/docs",)),
            ),
        )

    def test_escaped_hash_pattern_is_a_rule(self) -> None:
        rules = parse_codeowners("\\#notes.md @alice\n")
        self.assertEqual(rules, (OwnerRule(1, "\\#notes.md", ("@alice",)),))
        self.assertTrue(rules[0].matches("#notes.md"))

    def test_rule_without_owners(self) -> None:
        self.assertEqual(parse_codeowners("vendor/\n"), (OwnerRule(1, "vendor/", ()),))


class TestMatching(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("*.js", "app.js"))
        self.assertTrue(match_pattern("*.js", "web/src/app.js"))
        self.assertTrue(match_pattern("build", "build/out.txt"))
        self.assertTrue(match_pattern("build", "pkg/build/out.txt"))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        self.assertTrue(match_pattern("/build", "build/out.txt"))
        self.assertFalse(match_pattern("/build", "pkg/build/out.txt"))
        self.assertTrue(match_pattern("src/app", "src/app/main.py"))
        self.assertFalse(match_pattern("src/app", "lib/src/app/main.py"))

    def test_directory_prefix(self) -> None:
        self.assertTrue(match_pattern("docs/", "docs/guide/intro.md"))
        self.assertTrue(match_pattern("docs/", "site/docs/index.md"))
        self.assertFalse(match_pattern("docs/", "docs"))
        self.assertTrue(match_pattern("/docs/", "docs/index.md"))
        self.assertFalse(match_pattern("/docs/", "site/docs/index.md"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/index.md"))
        self.assertFalse(match_pattern("docs/*", "docs/guide/intro.md"))
        self.assertTrue(match_pattern("file?.txt", "a/file1.txt"))
        self.assertFalse(match_pattern("file?.txt", "a/file12.txt"))
        self.assertTrue(match_pattern("**/logs", "deep/nested/logs/x.log"))
        self.assertTrue(match_pattern("apps/**", "apps/a/b/c.py"))
        self.assertTrue(match_pattern("src/**/test_*.py", "src/test_a.py"))
        self.assertTrue(match_pattern("src/**/test_*.py", "src/x/y/test_a.py"))
        self.assertFalse(match_pattern("src/*.py", "src/x/a.py"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @everyone\n*.py @py\n/src/legacy/ @legacy\n"
        self.assertEqual(owners_of(content, "README.md"), ("@everyone",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_owner(self) -> None:
        content = "/src/legacy/ @legacy\n*.py @py\n* @everyone\n"
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@everyone",))

    def test_later_rule_without_owners_unowns(self) -> None:
        content = "* @everyone\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())
        self.assertEqual(owners_of(content, "main.c"), ("@everyone",))

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        content = "* @everyone\n*.py @py not-a-handle\n"
        self.assertEqual(owners_of(content, "app.py"), ("@everyone",))


class TestOwnerHandles(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for handle in ("@alice", "@a-b", "@org/team-name", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-alice", "@a--b", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# ownership\n"
        "*.md @docs\n"
        "/src/ @core @org/reviewers\n"
        "/src/legacy.py @old\n"
        "/src/legacy.py @legacy\n"
        "/missing/ @ghost\n"
        "*.cfg ops-team\n"
    )
    PATHS = ["src/app.py", "README.md", "src/legacy.py", "setup.cfg", "scripts/run.sh", "README.md"]

    def test_effective_owners_and_unowned(self) -> None:
        report = audit_coverage(self.CONTENT, self.PATHS)
        self.assertEqual(
            report.owners_by_path,
            {
                "README.md": ("@docs",),
                "scripts/run.sh": (),
                "setup.cfg": (),
                "src/app.py": ("@core", "@org/reviewers"),
                "src/legacy.py": ("@legacy",),
            },
        )
        self.assertEqual(report.unowned, ("scripts/run.sh", "setup.cfg"))

    def test_dead_rules(self) -> None:
        report = audit_coverage(self.CONTENT, self.PATHS)
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(4, "/src/legacy.py", "shadowed", (5,)),
                DeadRule(6, "/missing/", "unmatched"),
            ),
        )

    def test_broad_rule_shadowed_by_several_later_rules(self) -> None:
        report = audit_coverage("*.py @a\n/src/ @b\n/tests/ @c\n", ["src/x.py", "tests/y.py"])
        self.assertEqual(report.dead_rules, (DeadRule(1, "*.py", "shadowed", (2, 3)),))

    def test_invalid_owner_handles(self) -> None:
        report = audit_coverage(self.CONTENT, self.PATHS)
        self.assertEqual(report.invalid_owners, (InvalidOwner(7, "ops-team"),))

    def test_owner_counts_and_coverage(self) -> None:
        report = audit_coverage(self.CONTENT, self.PATHS)
        self.assertEqual(
            list(report.owner_counts.items()),
            [("@core", 1), ("@docs", 1), ("@legacy", 1), ("@org/reviewers", 1)],
        )
        self.assertEqual(report.total, 5)
        self.assertEqual(report.coverage_percent, 60.0)

    def test_deterministic_regardless_of_input_order(self) -> None:
        first = audit_coverage(self.CONTENT, self.PATHS)
        second = audit_coverage(self.CONTENT, list(reversed(self.PATHS)))
        self.assertEqual(first, second)
        self.assertEqual(list(first.owners_by_path), list(second.owners_by_path))

    def test_coverage_rounding_and_empty_repo(self) -> None:
        report = audit_coverage("/a/ @x\n", ["a/1", "b/2", "c/3"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(audit_coverage("* @x\n", []).coverage_percent, 100.0)

    def test_no_codeowners_leaves_everything_unowned(self) -> None:
        report = audit_coverage("# nothing yet\n", ["a.py", "b.py"])
        self.assertEqual(report.unowned, ("a.py", "b.py"))
        self.assertEqual(report.owner_counts, {})
        self.assertEqual(report.coverage_percent, 0.0)


if __name__ == "__main__":
    unittest.main()
