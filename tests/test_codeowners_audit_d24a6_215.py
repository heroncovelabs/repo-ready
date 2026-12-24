import unittest

from repo_ready.codeowners_audit_d24a6_215 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    is_valid_owner,
    parse_rules,
    pattern_matches,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_rules(content), path)


class TestParseRules(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_rules(
            "# header\n\n*.py @py  # trailing\n"
            "docs/ @org/docs dev@example.com\n\\#notes @me\n/vendor\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py",)),
                OwnerRule(4, "docs/", ("@org/docs", "dev@example.com")),
                OwnerRule(5, "\\#notes", ("@me",)),
                OwnerRule(6, "/vendor", ()),
            ),
        )

    def test_escaped_hash_pattern_matches_literal_name(self) -> None:
        self.assertTrue(pattern_matches("\\#notes", "#notes"))


class TestPatternMatching(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("build", "build/out.txt"))
        self.assertTrue(pattern_matches("build", "pkg/build/out.txt"))
        self.assertTrue(pattern_matches("*.js", "web/src/app.js"))

    def test_leading_slash_anchors_to_root(self) -> None:
        self.assertTrue(pattern_matches("/build", "build/out.txt"))
        self.assertFalse(pattern_matches("/build", "pkg/build/out.txt"))

    def test_inner_slash_anchors_to_root(self) -> None:
        self.assertTrue(pattern_matches("docs/api", "docs/api/index.md"))
        self.assertFalse(pattern_matches("docs/api", "site/docs/api/index.md"))

    def test_directory_prefix_matches_descendants_only(self) -> None:
        self.assertTrue(pattern_matches("logs/", "logs/a.txt"))
        self.assertTrue(pattern_matches("logs/", "app/logs/deep/a.txt"))
        self.assertFalse(pattern_matches("logs/", "logs"))

    def test_trailing_star_matches_direct_children_only(self) -> None:
        self.assertTrue(pattern_matches("docs/*", "docs/readme.md"))
        self.assertFalse(pattern_matches("docs/*", "docs/guide/intro.md"))

    def test_wildcards(self) -> None:
        self.assertTrue(pattern_matches("*", "any/depth/file.txt"))
        self.assertTrue(pattern_matches("**/tests", "a/b/tests/test_x.py"))
        self.assertTrue(pattern_matches("src/**", "src/a/b.py"))
        self.assertTrue(pattern_matches("file?.txt", "file1.txt"))
        self.assertFalse(pattern_matches("src/*.py", "src/pkg/mod.py"))


class TestResolveOwners(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @everyone\n*.py @py\n/src/legacy/ @legacy\n"
        self.assertEqual(owners_of(content, "README.md"), ("@everyone",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_winner(self) -> None:
        self.assertEqual(owners_of("*.py @py\n* @everyone\n", "a.py"), ("@everyone",))

    def test_rule_without_owners_unassigns(self) -> None:
        self.assertEqual(owners_of("* @everyone\n/generated/\n", "generated/x.py"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        self.assertEqual(owners_of("* @everyone\n*.py @bad!\n", "a.py"), ("@everyone",))


class TestOwnerValidation(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for token in ("@octocat", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(token), token)
        for token in ("octocat", "@-bad", "@a--b", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(token), token)


class TestAuditCoverage(unittest.TestCase):
    CONTENT = (
        "# owners\n"
        "*.md @docs\n"
        "/src/ @core @org/reviewers\n"
        "/src/*.py @py\n"
        "/src/ @core\n"
        "/missing/ @nobody\n"
        "*.cfg @ops bad!handle\n"
    )
    FILES = ["src/app.py", "src/lib/util.py", "README.md", "setup.cfg", "./README.md"]

    def test_unowned_files_and_coverage(self) -> None:
        report = audit_coverage(self.CONTENT, self.FILES)
        self.assertEqual(
            report.owners,
            {
                "README.md": ("@docs",),
                "setup.cfg": (),
                "src/app.py": ("@core",),
                "src/lib/util.py": ("@core",),
            },
        )
        self.assertEqual(report.unowned, ("setup.cfg",))
        self.assertEqual(report.coverage_percent, 75.0)

    def test_dead_rules(self) -> None:
        report = audit_coverage(self.CONTENT, self.FILES)
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(3, "/src/", "shadowed", (5,)),
                DeadRule(4, "/src/*.py", "shadowed", (5,)),
                DeadRule(6, "/missing/", "unmatched"),
            ),
        )

    def test_invalid_owner_handles(self) -> None:
        report = audit_coverage(self.CONTENT, self.FILES)
        self.assertEqual(report.invalid_owners, (InvalidOwner(7, "bad!handle"),))

    def test_owner_counts_are_deterministic(self) -> None:
        content = "* @b @a\n/x/ @c\n/y/ @c\n"
        files = ["x/1", "y/1", "z", "w"]
        first = audit_coverage(content, files)
        second = audit_coverage(content, reversed(files))
        self.assertEqual(first.owner_counts, (("@a", 2), ("@b", 2), ("@c", 2)))
        self.assertEqual(first, second)

    def test_coverage_rounding_and_empty_file_list(self) -> None:
        self.assertEqual(audit_coverage("/a @x\n", ["a", "b", "c"]).coverage_percent, 33.33)
        self.assertEqual(audit_coverage("* @x\n", []).coverage_percent, 100.0)

    def test_comment_only_file_leaves_everything_unowned(self) -> None:
        report = audit_coverage("# only comments\n", ["a.txt"])
        self.assertEqual(report.unowned, ("a.txt",))
        self.assertEqual(report.coverage_percent, 0.0)
        self.assertEqual(report.owner_counts, ())


if __name__ == "__main__":
    unittest.main()
