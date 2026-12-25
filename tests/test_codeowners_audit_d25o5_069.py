import unittest

from repo_ready.codeowners_audit_d25o5_069 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    effective_owners,
    is_valid_owner,
    parse_rules,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return effective_owners(parse_rules(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_rules(
            "# header\n\n*.py @py  # trailing comment\n/docs/ @org/docs dev@example.com\n"
            "\\#notes @me\n/empty\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py",)),
                OwnerRule(4, "/docs/", ("@org/docs", "dev@example.com")),
                OwnerRule(5, "\\#notes", ("@me",)),
                OwnerRule(6, "/empty", ()),
            ),
        )

    def test_escaped_hash_matches_literal_name(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))

    def test_owner_handle_validation(self) -> None:
        for handle in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))

    def test_earlier_rule_does_not_override_later(self) -> None:
        content = "/web/ @web\n*.js @js\n"
        self.assertEqual(owners_of(content, "web/app.js"), ("@js",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        content = "* @default\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())

    def test_invalid_owner_line_is_ignored(self) -> None:
        content = "* @default\n*.md not-a-handle\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        rule = OwnerRule(1, "build", ("@b",))
        self.assertFalse(rule.anchored)
        self.assertTrue(rule.matches("build/out.o"))
        self.assertTrue(rule.matches("pkg/build/out.o"))
        self.assertTrue(rule.matches("pkg/build"))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        for pattern in ("/build", "/build/", "src/build"):
            self.assertTrue(OwnerRule(1, pattern, ()).anchored, pattern)
        rule = OwnerRule(1, "/build/", ("@b",))
        self.assertTrue(rule.matches("build/out.o"))
        self.assertFalse(rule.matches("pkg/build/out.o"))
        self.assertTrue(OwnerRule(1, "src/build", ()).matches("src/build/x"))
        self.assertFalse(OwnerRule(1, "src/build", ()).matches("a/src/build/x"))

    def test_trailing_slash_requires_directory(self) -> None:
        rule = OwnerRule(1, "logs/", ("@l",))
        self.assertTrue(rule.matches("app/logs/today.txt"))
        self.assertFalse(rule.matches("app/logs"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(OwnerRule(1, "*.py", ()).matches("a/b/c.py"))
        self.assertTrue(OwnerRule(1, "/docs/*.md", ()).matches("docs/a.md"))
        self.assertFalse(OwnerRule(1, "/docs/*.md", ()).matches("docs/sub/a.md"))
        self.assertTrue(OwnerRule(1, "/docs/**/*.md", ()).matches("docs/sub/a.md"))
        self.assertTrue(OwnerRule(1, "/docs/**/*.md", ()).matches("docs/a.md"))
        self.assertTrue(OwnerRule(1, "**/fixtures", ()).matches("a/b/fixtures/x.json"))
        self.assertTrue(OwnerRule(1, "file?.txt", ()).matches("file1.txt"))
        self.assertFalse(OwnerRule(1, "file?.txt", ()).matches("file10.txt"))


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# owners\n"
        "*.py @py\n"
        "/src/ @core @org/reviewers\n"
        "/legacy/ @old\n"
        "*.md @docs\n"
        "/docs/ bogus\n"
    )
    FILES = ["src/app.py", "src/util.py", "README.md", "setup.py", "Makefile", "src/app.py"]

    def test_unowned_files_and_coverage(self) -> None:
        report = audit_coverage(self.CONTENT, self.FILES)
        self.assertEqual(report.unowned, ("Makefile",))
        self.assertEqual(
            report.assignments,
            (
                ("Makefile", ()),
                ("README.md", ("@docs",)),
                ("setup.py", ("@py",)),
                ("src/app.py", ("@core", "@org/reviewers")),
                ("src/util.py", ("@core", "@org/reviewers")),
            ),
        )
        self.assertEqual(report.coverage_percent, 80.0)

    def test_owner_counts_are_sorted(self) -> None:
        report = audit_coverage(self.CONTENT, reversed(self.FILES))
        self.assertEqual(
            report.owner_counts,
            (("@core", 2), ("@docs", 1), ("@org/reviewers", 2), ("@py", 1)),
        )
        self.assertEqual(report, audit_coverage(self.CONTENT, self.FILES))

    def test_rule_matching_no_file_is_dead(self) -> None:
        rules = parse_rules(self.CONTENT)
        report = audit_coverage(self.CONTENT, self.FILES)
        self.assertEqual(report.dead_rules, (DeadRule(rules[2], "no-match"),))

    def test_shadowed_rule_lists_overriding_lines(self) -> None:
        content = "/src/*.py @a\n/src/ @b\n"
        rules = parse_rules(content)
        report = audit_coverage(content, ["src/x.py"])
        self.assertEqual(report.dead_rules, (DeadRule(rules[0], "shadowed", (2,)),))

    def test_invalid_owner_handles(self) -> None:
        report = audit_coverage(self.CONTENT + "*.c @ok nope\n", [])
        self.assertEqual(
            report.invalid_owners, (InvalidOwner(6, "bogus"), InvalidOwner(7, "nope"))
        )

    def test_empty_file_list_is_fully_covered(self) -> None:
        self.assertEqual(audit_coverage("* @a\n", []).coverage_percent, 100.0)

    def test_rejects_paths_outside_repository(self) -> None:
        with self.assertRaises(ValueError):
            audit_coverage("* @a\n", ["../secret"])


if __name__ == "__main__":
    unittest.main()
