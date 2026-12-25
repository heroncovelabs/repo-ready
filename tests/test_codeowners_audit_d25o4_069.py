import unittest

from repo_ready.codeowners_audit_d25o4_069 import (
    OwnerRule,
    audit_ownership,
    effective_owners,
    is_valid_owner,
    parse_codeowners,
)

CODEOWNERS = """\
# Default owners
*            @org/core
docs/        @docs-team   # documentation
*.py         @py-dev
/src/legacy/ @legacy-owner
build/*      @builder
"""


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners("# heading\n\n*.md @writer # trailing\n   # indented\n")
        self.assertEqual(rules, (OwnerRule(3, "*.md", ("@writer",)),))

    def test_rule_without_owners(self) -> None:
        self.assertEqual(parse_codeowners("vendor/\n")[0].owners, ())

    def test_anchoring(self) -> None:
        anchored = [rule.anchored for rule in parse_codeowners(CODEOWNERS)]
        self.assertEqual(anchored, [False, False, False, True, True])


class TestMatching(unittest.TestCase):
    def test_unanchored_matches_at_any_depth(self) -> None:
        rule = OwnerRule(1, "docs/", ("@a",))
        self.assertTrue(rule.matches("docs/index.md"))
        self.assertTrue(rule.matches("pkg/docs/deep/guide.md"))

    def test_anchored_matches_only_from_root(self) -> None:
        rule = OwnerRule(1, "/docs/", ("@a",))
        self.assertTrue(rule.matches("docs/index.md"))
        self.assertFalse(rule.matches("pkg/docs/index.md"))
        inner = OwnerRule(1, "src/app", ("@a",))
        self.assertTrue(inner.matches("src/app/main.py"))
        self.assertFalse(inner.matches("lib/src/app/main.py"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(OwnerRule(1, "*.py", ()).matches("a/b/c.py"))
        self.assertFalse(OwnerRule(1, "*.py", ()).matches("a/b/c.pyc"))
        self.assertTrue(OwnerRule(1, "file?.txt", ()).matches("file1.txt"))
        self.assertTrue(OwnerRule(1, "/src/**/test_*.py", ()).matches("src/test_a.py"))
        self.assertTrue(OwnerRule(1, "/src/**/test_*.py", ()).matches("src/x/y/test_a.py"))
        self.assertFalse(OwnerRule(1, "/src/*.py", ()).matches("src/x/a.py"))

    def test_single_star_segment_owns_direct_children_only(self) -> None:
        rule = OwnerRule(1, "build/*", ())
        self.assertTrue(rule.matches("build/out.bin"))
        self.assertFalse(rule.matches("build/nested/out.bin"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners(CODEOWNERS)
        self.assertEqual(effective_owners(rules, "README.md"), ("@org/core",))
        self.assertEqual(effective_owners(rules, "docs/guide.md"), ("@docs-team",))
        self.assertEqual(effective_owners(rules, "docs/conf.py"), ("@py-dev",))
        self.assertEqual(effective_owners(rules, "src/legacy/old.py"), ("@legacy-owner",))

    def test_order_reversal_changes_winner(self) -> None:
        rules = parse_codeowners("*.py @py-dev\ndocs/ @docs-team\n")
        self.assertEqual(effective_owners(rules, "docs/conf.py"), ("@docs-team",))

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        rules = parse_codeowners("* @good\n*.py @bad!handle\n")
        self.assertEqual(effective_owners(rules, "a.py"), ("@good",))


class TestAudit(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        files = ["src/a.py", "README.md", "src/generated/x.py"]
        report = audit_ownership("/src/ @dev\n/src/generated/\n", files)
        self.assertEqual(report.unowned, ("README.md", "src/generated/x.py"))
        self.assertEqual(report.owners_by_path["src/a.py"], ("@dev",))
        self.assertEqual(report.coverage_percent, 33.33)

    def test_dead_rules(self) -> None:
        report = audit_ownership("*.py @a\n/src/ @b\n/missing/ @c\n", ["src/x.py", "src/y.py"])
        self.assertEqual([rule.pattern for rule in report.dead_rules], ["*.py"])

    def test_invalid_owner_handles(self) -> None:
        report = audit_ownership("* @ok user@example.com @-bad\n/a/ nobody @org/team\n", ["a/x"])
        self.assertEqual(report.invalid_owners, ((1, "@-bad"), (2, "nobody")))

    def test_owner_counts_are_deterministic(self) -> None:
        files = ["docs/b.md", "docs/a.md", "x.py", "y.py", "README.md", "docs/a.md"]
        report = audit_ownership(CODEOWNERS, reversed(files))
        self.assertEqual(
            report.owner_counts,
            (("@docs-team", 2), ("@py-dev", 2), ("@org/core", 1)),
        )
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report, audit_ownership(CODEOWNERS, files))

    def test_empty_file_list_has_full_coverage(self) -> None:
        self.assertEqual(audit_ownership(CODEOWNERS, []).coverage_percent, 100.0)


class TestOwnerValidation(unittest.TestCase):
    def test_handles(self) -> None:
        for owner in ("@user", "@my-org/team_x", "dev@example.com"):
            self.assertTrue(is_valid_owner(owner), owner)
        for owner in ("user", "@", "@bad--name", "@org/", "@" + "a" * 40):
            self.assertFalse(is_valid_owner(owner), owner)


if __name__ == "__main__":
    unittest.main()
