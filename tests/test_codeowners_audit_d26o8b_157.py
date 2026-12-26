import unittest

from repo_ready.codeowners_audit_d26o8b_157 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_ownership,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)

CODEOWNERS = """\
# Default owners
*       @org/core

/docs/  @docs-team   # inline comment
*.js    @frontend
/src/legacy/*  @legacy
build/  @ci
/src/*.js  @old-js
src/app.js  @app
"""


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(CODEOWNERS)
        self.assertEqual(rules[0], OwnerRule(2, "*", ("@org/core",)))
        self.assertEqual(rules[1], OwnerRule(4, "/docs/", ("@docs-team",)))
        self.assertEqual(len(rules), 7)

    def test_rule_without_owners(self) -> None:
        self.assertEqual(parse_codeowners("/vendor/\n"), [OwnerRule(1, "/vendor/", ())])

    def test_owner_handle_validation(self) -> None:
        for owner in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(owner), owner)
        for owner in ("alice", "@-bad", "@org/", "@a/b/c", "mail@"):
            self.assertFalse(is_valid_owner(owner), owner)


class TestMatching(unittest.TestCase):
    def test_anchored_vs_unanchored(self) -> None:
        anchored = OwnerRule(1, "/docs/", ("@a",))
        unanchored = OwnerRule(2, "docs/", ("@a",))
        self.assertTrue(anchored.matches("docs/readme.md"))
        self.assertFalse(anchored.matches("pkg/docs/readme.md"))
        self.assertTrue(unanchored.matches("docs/readme.md"))
        self.assertTrue(unanchored.matches("pkg/docs/readme.md"))
        self.assertFalse(unanchored.matches("docs"))

    def test_slash_in_middle_anchors(self) -> None:
        rule = OwnerRule(1, "src/app.js", ("@a",))
        self.assertTrue(rule.matches("src/app.js"))
        self.assertFalse(rule.matches("lib/src/app.js"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(OwnerRule(1, "*.js", ("@a",)).matches("a/b/c.js"))
        self.assertFalse(OwnerRule(1, "*.js", ("@a",)).matches("a/b/c.jsx"))
        single = OwnerRule(1, "/docs/*", ("@a",))
        self.assertTrue(single.matches("docs/intro.md"))
        self.assertFalse(single.matches("docs/guides/intro.md"))
        deep = OwnerRule(1, "/src/**/test_*.py", ("@a",))
        self.assertTrue(deep.matches("src/test_x.py"))
        self.assertTrue(deep.matches("src/a/b/test_x.py"))
        self.assertTrue(OwnerRule(1, "file?.txt", ("@a",)).matches("file1.txt"))

    def test_directory_prefix_without_trailing_slash(self) -> None:
        rule = OwnerRule(1, "/apps", ("@a",))
        self.assertTrue(rule.matches("apps/web/index.ts"))
        self.assertFalse(rule.matches("apps2/x"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners(CODEOWNERS)
        self.assertEqual(resolve_owners(rules, "src/app.js").owners, ("@app",))
        self.assertEqual(resolve_owners(rules, "src/util.js").owners, ("@old-js",))
        self.assertEqual(resolve_owners(rules, "lib/x.js").owners, ("@frontend",))
        self.assertEqual(resolve_owners(rules, "README.md").owners, ("@org/core",))

    def test_order_reversal_changes_owner(self) -> None:
        rules = parse_codeowners("src/app.js @app\n*.js @frontend\n")
        self.assertEqual(resolve_owners(rules, "src/app.js").owners, ("@frontend",))

    def test_invalid_owner_rule_is_ignored(self) -> None:
        rules = parse_codeowners("* @core\n*.md not-a-handle\n")
        self.assertEqual(resolve_owners(rules, "README.md").owners, ("@core",))


class TestAudit(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        rules = parse_codeowners("/src/ @dev\n/vendor/\n")
        report = audit_ownership(rules, ["README.md", "src/a.py", "./vendor/lib.py", "src/b.py"])
        self.assertEqual(report.unowned, ("README.md", "vendor/lib.py"))
        self.assertEqual(report.assignments["src/a.py"], ("@dev",))
        self.assertEqual(report.coverage_percent, 50.0)
        self.assertEqual(report.owner_counts, {"@dev": 2})

    def test_dead_rules(self) -> None:
        rules = parse_codeowners("*.py @a\n/src/ @b\n/missing/ @c\n")
        report = audit_ownership(rules, ["src/x.py", "src/y.txt"])
        self.assertEqual(
            report.dead_rules,
            (DeadRule(rules[0], "shadowed"), DeadRule(rules[2], "no-match")),
        )

    def test_invalid_owner_handles_reported(self) -> None:
        rules = parse_codeowners("* @ok bad-handle\n/docs/ @-nope\n")
        report = audit_ownership(rules, ["docs/a.md"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(1, "bad-handle"), InvalidOwner(2, "@-nope")),
        )
        self.assertEqual(report.unowned, ("docs/a.md",))
        self.assertEqual(report.dead_rules, ())

    def test_owner_counts_are_deterministic(self) -> None:
        rules = parse_codeowners("* @zed @amy\n*.md @amy\n")
        files = ["b.md", "a.py", "c.py"]
        report = audit_ownership(rules, files)
        self.assertEqual(list(report.owner_counts.items()), [("@amy", 3), ("@zed", 2)])
        self.assertEqual(audit_ownership(rules, reversed(files)), report)

    def test_rounded_coverage_and_empty_input(self) -> None:
        rules = parse_codeowners("/a/ @x\n")
        self.assertEqual(audit_ownership(rules, ["a/1", "b/1", "c/1"]).coverage_percent, 33.33)
        self.assertEqual(audit_ownership(rules, []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
