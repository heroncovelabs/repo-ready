import unittest

from repo_ready.codeowners_audit_d25o2_172 import (
    DeadRule,
    OwnerRule,
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)

SAMPLE = """\
# Default owners
*           @org/core

/docs/      @docs-team   # inline comment
*.py        @py-dev
src/legacy/ @old-owner
src/        @src-owner
\\#notes    @hash-owner
"""


class TestParse(unittest.TestCase):
    def test_skips_comments_and_strips_inline_comments(self) -> None:
        rules = parse_codeowners(SAMPLE)
        self.assertEqual(
            [(r.line, r.pattern, r.owners) for r in rules],
            [
                (2, "*", ("@org/core",)),
                (4, "/docs/", ("@docs-team",)),
                (5, "*.py", ("@py-dev",)),
                (6, "src/legacy/", ("@old-owner",)),
                (7, "src/", ("@src-owner",)),
                (8, "#notes", ("@hash-owner",)),
            ],
        )

    def test_owner_handle_validation(self) -> None:
        for owner in ("@user", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(owner), owner)
        for owner in ("user", "@-bad", "@org/", "not-an-email@"):
            self.assertFalse(is_valid_owner(owner), owner)


class TestMatching(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners(SAMPLE)
        self.assertEqual(resolve_owners(rules, "README.md"), ("@org/core",))
        self.assertEqual(resolve_owners(rules, "docs/guide.md"), ("@docs-team",))
        self.assertEqual(resolve_owners(rules, "tools/run.py"), ("@py-dev",))
        # src/ comes after *.py and src/legacy/, so it wins for both.
        self.assertEqual(resolve_owners(rules, "src/app.py"), ("@src-owner",))
        self.assertEqual(resolve_owners(rules, "src/legacy/x.py"), ("@src-owner",))

    def test_reordering_changes_winner(self) -> None:
        rules = parse_codeowners("src/ @a\n*.py @b\n")
        self.assertEqual(resolve_owners(rules, "src/app.py"), ("@b",))
        self.assertEqual(resolve_owners(rules, "src/app.js"), ("@a",))

    def test_anchored_vs_unanchored(self) -> None:
        anchored = OwnerRule(1, "/build/", ("@a",))
        unanchored = OwnerRule(2, "build/", ("@a",))
        nested = OwnerRule(3, "src/build", ("@a",))
        self.assertTrue(anchored.matches("build/out.o"))
        self.assertFalse(anchored.matches("pkg/build/out.o"))
        self.assertTrue(unanchored.matches("pkg/build/out.o"))
        self.assertTrue(nested.matches("src/build/out.o"))
        self.assertFalse(nested.matches("lib/src/build/out.o"))

    def test_globs(self) -> None:
        direct = OwnerRule(1, "docs/*", ("@a",))
        self.assertTrue(direct.matches("docs/a.md"))
        self.assertFalse(direct.matches("docs/sub/a.md"))
        deep = OwnerRule(2, "docs/**/*.md", ("@a",))
        self.assertTrue(deep.matches("docs/a.md"))
        self.assertTrue(deep.matches("docs/x/y/a.md"))
        self.assertFalse(deep.matches("docs/x/a.txt"))
        single = OwnerRule(3, "file?.txt", ("@a",))
        self.assertTrue(single.matches("dir/file1.txt"))
        self.assertFalse(single.matches("file12.txt"))

    def test_directory_pattern_does_not_match_file_of_same_name(self) -> None:
        rule = OwnerRule(1, "logs/", ("@a",))
        self.assertFalse(rule.matches("logs"))
        self.assertTrue(rule.matches("logs/today.txt"))

    def test_rule_without_owners_unowns_path(self) -> None:
        rules = parse_codeowners("* @a\n/vendor/\n")
        self.assertEqual(resolve_owners(rules, "vendor/lib.c"), ())


class TestAudit(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        rules = parse_codeowners("/src/ @dev\n*.md @docs\n")
        audit = audit_codeowners(rules, ["src/a.py", "README.md", "setup.cfg", "ci/run.sh"])
        self.assertEqual(audit.unowned, ("ci/run.sh", "setup.cfg"))
        self.assertEqual(audit.coverage_percent, 50.0)
        self.assertEqual(audit.owner_file_counts, {"@docs": 1, "@dev": 1})

    def test_dead_rules(self) -> None:
        rules = parse_codeowners("src/legacy/ @old\n/ghost/ @nobody\nsrc/ @dev\n")
        audit = audit_codeowners(rules, ["src/legacy/a.py", "src/b.py"])
        self.assertEqual(
            audit.dead_rules,
            (DeadRule(rules[0], "shadowed"), DeadRule(rules[1], "unmatched")),
        )

    def test_invalid_owner_reported_and_rule_ignored(self) -> None:
        rules = parse_codeowners("* @ok\nsrc/ not-a-handle @fine\n")
        audit = audit_codeowners(rules, ["src/a.py"])
        self.assertEqual(audit.invalid_owners, ((2, "not-a-handle"),))
        self.assertEqual(audit.owners_by_path, {"src/a.py": ("@ok",)})
        self.assertEqual(audit.dead_rules, ())

    def test_deterministic_counts(self) -> None:
        rules = parse_codeowners("* @z @a\n*.py @m\n")
        paths = ["b.py", "./a.txt", "c.txt", "b.py"]
        first = audit_codeowners(rules, paths)
        second = audit_codeowners(rules, list(reversed(paths)))
        self.assertEqual(first, second)
        self.assertEqual(list(first.owner_file_counts.items()), [("@a", 2), ("@m", 1), ("@z", 2)])
        self.assertEqual(list(first.owners_by_path), ["a.txt", "b.py", "c.txt"])
        self.assertEqual(first.coverage_percent, 100.0)

    def test_empty_file_list(self) -> None:
        audit = audit_codeowners(parse_codeowners("* @a\n"), [])
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertEqual(audit.unowned, ())


if __name__ == "__main__":
    unittest.main()
