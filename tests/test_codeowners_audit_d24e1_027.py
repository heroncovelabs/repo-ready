import unittest

from repo_ready.codeowners_audit_d24e1_027 import (
    DeadRule,
    InvalidOwner,
    audit_ownership,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


def _matches(pattern: str, path: str) -> bool:
    (rule,) = parse_codeowners(f"{pattern} @owner")
    return rule.matches(path)


class ParseTests(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# global owners\n"
            "\n"
            "*       @org/core   # inline comment\n"
            "\\#odd  @alice\n"
            "docs/\n"
        )
        self.assertEqual(
            [(rule.line, rule.pattern, rule.owners) for rule in rules],
            [(3, "*", ("@org/core",)), (4, "\\#odd", ("@alice",)), (5, "docs/", ())],
        )
        self.assertTrue(rules[1].matches("#odd"))

    def test_owner_handle_validation(self) -> None:
        for handle in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@org/", "@a--b", "@" + "x" * 40):
            self.assertFalse(is_valid_owner(handle), handle)


class MatchTests(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(_matches("build", "build/out.o"))
        self.assertTrue(_matches("build", "pkg/build/out.o"))
        self.assertTrue(_matches("*.js", "web/src/app.js"))
        self.assertFalse(_matches("*.js", "web/src/app.jsx"))

    def test_anchored_pattern_matches_from_root_only(self) -> None:
        self.assertTrue(_matches("/build", "build/out.o"))
        self.assertFalse(_matches("/build", "pkg/build/out.o"))
        self.assertTrue(_matches("docs/api", "docs/api/index.md"))
        self.assertFalse(_matches("docs/api", "site/docs/api/index.md"))

    def test_directory_prefix(self) -> None:
        self.assertTrue(_matches("apps/", "apps/web/main.py"))
        self.assertTrue(_matches("apps/", "src/apps/cli.py"))
        self.assertFalse(_matches("apps/", "apps"))
        self.assertFalse(_matches("apps/", "apps.py"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(_matches("docs/*", "docs/intro.md"))
        self.assertFalse(_matches("docs/*", "docs/guide/setup.md"))
        self.assertTrue(_matches("docs/**", "docs/guide/setup.md"))
        self.assertTrue(_matches("**/logs", "a/b/logs/today.txt"))
        self.assertTrue(_matches("src/**/test_*.py", "src/test_a.py"))
        self.assertTrue(_matches("src/**/test_*.py", "src/x/y/test_a.py"))
        self.assertTrue(_matches("file?.txt", "file1.txt"))
        self.assertFalse(_matches("file?.txt", "file10.txt"))
        self.assertFalse(_matches("src/*.py", "src/pkg/mod.py"))


class PrecedenceTests(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        rules = parse_codeowners("* @org/core\n*.py @py-team\n/src/legacy/ @alice\n")
        self.assertEqual(resolve_owners(rules, "README.md"), ("@org/core",))
        self.assertEqual(resolve_owners(rules, "src/app.py"), ("@py-team",))
        self.assertEqual(resolve_owners(rules, "src/legacy/old.py"), ("@alice",))

    def test_order_reversal_changes_winner(self) -> None:
        rules = parse_codeowners("/src/legacy/ @alice\n*.py @py-team\n")
        self.assertEqual(resolve_owners(rules, "src/legacy/old.py"), ("@py-team",))

    def test_ownerless_rule_unassigns(self) -> None:
        rules = parse_codeowners("* @org/core\n/vendor/\n")
        self.assertEqual(resolve_owners(rules, "vendor/lib.c"), ())

    def test_line_with_invalid_owner_is_ignored(self) -> None:
        rules = parse_codeowners("* @org/core\n*.md @bob not-a-handle\n")
        self.assertEqual(resolve_owners(rules, "README.md"), ("@org/core",))


class AuditTests(unittest.TestCase):
    CODEOWNERS = (
        "/src/ @org/core\n"  # line 1: shadowed by lines 3 and 4
        "*.rb @ruby\n"  # line 2: matches nothing
        "/src/*.py @py\n"  # line 3
        "/src/pkg/ @alice @py\n"  # line 4
        "*.md docs-team\n"  # line 5: invalid owner
    )
    FILES = [
        "src/main.py",
        "./src/pkg/mod.py",
        "src/pkg/mod.py",
        "README.md",
        "scripts/run.sh",
    ]

    def setUp(self) -> None:
        self.audit = audit_ownership(parse_codeowners(self.CODEOWNERS), self.FILES)

    def test_effective_owners_and_unowned(self) -> None:
        self.assertEqual(
            self.audit.owners,
            {
                "README.md": (),
                "scripts/run.sh": (),
                "src/main.py": ("@py",),
                "src/pkg/mod.py": ("@alice", "@py"),
            },
        )
        self.assertEqual(self.audit.unowned, ("README.md", "scripts/run.sh"))

    def test_dead_rules(self) -> None:
        rules = parse_codeowners(self.CODEOWNERS)
        self.assertEqual(
            self.audit.dead_rules,
            (DeadRule(rules[0], "shadowed", (3, 4)), DeadRule(rules[1], "no-match")),
        )

    def test_invalid_owners(self) -> None:
        self.assertEqual(self.audit.invalid_owners, (InvalidOwner(5, "docs-team"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(list(self.audit.owner_file_counts.items()), [("@py", 2), ("@alice", 1)])
        self.assertEqual(self.audit.coverage_percent, 50.0)

    def test_results_are_independent_of_input_order(self) -> None:
        again = audit_ownership(parse_codeowners(self.CODEOWNERS), reversed(self.FILES))
        self.assertEqual(again, self.audit)

    def test_empty_file_list_is_fully_covered(self) -> None:
        audit = audit_ownership(parse_codeowners("* @org/core\n"), [])
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertEqual(audit.owner_file_counts, {})

    def test_coverage_rounds_to_two_decimals(self) -> None:
        audit = audit_ownership(parse_codeowners("a.txt @alice\n"), ["a.txt", "b.txt", "c.txt"])
        self.assertEqual(audit.coverage_percent, 33.33)
        self.assertEqual(audit.unowned, ("b.txt", "c.txt"))


if __name__ == "__main__":
    unittest.main()
