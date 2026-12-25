import unittest

from repo_ready.codeowners_audit_d25o2_057 import (
    DeadRule,
    InvalidOwner,
    Rule,
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


def _matches(pattern: str, path: str) -> bool:
    return Rule(1, pattern, ("@o",)).matches(path)


class TestParse(unittest.TestCase):
    def test_comments_blank_lines_and_owners(self) -> None:
        text = "# header\n\n*.py @dev  # inline comment\n/docs/ @docs docs@example.com\n\\#notes @a\n"
        rules = parse_codeowners(text)
        self.assertEqual(
            rules,
            [
                Rule(3, "*.py", ("@dev",)),
                Rule(4, "/docs/", ("@docs", "docs@example.com")),
                Rule(5, "#notes", ("@a",)),
            ],
        )

    def test_pattern_without_owners(self) -> None:
        self.assertEqual(parse_codeowners("vendor/\n"), [Rule(1, "vendor/", ())])


class TestMatching(unittest.TestCase):
    def test_unanchored_matches_at_any_depth(self) -> None:
        self.assertTrue(_matches("*.js", "app.js"))
        self.assertTrue(_matches("*.js", "src/web/app.js"))
        self.assertTrue(_matches("build", "build/out.txt"))
        self.assertTrue(_matches("build", "pkg/build/out.txt"))
        self.assertTrue(_matches("logs/", "deep/logs/a.log"))

    def test_anchored_matches_only_from_root(self) -> None:
        self.assertTrue(_matches("/build", "build/out.txt"))
        self.assertFalse(_matches("/build", "pkg/build/out.txt"))
        self.assertTrue(_matches("src/app", "src/app/main.py"))
        self.assertFalse(_matches("src/app", "lib/src/app/main.py"))

    def test_directory_prefix(self) -> None:
        self.assertTrue(_matches("/docs/", "docs/a/b/c.md"))
        self.assertFalse(_matches("/docs/", "docs"))
        self.assertFalse(_matches("/docs/", "docsite/index.md"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(_matches("docs/*", "docs/intro.md"))
        self.assertFalse(_matches("docs/*", "docs/guide/intro.md"))
        self.assertTrue(_matches("docs/**", "docs/guide/intro.md"))
        self.assertTrue(_matches("**/tests/*.py", "a/b/tests/test_x.py"))
        self.assertTrue(_matches("src/**/util.py", "src/util.py"))
        self.assertTrue(_matches("src/**/util.py", "src/a/b/util.py"))
        self.assertTrue(_matches("file?.txt", "file1.txt"))
        self.assertFalse(_matches("file?.txt", "file10.txt"))
        self.assertFalse(_matches("src/*.py", "src/pkg/mod.py"))


class TestResolve(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @all\n*.py @py\n/src/legacy/ @legacy\n")
        self.assertEqual(resolve_owners(rules, "README.md"), ("@all",))
        self.assertEqual(resolve_owners(rules, "src/app.py"), ("@py",))
        self.assertEqual(resolve_owners(rules, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_winner(self) -> None:
        rules = parse_codeowners("/src/legacy/ @legacy\n*.py @py\n")
        self.assertEqual(resolve_owners(rules, "src/legacy/old.py"), ("@py",))

    def test_rule_without_owners_unowns(self) -> None:
        rules = parse_codeowners("* @all\n/vendor/\n")
        self.assertEqual(resolve_owners(rules, "vendor/lib.c"), ())


class TestOwnerValidation(unittest.TestCase):
    def test_handles(self) -> None:
        for owner in ("@alice", "@my-org/core_team", "dev@example.com"):
            self.assertTrue(is_valid_owner(owner), owner)
        for owner in ("alice", "@-bad", "@org/", "@a--b", "@" + "x" * 40):
            self.assertFalse(is_valid_owner(owner), owner)


class TestAudit(unittest.TestCase):
    def setUp(self) -> None:
        self.rules = parse_codeowners(
            "\n".join(
                [
                    "*.md @docs",  # 1: shadowed by line 4 for every match
                    "/src/ @dev bogus",  # 2: invalid handle
                    "/src/gen/",  # 3: no owners -> unowned
                    "*.md @writers",  # 4
                    "/missing/ @ghost",  # 5: matches nothing
                ]
            )
        )
        self.files = ["src/b.py", "./src/a.py", "README.md", "src/gen/x.py", "Makefile", "src/a.py"]

    def test_effective_owners_and_unowned(self) -> None:
        report = audit_codeowners(self.rules, self.files)
        self.assertEqual(
            report.owners_by_file,
            {
                "Makefile": (),
                "README.md": ("@writers",),
                "src/a.py": ("@dev",),
                "src/b.py": ("@dev",),
                "src/gen/x.py": (),
            },
        )
        self.assertEqual(report.unowned, ("Makefile", "src/gen/x.py"))

    def test_dead_rules(self) -> None:
        report = audit_codeowners(self.rules, self.files)
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(self.rules[0], "shadowed", (4,)),
                DeadRule(self.rules[4], "no-match"),
            ),
        )

    def test_invalid_owners(self) -> None:
        report = audit_codeowners(self.rules, self.files)
        self.assertEqual(report.invalid_owners, (InvalidOwner(2, "bogus"),))

    def test_counts_and_coverage_are_deterministic(self) -> None:
        report = audit_codeowners(self.rules, self.files)
        reordered = audit_codeowners(self.rules, list(reversed(self.files)))
        self.assertEqual(report.owner_file_counts, {"@dev": 2, "@writers": 1})
        self.assertEqual(list(report.owner_file_counts), ["@dev", "@writers"])
        self.assertEqual(report.coverage_percent, 60.0)
        self.assertEqual(report, reordered)

    def test_coverage_rounding_and_empty(self) -> None:
        rules = parse_codeowners("/a/ @x\n")
        self.assertEqual(audit_codeowners(rules, ["a/1", "b/2", "c/3"]).coverage_percent, 33.33)
        self.assertEqual(audit_codeowners(rules, []).coverage_percent, 100.0)

    def test_no_rules_leaves_everything_unowned(self) -> None:
        report = audit_codeowners([], ["x.py"])
        self.assertEqual(report.unowned, ("x.py",))
        self.assertEqual(report.coverage_percent, 0.0)
        self.assertEqual(report.owner_file_counts, {})


if __name__ == "__main__":
    unittest.main()
