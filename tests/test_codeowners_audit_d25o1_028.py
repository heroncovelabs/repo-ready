import unittest

from repo_ready.codeowners_audit_d25o1_028 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_ownership,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


class ParseTest(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# header\n\n*.py @py-team  # trailing comment\n\\#notes @scribe\ndocs/\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py-team",)),
                OwnerRule(4, "\\#notes", ("@scribe",)),
                OwnerRule(5, "docs/", ()),
            ),
        )

    def test_owner_handle_validation(self) -> None:
        for handle in ("@octocat", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("octocat", "@-bad", "@org/", "@" + "a" * 40, "user@host"):
            self.assertFalse(is_valid_owner(handle), handle)


class MatchTest(unittest.TestCase):
    def owners(self, content: str, path: str) -> tuple[str, ...]:
        return resolve_owners(parse_codeowners(content), path)

    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/src/ @src\n"
        self.assertEqual(self.owners(content, "README.md"), ("@default",))
        self.assertEqual(self.owners(content, "lib/app.js"), ("@js",))
        self.assertEqual(self.owners(content, "src/app.js"), ("@src",))

    def test_earlier_rule_does_not_override_later(self) -> None:
        content = "/src/ @src\n* @default\n"
        self.assertEqual(self.owners(content, "src/app.js"), ("@default",))

    def test_anchored_vs_unanchored(self) -> None:
        self.assertEqual(self.owners("build/ @b\n", "pkg/build/out.o"), ("@b",))
        self.assertEqual(self.owners("/build/ @b\n", "pkg/build/out.o"), ())
        self.assertEqual(self.owners("/build/ @b\n", "build/out.o"), ("@b",))
        self.assertEqual(self.owners("src/lib @l\n", "src/lib/a.py"), ("@l",))
        self.assertEqual(self.owners("src/lib @l\n", "x/src/lib/a.py"), ())

    def test_glob_wildcards(self) -> None:
        self.assertEqual(self.owners("docs/* @d\n", "docs/a.md"), ("@d",))
        self.assertEqual(self.owners("docs/* @d\n", "docs/sub/a.md"), ())
        self.assertEqual(self.owners("docs/** @d\n", "docs/sub/a.md"), ("@d",))
        self.assertEqual(self.owners("**/logs @l\n", "a/b/logs/x.log"), ("@l",))
        self.assertEqual(self.owners("file?.txt @f\n", "dir/file1.txt"), ("@f",))
        self.assertEqual(self.owners("*.md @m\n", "docs/readme.md"), ("@m",))

    def test_directory_prefix_requires_directory(self) -> None:
        self.assertEqual(self.owners("docs/ @d\n", "docs"), ())
        self.assertEqual(self.owners("/docs @d\n", "docs"), ("@d",))
        self.assertEqual(self.owners("/docs @d\n", "docsite/index.md"), ())

    def test_rule_without_owners_unsets_ownership(self) -> None:
        self.assertEqual(self.owners("* @all\n/vendor/\n", "vendor/lib.c"), ())

    def test_invalid_owner_line_is_skipped(self) -> None:
        self.assertEqual(self.owners("* @all\n*.py not-a-handle\n", "a.py"), ("@all",))


class AuditTest(unittest.TestCase):
    CONTENT = (
        "*.py @py\n"  # 1: dead, every .py file is overridden below
        "/src/ @core @org/reviewers\n"  # 2
        "/tests/ @qa\n"  # 3
        "*.txt @docs\n"  # 4: matches nothing
        "/scripts/ bogus\n"  # 5: invalid owner
        "/src/ @core\n"  # 6
    )
    PATHS = [
        "src/a.py",
        "src/b.py",
        "tests/test_a.py",
        "README.md",
        "scripts/run.sh",
        "src/a.py",
    ]

    def setUp(self) -> None:
        self.audit = audit_ownership(self.CONTENT, self.PATHS)

    def test_effective_owners_and_unowned(self) -> None:
        self.assertEqual(
            self.audit.owners_by_path,
            {
                "README.md": (),
                "scripts/run.sh": (),
                "src/a.py": ("@core",),
                "src/b.py": ("@core",),
                "tests/test_a.py": ("@qa",),
            },
        )
        self.assertEqual(self.audit.unowned, ("README.md", "scripts/run.sh"))

    def test_dead_rules(self) -> None:
        rules = parse_codeowners(self.CONTENT)
        self.assertEqual(
            self.audit.dead_rules,
            (
                DeadRule(rules[0], (3, 6)),
                DeadRule(rules[1], (6,)),
                DeadRule(rules[3], ()),
            ),
        )

    def test_invalid_owners(self) -> None:
        self.assertEqual(self.audit.invalid_owners, (InvalidOwner(5, "bogus"),))

    def test_counts_and_coverage(self) -> None:
        self.assertEqual(self.audit.owner_file_counts, {"@core": 2, "@qa": 1})
        self.assertEqual(list(self.audit.owner_file_counts), ["@core", "@qa"])
        self.assertEqual(self.audit.coverage_percent, 60.0)

    def test_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(audit_ownership(self.CONTENT, reversed(self.PATHS)), self.audit)

    def test_empty_file_list_is_fully_covered(self) -> None:
        self.assertEqual(audit_ownership("* @all\n", []).coverage_percent, 100.0)

    def test_coverage_rounding(self) -> None:
        audit = audit_ownership("/a/ @x\n", ["a/1", "b/1", "c/1"])
        self.assertEqual(audit.coverage_percent, 33.33)


if __name__ == "__main__":
    unittest.main()
