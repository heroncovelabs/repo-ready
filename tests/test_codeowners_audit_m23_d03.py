import unittest

from repo_ready.codeowners_audit_m23_d03 import (
    DeadRule,
    InvalidOwner,
    Rule,
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    pattern_matches,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        content = "# header\n\n*.py @py  # trailing comment\n\\#notes @docs\ndocs/\n"
        self.assertEqual(
            parse_codeowners(content),
            (
                Rule(3, "*.py", ("@py",)),
                Rule(4, "\\#notes", ("@docs",)),
                Rule(5, "docs/", ()),
            ),
        )

    def test_escaped_hash_pattern_matches_literal_name(self) -> None:
        self.assertTrue(pattern_matches("\\#notes", "#notes"))


class TestMatching(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("build", "build/out.txt"))
        self.assertTrue(pattern_matches("build", "src/build/out.txt"))
        self.assertTrue(pattern_matches("*.js", "web/app/main.js"))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        self.assertTrue(pattern_matches("/build", "build/out.txt"))
        self.assertFalse(pattern_matches("/build", "src/build/out.txt"))
        self.assertTrue(pattern_matches("src/build", "src/build/out.txt"))
        self.assertFalse(pattern_matches("src/build", "lib/src/build/out.txt"))

    def test_directory_prefix_owns_nested_files(self) -> None:
        self.assertTrue(pattern_matches("docs/", "docs/a/b/c.md"))
        self.assertFalse(pattern_matches("docs/", "docs"))
        self.assertTrue(pattern_matches("/apps/api/", "apps/api/v1/main.go"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(pattern_matches("docs/*", "docs/index.md"))
        self.assertFalse(pattern_matches("docs/*", "docs/guide/index.md"))
        self.assertTrue(pattern_matches("file?.txt", "file1.txt"))
        self.assertFalse(pattern_matches("file?.txt", "file10.txt"))
        self.assertTrue(pattern_matches("**/logs", "a/b/logs/x.log"))
        self.assertTrue(pattern_matches("src/**/test_*.py", "src/test_a.py"))
        self.assertTrue(pattern_matches("src/**/test_*.py", "src/a/b/test_a.py"))
        self.assertTrue(pattern_matches("vendor/**", "vendor/x/y.c"))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @all\n*.py @py\nsrc/legacy/ @legacy\n"
        self.assertEqual(owners_of(content, "README.md"), ("@all",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@legacy",))

    def test_order_matters(self) -> None:
        content = "src/legacy/ @legacy\n*.py @py\n* @all\n"
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@all",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        content = "* @all\ngenerated/\n"
        self.assertEqual(owners_of(content, "generated/out.txt"), ())


class TestOwnerValidation(unittest.TestCase):
    def test_valid_handles(self) -> None:
        for token in ("@alice", "@my-org/core_team", "dev@example.com"):
            self.assertTrue(is_valid_owner(token), token)

    def test_invalid_handles(self) -> None:
        for token in ("alice", "@-bad", "@bad-", "@a--b", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(token), token)


class TestAudit(unittest.TestCase):
    CONTENT = "\n".join(
        [
            "*.md @docs",
            "* @all",
            "/src/ @core bob",
            "src/vendor/",
            "*.rs @rust",
            "src/core/*.py @core @py",
        ]
    )
    FILES = [
        "README.md",
        "./setup.py",
        "src/app.py",
        "src/core/engine.py",
        "src/vendor/lib.py",
        "src/app.py",
    ]

    def setUp(self) -> None:
        self.report = audit_codeowners(self.CONTENT, self.FILES)

    def test_effective_owners_per_normalized_file(self) -> None:
        self.assertEqual(
            self.report.owners,
            {
                "README.md": ("@all",),
                "setup.py": ("@all",),
                "src/app.py": ("@core",),
                "src/core/engine.py": ("@core", "@py"),
                "src/vendor/lib.py": (),
            },
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("src/vendor/lib.py",))

    def test_dead_rules(self) -> None:
        rules = parse_codeowners(self.CONTENT)
        self.assertEqual(
            self.report.dead_rules,
            (
                DeadRule(rules[0], "shadowed", (2,)),
                DeadRule(rules[4], "unmatched"),
            ),
        )

    def test_invalid_owner_handles(self) -> None:
        self.assertEqual(self.report.invalid_owners, (InvalidOwner(3, "bob"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(self.report.owner_counts, {"@all": 2, "@core": 2, "@py": 1})
        self.assertEqual(list(self.report.owner_counts), ["@all", "@core", "@py"])
        self.assertEqual(self.report.coverage_percent, 80.0)

    def test_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(audit_codeowners(self.CONTENT, reversed(self.FILES)), self.report)

    def test_rule_with_only_invalid_owners_leaves_files_unowned(self) -> None:
        report = audit_codeowners("* nobody\n", ["a.txt", "b.txt", "c.txt"])
        self.assertEqual(report.unowned, ("a.txt", "b.txt", "c.txt"))
        self.assertEqual(report.coverage_percent, 0.0)
        self.assertEqual(report.owner_counts, {})

    def test_coverage_rounding_and_empty_file_list(self) -> None:
        report = audit_codeowners("a.txt @a\n", ["a.txt", "b.txt", "c.txt"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(audit_codeowners("* @a\n", []).coverage_percent, 100.0)

    def test_duplicate_owner_on_rule_counts_once_per_file(self) -> None:
        report = audit_codeowners("* @a @a\n", ["x.txt"])
        self.assertEqual(report.owners, {"x.txt": ("@a",)})
        self.assertEqual(report.owner_counts, {"@a": 1})


if __name__ == "__main__":
    unittest.main()
