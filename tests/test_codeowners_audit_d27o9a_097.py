import unittest

from repo_ready.codeowners_audit_d27o9a_097 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    effective_owners,
    is_valid_owner,
    parse_codeowners,
    pattern_matches,
)


class TestParse(unittest.TestCase):
    def test_skips_comments_blank_lines_and_trailing_comments(self) -> None:
        text = "# header\n\n*.py @py  # python\n  # indented\n/docs/ @docs\n"
        self.assertEqual(
            parse_codeowners(text),
            (OwnerRule(3, "*.py", ("@py",)), OwnerRule(5, "/docs/", ("@docs",))),
        )

    def test_escaped_hash_pattern(self) -> None:
        (rule,) = parse_codeowners("\\#notes @a\n")
        self.assertTrue(rule.matches("#notes"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @all\n*.py @py\n/src/legacy/ @legacy\n")
        self.assertEqual(effective_owners(rules, "src/legacy/a.py"), ("@legacy",))
        self.assertEqual(effective_owners(rules, "src/new.py"), ("@py",))
        self.assertEqual(effective_owners(rules, "README.md"), ("@all",))

    def test_order_matters(self) -> None:
        rules = parse_codeowners("/src/legacy/ @legacy\n*.py @py\n")
        self.assertEqual(effective_owners(rules, "src/legacy/a.py"), ("@py",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        rules = parse_codeowners("* @all\n/vendor/\n")
        self.assertEqual(effective_owners(rules, "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        rules = parse_codeowners("* @all\n*.py bad!owner\n")
        self.assertEqual(effective_owners(rules, "a.py"), ("@all",))


class TestMatching(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("build/", "build/out.o"))
        self.assertTrue(pattern_matches("build/", "pkg/build/out.o"))
        self.assertTrue(pattern_matches("Makefile", "sub/Makefile"))

    def test_anchored_pattern_only_matches_from_root(self) -> None:
        self.assertTrue(pattern_matches("/build/", "build/out.o"))
        self.assertFalse(pattern_matches("/build/", "pkg/build/out.o"))
        self.assertTrue(pattern_matches("docs/api", "docs/api/index.md"))
        self.assertFalse(pattern_matches("docs/api", "x/docs/api/index.md"))

    def test_directory_prefix_owns_nested_files(self) -> None:
        self.assertTrue(pattern_matches("/src/app", "src/app/a/b/c.py"))
        self.assertFalse(pattern_matches("/src/app", "src/application.py"))

    def test_trailing_slash_requires_directory(self) -> None:
        self.assertFalse(pattern_matches("logs/", "logs"))
        self.assertTrue(pattern_matches("logs", "logs"))

    def test_single_star_and_question_mark_do_not_cross_slash(self) -> None:
        self.assertTrue(pattern_matches("docs/*", "docs/a.md"))
        self.assertFalse(pattern_matches("docs/*", "docs/sub/a.md"))
        self.assertTrue(pattern_matches("v?.txt", "v1.txt"))
        self.assertFalse(pattern_matches("v?.txt", "v10.txt"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(pattern_matches("**/tests/*.py", "a/b/tests/t.py"))
        self.assertTrue(pattern_matches("/src/**/conf.yml", "src/conf.yml"))
        self.assertTrue(pattern_matches("/src/**/conf.yml", "src/x/y/conf.yml"))
        self.assertTrue(pattern_matches("/assets/**", "assets/img/a.png"))

    def test_path_normalization(self) -> None:
        self.assertTrue(pattern_matches("/src/", "./src\\a.py"))


class TestOwnerHandles(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for handle in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestAudit(unittest.TestCase):
    TEXT = (
        "*.md @docs\n"  # line 1: shadowed by line 4 for every match
        "/src/ @core\n"  # line 2
        "*.rs @rust\n"  # line 3: matches nothing
        "* @all\n"  # line 4
        "/src/ @core @org/reviewers\n"  # line 5
        "/vendor/\n"  # line 6: explicitly unowned
        "/scripts/ nobody\n"  # line 7: invalid owner, ignored
    )
    FILES = [
        "README.md",
        "src/main.py",
        "./src/util.py",
        "src/main.py",
        "vendor/lib.c",
        "scripts/run.sh",
    ]

    def setUp(self) -> None:
        self.report = audit_coverage(self.TEXT, self.FILES)

    def test_owners_by_path(self) -> None:
        self.assertEqual(
            self.report.owners_by_path,
            {
                "README.md": ("@all",),
                "scripts/run.sh": ("@all",),
                "src/main.py": ("@core", "@org/reviewers"),
                "src/util.py": ("@core", "@org/reviewers"),
                "vendor/lib.c": (),
            },
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("vendor/lib.c",))

    def test_dead_rules(self) -> None:
        self.assertEqual(
            self.report.dead_rules,
            (
                DeadRule(1, "*.md", "shadowed", (4,)),
                DeadRule(2, "/src/", "shadowed", (5,)),
                DeadRule(3, "*.rs", "no-match"),
            ),
        )

    def test_invalid_owners(self) -> None:
        self.assertEqual(self.report.invalid_owners, (InvalidOwner(7, "/scripts/", "nobody"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(
            list(self.report.owner_file_counts.items()),
            [("@all", 2), ("@core", 2), ("@org/reviewers", 2)],
        )
        self.assertEqual(self.report.coverage_percent, 80.0)

    def test_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(audit_coverage(self.TEXT, reversed(self.FILES)), self.report)

    def test_no_rules_leaves_everything_unowned(self) -> None:
        report = audit_coverage("# empty\n", ["b.py", "a.py"])
        self.assertEqual(report.unowned, ("a.py", "b.py"))
        self.assertEqual(report.coverage_percent, 0.0)
        self.assertEqual(report.owner_file_counts, {})

    def test_no_files_is_full_coverage(self) -> None:
        report = audit_coverage("* @all\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.dead_rules, (DeadRule(1, "*", "no-match"),))

    def test_coverage_is_rounded(self) -> None:
        report = audit_coverage("/a/ @x\n", ["a/1", "b/1", "c/1"])
        self.assertEqual(report.coverage_percent, 33.33)


if __name__ == "__main__":
    unittest.main()
