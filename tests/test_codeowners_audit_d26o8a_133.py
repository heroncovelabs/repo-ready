import unittest

from repo_ready.codeowners_audit_d26o8a_133 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        content = "# header\n\n*.py @py  # trailing comment\n\\#notes.txt @docs\n"
        self.assertEqual(
            parse_codeowners(content),
            (
                OwnerRule(3, "*.py", ("@py",)),
                OwnerRule(4, "\\#notes.txt", ("@docs",)),
            ),
        )

    def test_escaped_hash_pattern_matches_literal_name(self) -> None:
        rules = parse_codeowners("\\#notes.txt @docs\n")
        self.assertEqual(resolve_owners(rules, "#notes.txt"), ("@docs",))

    def test_owner_handle_validation(self) -> None:
        for handle in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@org/", "@" + "a" * 40):
            self.assertFalse(is_valid_owner(handle), handle)


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @all\n*.py @py\n/src/ @src\n")
        self.assertEqual(resolve_owners(rules, "README.md"), ("@all",))
        self.assertEqual(resolve_owners(rules, "tools/run.py"), ("@py",))
        self.assertEqual(resolve_owners(rules, "src/app.py"), ("@src",))

    def test_order_reversal_changes_winner(self) -> None:
        rules = parse_codeowners("/src/ @src\n*.py @py\n")
        self.assertEqual(resolve_owners(rules, "src/app.py"), ("@py",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        rules = parse_codeowners("* @all\n/vendor/\n")
        self.assertEqual(resolve_owners(rules, "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        rules = parse_codeowners("* @all\n*.py not-a-handle\n")
        self.assertEqual(resolve_owners(rules, "app.py"), ("@all",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        rules = parse_codeowners("docs @docs\n")
        self.assertFalse(rules[0].anchored)
        self.assertEqual(resolve_owners(rules, "docs/a.md"), ("@docs",))
        self.assertEqual(resolve_owners(rules, "pkg/docs/b.md"), ("@docs",))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        for pattern in ("/docs", "/docs/", "app/docs"):
            rule = parse_codeowners(f"{pattern} @docs\n")[0]
            self.assertTrue(rule.anchored, pattern)
        rules = parse_codeowners("/docs/ @docs\n")
        self.assertEqual(resolve_owners(rules, "docs/a.md"), ("@docs",))
        self.assertEqual(resolve_owners(rules, "pkg/docs/b.md"), ())

    def test_inner_slash_anchors_pattern(self) -> None:
        rules = parse_codeowners("app/config @cfg\n")
        self.assertEqual(resolve_owners(rules, "app/config/x.yml"), ("@cfg",))
        self.assertEqual(resolve_owners(rules, "lib/app/config/x.yml"), ())

    def test_directory_only_pattern_skips_same_named_file(self) -> None:
        rules = parse_codeowners("build/ @ops\n")
        self.assertEqual(resolve_owners(rules, "build/out.o"), ("@ops",))
        self.assertEqual(resolve_owners(rules, "build"), ())

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        rules = parse_codeowners("docs/* @docs\n")
        self.assertEqual(resolve_owners(rules, "docs/a.md"), ("@docs",))
        self.assertEqual(resolve_owners(rules, "docs/sub/b.md"), ())

    def test_double_star_spans_directories(self) -> None:
        rules = parse_codeowners("/src/**/test_*.py @qa\ndocs/** @docs\n")
        self.assertEqual(resolve_owners(rules, "src/test_a.py"), ("@qa",))
        self.assertEqual(resolve_owners(rules, "src/x/y/test_b.py"), ("@qa",))
        self.assertEqual(resolve_owners(rules, "docs/x/y.md"), ("@docs",))
        self.assertEqual(resolve_owners(rules, "src/x/a.py"), ())

    def test_question_mark_does_not_cross_slash(self) -> None:
        rules = parse_codeowners("/v? @v\n")
        self.assertEqual(resolve_owners(rules, "v1/a.txt"), ("@v",))
        self.assertEqual(resolve_owners(rules, "v/a.txt"), ())


class TestAudit(unittest.TestCase):
    CONTENT = "\n".join(
        [
            "# owners",
            "*.md @docs",
            "/src/ @core @org/backend",
            "/src/legacy/ @old",
            "/src/legacy/ @legacy",
            "*.rs @rust",
            "/tools/ nobody",
        ]
    )
    FILES = [
        "README.md",
        "src/app.py",
        "src/legacy/old.py",
        "src/app.py",
        "scripts/deploy.sh",
        "tools/lint.py",
    ]

    def setUp(self) -> None:
        self.report = audit_coverage(self.CONTENT, self.FILES)

    def test_effective_owners_per_file(self) -> None:
        self.assertEqual(
            self.report.owners,
            {
                "README.md": ("@docs",),
                "scripts/deploy.sh": (),
                "src/app.py": ("@core", "@org/backend"),
                "src/legacy/old.py": ("@legacy",),
                "tools/lint.py": (),
            },
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("scripts/deploy.sh", "tools/lint.py"))

    def test_dead_rules(self) -> None:
        rules = self.report.rules
        self.assertEqual(
            self.report.dead_rules,
            (
                DeadRule(rules[2], "shadowed", (5,)),
                DeadRule(rules[4], "unmatched"),
            ),
        )

    def test_invalid_owner_handles(self) -> None:
        self.assertEqual(self.report.invalid_owners, (InvalidOwner(7, "nobody"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(
            list(self.report.owner_file_counts.items()),
            [("@core", 1), ("@docs", 1), ("@legacy", 1), ("@org/backend", 1)],
        )
        self.assertEqual(self.report.coverage_percent, 60.0)

    def test_report_is_independent_of_input_order(self) -> None:
        reversed_report = audit_coverage(self.CONTENT, reversed(self.FILES))
        self.assertEqual(reversed_report, self.report)
        self.assertEqual(list(reversed_report.owners), list(self.report.owners))

    def test_shared_owner_counted_across_files(self) -> None:
        report = audit_coverage("* @all\n*.py @all @py\n", ["a.py", "b.txt", "c/d.py"])
        self.assertEqual(report.owner_file_counts, {"@all": 3, "@py": 2})
        self.assertEqual(report.coverage_percent, 100.0)

    def test_coverage_rounding_and_empty_input(self) -> None:
        report = audit_coverage("/a/ @a\n", ["a/x", "b/y", "c/z"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(audit_coverage("* @a\n", []).coverage_percent, 100.0)

    def test_rejects_paths_outside_repository(self) -> None:
        with self.assertRaises(ValueError):
            audit_coverage("* @a\n", ["../secret"])


if __name__ == "__main__":
    unittest.main()
