import unittest

from repo_ready.codeowners_audit_d25o6a_169 import (
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


class ParseTests(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# global owners\n"
            "\n"
            "*       @org/core  # trailing comment\n"
            "\\#notes @alice\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*", ("@org/core",)),
                OwnerRule(4, "\\#notes", ("@alice",)),
            ),
        )

    def test_escaped_hash_pattern_matches_literal_file(self) -> None:
        rules = parse_codeowners("\\#notes @alice\n")
        self.assertEqual(resolve_owners(rules, "#notes"), ("@alice",))

    def test_owner_validation(self) -> None:
        for handle in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@org/", "@" + "a" * 40):
            self.assertFalse(is_valid_owner(handle), handle)


class MatchTests(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @all\n*.py @py\n/src/legacy/ @legacy\n")
        self.assertEqual(resolve_owners(rules, "README.md"), ("@all",))
        self.assertEqual(resolve_owners(rules, "src/app.py"), ("@py",))
        self.assertEqual(resolve_owners(rules, "src/legacy/old.py"), ("@legacy",))

    def test_earlier_rule_does_not_override_later_rule(self) -> None:
        rules = parse_codeowners("/src/legacy/ @legacy\n*.py @py\n")
        self.assertEqual(resolve_owners(rules, "src/legacy/old.py"), ("@py",))

    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        rules = parse_codeowners("build/ @ops\n")
        self.assertEqual(resolve_owners(rules, "build/out.txt"), ("@ops",))
        self.assertEqual(resolve_owners(rules, "pkg/build/out.txt"), ("@ops",))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        rules = parse_codeowners("/build/ @ops\n")
        self.assertEqual(resolve_owners(rules, "build/out.txt"), ("@ops",))
        self.assertEqual(resolve_owners(rules, "pkg/build/out.txt"), ())

    def test_inner_slash_anchors_pattern(self) -> None:
        rules = parse_codeowners("docs/api @docs\n")
        self.assertTrue(rules[0].anchored)
        self.assertEqual(resolve_owners(rules, "docs/api/index.md"), ("@docs",))
        self.assertEqual(resolve_owners(rules, "site/docs/api/index.md"), ())

    def test_trailing_slash_matches_directories_only(self) -> None:
        rules = parse_codeowners("logs/ @ops\n")
        self.assertEqual(resolve_owners(rules, "logs"), ())
        self.assertEqual(resolve_owners(rules, "logs/a/b.txt"), ("@ops",))

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        rules = parse_codeowners("docs/* @docs\n")
        self.assertEqual(resolve_owners(rules, "docs/guide.md"), ("@docs",))
        self.assertEqual(resolve_owners(rules, "docs/api/ref.md"), ())

    def test_double_star_spans_directories(self) -> None:
        rules = parse_codeowners("**/tests/*.py @qa\napps/** @apps\n")
        self.assertEqual(resolve_owners(rules, "tests/test_a.py"), ("@qa",))
        self.assertEqual(resolve_owners(rules, "pkg/sub/tests/test_a.py"), ("@qa",))
        self.assertEqual(resolve_owners(rules, "apps/web/src/main.ts"), ("@apps",))

    def test_question_mark_and_star_do_not_cross_slash(self) -> None:
        rules = parse_codeowners("/v?/*.json @api\n")
        self.assertEqual(resolve_owners(rules, "v1/spec.json"), ("@api",))
        self.assertEqual(resolve_owners(rules, "v1/x/spec.json"), ())
        self.assertEqual(resolve_owners(rules, "v10/spec.json"), ())


class AuditTests(unittest.TestCase):
    CONTENT = (
        "*.md @docs\n"
        "/src/ @dev\n"
        "/src/*.py @py not-a-handle\n"
        "*.rs @rust\n"
        "/src/gen/ \n"
        "*.md @writers\n"
    )
    FILES = [
        "README.md",
        "src/app.py",
        "src/lib/util.py",
        "src/gen/out.py",
        "Makefile",
        "src/app.py",
    ]

    def setUp(self) -> None:
        self.report = audit_coverage(self.CONTENT, self.FILES)

    def test_resolves_effective_owners(self) -> None:
        self.assertEqual(
            self.report.owners,
            {
                "Makefile": (),
                "README.md": ("@writers",),
                "src/app.py": ("@py",),
                "src/gen/out.py": (),
                "src/lib/util.py": ("@dev",),
            },
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("Makefile", "src/gen/out.py"))

    def test_dead_rules(self) -> None:
        dead = {item.rule.line: item.shadowed_by for item in self.report.dead_rules}
        self.assertEqual(dead, {1: (6,), 4: ()})

    def test_invalid_owner_handles(self) -> None:
        self.assertEqual(self.report.invalid_owners, (InvalidOwner(3, "not-a-handle"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(
            list(self.report.owner_file_counts.items()),
            [("@dev", 1), ("@py", 1), ("@writers", 1)],
        )
        self.assertEqual(self.report.coverage_percent, 60.0)

    def test_report_is_independent_of_input_order(self) -> None:
        self.assertEqual(audit_coverage(self.CONTENT, reversed(self.FILES)), self.report)

    def test_counts_sorted_by_count_then_handle(self) -> None:
        report = audit_coverage("* @b @a\n*.py @c\n", ["x.py", "y.txt", "z.txt"])
        self.assertEqual(list(report.owner_file_counts), ["@a", "@b", "@c"])
        self.assertEqual(report.coverage_percent, 100.0)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_coverage("* @all\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_file_counts, {})


if __name__ == "__main__":
    unittest.main()
