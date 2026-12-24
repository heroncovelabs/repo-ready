import unittest

from repo_ready.codeowners_audit_m23_c03 import (
    DeadRule,
    InvalidOwner,
    audit_coverage,
    effective_owners,
    parse_codeowners,
)


class TestParse(unittest.TestCase):
    def test_comments_and_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners("# header\n\n*.py @py  # trailing\n  \ndocs/ @docs\n")
        self.assertEqual([(r.line, r.pattern, r.owners) for r in rules], [
            (3, "*.py", ("@py",)),
            (5, "docs/", ("@docs",)),
        ])


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @all\n*.py @py\nsrc/ @src\n")
        self.assertEqual(effective_owners(rules, "src/app.py"), ("@src",))
        self.assertEqual(effective_owners(rules, "tools/run.py"), ("@py",))
        self.assertEqual(effective_owners(rules, "README.md"), ("@all",))

    def test_order_reversal_changes_owner(self) -> None:
        rules = parse_codeowners("src/ @src\n*.py @py\n")
        self.assertEqual(effective_owners(rules, "src/app.py"), ("@py",))

    def test_rule_with_invalid_owner_is_skipped(self) -> None:
        rules = parse_codeowners("* @all\n*.py not-a-handle\n")
        self.assertEqual(effective_owners(rules, "app.py"), ("@all",))


class TestAnchoring(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        rules = parse_codeowners("build/ @build\n")
        self.assertEqual(effective_owners(rules, "build/out.txt"), ("@build",))
        self.assertEqual(effective_owners(rules, "pkg/build/out.txt"), ("@build",))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        rules = parse_codeowners("/build/ @build\n")
        self.assertEqual(effective_owners(rules, "build/out.txt"), ("@build",))
        self.assertEqual(effective_owners(rules, "pkg/build/out.txt"), ())

    def test_inner_slash_anchors_pattern(self) -> None:
        rules = parse_codeowners("docs/*.md @docs\n")
        self.assertEqual(effective_owners(rules, "docs/a.md"), ("@docs",))
        self.assertEqual(effective_owners(rules, "x/docs/a.md"), ())
        self.assertEqual(effective_owners(rules, "docs/sub/a.md"), ())

    def test_double_star_spans_directories(self) -> None:
        rules = parse_codeowners("**/tests/*.py @qa\n")
        self.assertEqual(effective_owners(rules, "tests/a.py"), ("@qa",))
        self.assertEqual(effective_owners(rules, "pkg/x/tests/a.py"), ("@qa",))


class TestDeadRules(unittest.TestCase):
    def test_shadowed_rule_is_reported_with_overriding_lines(self) -> None:
        report = audit_coverage("*.py @py\n* @all\n", ["a.py", "b.txt"])
        self.assertEqual(report.dead_rules, (DeadRule(1, "*.py", "shadowed", (2,)),))

    def test_unmatched_rule_is_reported(self) -> None:
        report = audit_coverage("* @all\n/legacy/ @old\n", ["a.py"])
        self.assertEqual(report.dead_rules, (DeadRule(2, "/legacy/", "unmatched"),))

    def test_partially_overridden_rule_is_live(self) -> None:
        report = audit_coverage("* @all\n*.py @py\n", ["a.py", "b.txt"])
        self.assertEqual(report.dead_rules, ())


class TestInvalidOwners(unittest.TestCase):
    def test_invalid_handles_are_reported(self) -> None:
        content = "* @ok @org/team dev@example.com bad @-nope\n"
        report = audit_coverage(content, ["a.py"])
        self.assertEqual(report.invalid_owners, (
            InvalidOwner(1, "*", "bad"),
            InvalidOwner(1, "*", "@-nope"),
        ))
        self.assertEqual(report.unowned, ("a.py",))
        self.assertEqual(report.dead_rules, ())


class TestCoverage(unittest.TestCase):
    def test_unowned_files_and_percentage(self) -> None:
        report = audit_coverage("src/ @src\n/docs/ @docs\n", [
            "src/a.py", "docs/b.md", "setup.py", "Makefile",
        ])
        self.assertEqual(report.unowned, ("Makefile", "setup.py"))
        self.assertEqual(report.coverage_percent, 50.0)

    def test_pattern_without_owners_unowns_files(self) -> None:
        report = audit_coverage("* @all\n/vendor/\n", ["a.py", "vendor/lib.py"])
        self.assertEqual(report.unowned, ("vendor/lib.py",))
        self.assertEqual(report.coverage_percent, 50.0)

    def test_percentage_is_rounded(self) -> None:
        report = audit_coverage("a @x\n", ["a", "b", "c"])
        self.assertEqual(report.coverage_percent, 33.33)

    def test_empty_file_list_is_fully_covered(self) -> None:
        self.assertEqual(audit_coverage("* @all\n", []).coverage_percent, 100.0)

    def test_owner_counts_are_deterministic(self) -> None:
        content = "* @all\n*.py @py @all\nREADME.md @docs\n"
        files = ["z.py", "a.py", "README.md", "./a.py", "Makefile"]
        report = audit_coverage(content, files)
        self.assertEqual(report.owner_file_counts, (("@all", 3), ("@py", 2), ("@docs", 1)))
        self.assertEqual(report.owners, (
            ("Makefile", ("@all",)),
            ("README.md", ("@docs",)),
            ("a.py", ("@py", "@all")),
            ("z.py", ("@py", "@all")),
        ))
        self.assertEqual(audit_coverage(content, reversed(files)), report)


if __name__ == "__main__":
    unittest.main()
