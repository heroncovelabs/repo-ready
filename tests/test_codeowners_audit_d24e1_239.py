import unittest

from repo_ready.codeowners import parse_codeowners
from repo_ready.codeowners_audit_d24e1_239 import (
    DeadRule,
    InvalidOwner,
    audit_coverage,
    effective_owners,
)


class TestEffectiveOwners(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        rules = parse_codeowners("*.py @python\n/src/ @core\n")
        self.assertEqual(effective_owners(rules, "src/app.py"), ("@core",))
        self.assertEqual(effective_owners(rules, "tools/run.py"), ("@python",))

    def test_earlier_rule_does_not_override_later(self) -> None:
        rules = parse_codeowners("/src/ @core\n*.py @python\n")
        self.assertEqual(effective_owners(rules, "src/app.py"), ("@python",))
        self.assertEqual(effective_owners(rules, "src/data.json"), ("@core",))

    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        rules = parse_codeowners("docs/ @writers\n")
        self.assertEqual(effective_owners(rules, "docs/index.md"), ("@writers",))
        self.assertEqual(effective_owners(rules, "pkg/docs/index.md"), ("@writers",))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        rules = parse_codeowners("/docs/ @writers\n")
        self.assertEqual(effective_owners(rules, "docs/index.md"), ("@writers",))
        self.assertEqual(effective_owners(rules, "pkg/docs/index.md"), ())

    def test_glob_wildcards(self) -> None:
        rules = parse_codeowners("docs/*.md @writers\n/src/**/test_*.py @qa\n")
        self.assertEqual(effective_owners(rules, "docs/a.md"), ("@writers",))
        self.assertEqual(effective_owners(rules, "docs/sub/a.md"), ())
        self.assertEqual(effective_owners(rules, "src/a/b/test_x.py"), ("@qa",))

    def test_comments_are_ignored(self) -> None:
        rules = parse_codeowners("# owners\n\n*.py @python # inline note\n")
        self.assertEqual(len(rules), 1)
        self.assertEqual(effective_owners(rules, "a.py"), ("@python",))

    def test_rule_with_invalid_owner_is_skipped(self) -> None:
        rules = parse_codeowners("*.py @python\n*.py not-a-handle\n")
        self.assertEqual(effective_owners(rules, "a.py"), ("@python",))


class TestAuditCoverage(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        report = audit_coverage(
            "/src/ @core\n/src/vendor/\n",
            ["src/a.py", "src/vendor/lib.py", "README.md", "src/b.py"],
        )
        self.assertEqual(report.unowned, ("README.md", "src/vendor/lib.py"))
        self.assertEqual(report.owners["src/a.py"], ("@core",))
        self.assertEqual(report.coverage_percent, 50.0)

    def test_shadowed_dead_rule(self) -> None:
        report = audit_coverage(
            "/src/*.py @old\n/src/ @core\n",
            ["src/a.py", "src/b.py"],
        )
        self.assertEqual(report.dead_rules, (DeadRule(1, "/src/*.py", "shadowed", (2,)),))

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_coverage("* @all\n/src/ @core\n", ["src/a.py", "README.md"])
        self.assertEqual(report.dead_rules, ())

    def test_unmatched_dead_rule(self) -> None:
        report = audit_coverage("* @all\n/legacy/ @old\n", ["a.py"])
        self.assertEqual(report.dead_rules, (DeadRule(2, "/legacy/", "unmatched"),))

    def test_invalid_owner_handles(self) -> None:
        report = audit_coverage("* @all bad@ @-nope\n*.py @python\n", ["a.py", "b.txt"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(1, "*", "bad@"), InvalidOwner(1, "*", "@-nope")),
        )
        self.assertEqual(report.unowned, ("b.txt",))
        self.assertEqual(report.dead_rules, ())

    def test_owner_counts_are_deterministic(self) -> None:
        content = "* @zed\n/src/ @core @org/team\n/docs/ @core\n"
        paths = ["docs/a.md", "src/b.py", "src/c.py", "x.txt", "src/b.py"]
        report = audit_coverage(content, paths)
        self.assertEqual(
            report.owner_counts,
            (("@core", 3), ("@org/team", 2), ("@zed", 1)),
        )
        self.assertEqual(report.total, 4)
        self.assertEqual(list(report.owners), sorted(set(paths)))
        self.assertEqual(report, audit_coverage(content, reversed(paths)))

    def test_coverage_is_rounded_and_full_for_empty_repo(self) -> None:
        report = audit_coverage("*.py @python\n", ["a.py", "b.txt", "c.txt"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(audit_coverage("", []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
