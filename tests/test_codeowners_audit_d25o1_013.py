import unittest

from repo_ready.codeowners import parse_codeowners
from repo_ready.codeowners_audit_d25o1_013 import (
    DeadRule,
    InvalidOwner,
    audit_coverage,
    effective_rule,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return audit_coverage(content, [path]).owners[path]


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @default\n*.py @python\n/src/ @src-team\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "tools/run.py"), ("@python",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@src-team",))

    def test_order_reversal_changes_owner(self) -> None:
        content = "/src/ @src-team\n*.py @python\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@python",))

    def test_rule_with_invalid_owner_is_skipped(self) -> None:
        rules = parse_codeowners("* @default\n*.py @python bad!owner\n")
        self.assertEqual(effective_rule(rules, "app.py").line, 1)

    def test_comments_are_ignored(self) -> None:
        content = "# owners\n*.md @docs  # trailing note\n"
        self.assertEqual(owners_of(content, "guide.md"), ("@docs",))


class TestPatterns(unittest.TestCase):
    def test_anchored_pattern_only_matches_from_root(self) -> None:
        content = "/build/ @infra\n"
        self.assertEqual(owners_of(content, "build/out.bin"), ("@infra",))
        self.assertEqual(owners_of(content, "pkg/build/out.bin"), ())

    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        content = "build/ @infra\n"
        self.assertEqual(owners_of(content, "build/out.bin"), ("@infra",))
        self.assertEqual(owners_of(content, "pkg/build/out.bin"), ("@infra",))

    def test_pattern_with_inner_slash_is_anchored(self) -> None:
        content = "docs/api @writers\n"
        self.assertEqual(owners_of(content, "docs/api/index.md"), ("@writers",))
        self.assertEqual(owners_of(content, "site/docs/api/index.md"), ())

    def test_glob_wildcards(self) -> None:
        content = "docs/* @writers\n/src/**/test_*.py @qa\n"
        self.assertEqual(owners_of(content, "docs/a.md"), ("@writers",))
        self.assertEqual(owners_of(content, "docs/deep/a.md"), ())
        self.assertEqual(owners_of(content, "src/x/y/test_app.py"), ("@qa",))
        self.assertEqual(owners_of(content, "src/x/app.py"), ())


class TestAudit(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        files = ["src/a.py", "src/vendor/lib.py", "README.md"]
        report = audit_coverage("/src/ @dev\n/src/vendor/\n", files)
        self.assertEqual(report.unowned, ("README.md", "src/vendor/lib.py"))
        self.assertEqual(report.coverage_percent, 33.33)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_coverage("* @dev\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.unowned, ())

    def test_shadowed_and_unmatched_dead_rules(self) -> None:
        content = "*.py @python\n* @default\n/docs/ @writers\n"
        report = audit_coverage(content, ["app.py", "lib/util.py"])
        rules = parse_codeowners(content)
        self.assertEqual(
            report.dead_rules,
            (
                DeadRule(rules[0], "shadowed", (2,)),
                DeadRule(rules[2], "unmatched"),
            ),
        )

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_coverage("* @default\n*.py @python\n", ["app.py", "README.md"])
        self.assertEqual(report.dead_rules, ())

    def test_invalid_owner_handles(self) -> None:
        content = "* @ok @-bad\n*.md @org/docs no-at-sign dev@example.com\n"
        report = audit_coverage(content, ["a.md"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(1, "@-bad"), InvalidOwner(2, "no-at-sign")),
        )
        self.assertEqual(report.unowned, ("a.md",))
        self.assertEqual(report.dead_rules, ())

    def test_owner_counts_are_deterministic(self) -> None:
        content = "* @b @a\n*.py @a\n"
        files = ["z.py", "y.txt", "x.py", "y.txt"]
        report = audit_coverage(content, files)
        self.assertEqual(report.owner_counts, {"@a": 3, "@b": 1})
        self.assertEqual(list(report.owner_counts), ["@a", "@b"])
        self.assertEqual(list(report.owners), ["x.py", "y.txt", "z.py"])
        self.assertEqual(report, audit_coverage(content, reversed(files)))


if __name__ == "__main__":
    unittest.main()
