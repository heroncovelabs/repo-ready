import unittest

from repo_ready.codeowners_audit_d25o5_109 import (
    audit_codeowners,
    coverage_percent,
    owner_file_counts,
    parse_codeowners,
    resolve_owners,
)

CONTENT = """\
# owners
* @everyone
*.py @py-team
/src/ @src-team
docs/ @docs-team
/docs/guide.md @guide
"""


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners(CONTENT)
        self.assertEqual(resolve_owners(rules, "README.md"), ("@everyone",))
        self.assertEqual(resolve_owners(rules, "tool.py"), ("@py-team",))
        self.assertEqual(resolve_owners(rules, "src/tool.py"), ("@src-team",))
        self.assertEqual(resolve_owners(rules, "docs/guide.md"), ("@guide",))
        self.assertEqual(resolve_owners(rules, "docs/other.md"), ("@docs-team",))

    def test_later_rule_overrides_earlier_for_same_path(self) -> None:
        content = "*.md @first\n*.md @second\n"
        self.assertEqual(resolve_owners(parse_codeowners(content), "a.md"), ("@second",))

    def test_comments_and_blank_lines_are_ignored(self) -> None:
        rules = parse_codeowners("# only comment\n\n   \n")
        self.assertEqual(rules, ())


class TestAnchoring(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        rules = parse_codeowners("build.log @ops\n")
        self.assertEqual(resolve_owners(rules, "build.log"), ("@ops",))
        self.assertEqual(resolve_owners(rules, "a/b/build.log"), ("@ops",))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        rules = parse_codeowners("/build.log @ops\n")
        self.assertEqual(resolve_owners(rules, "build.log"), ("@ops",))
        self.assertEqual(resolve_owners(rules, "a/build.log"), ())

    def test_pattern_with_inner_slash_is_anchored(self) -> None:
        rules = parse_codeowners("docs/api.md @api\n")
        self.assertEqual(resolve_owners(rules, "docs/api.md"), ("@api",))
        self.assertEqual(resolve_owners(rules, "x/docs/api.md"), ())

    def test_directory_pattern_owns_descendants(self) -> None:
        rules = parse_codeowners("/src/ @src\n")
        self.assertEqual(resolve_owners(rules, "src/a/b.py"), ("@src",))
        self.assertEqual(resolve_owners(rules, "srcx/b.py"), ())

    def test_glob_star_does_not_cross_directories(self) -> None:
        rules = parse_codeowners("/*.py @root-py\n")
        self.assertEqual(resolve_owners(rules, "a.py"), ("@root-py",))
        self.assertEqual(resolve_owners(rules, "pkg/a.py"), ())

    def test_double_star_spans_directories(self) -> None:
        rules = parse_codeowners("**/logs/** @ops\n")
        self.assertEqual(resolve_owners(rules, "logs/x.txt"), ("@ops",))
        self.assertEqual(resolve_owners(rules, "a/b/logs/x.txt"), ("@ops",))


class TestAuditDeadRulesAndUnowned(unittest.TestCase):
    def test_shadowed_rule_is_reported_as_dead(self) -> None:
        content = "*.py @early\n*.py @late\n"
        audit = audit_codeowners(content, ["a.py", "b.py"])
        kinds = [(issue.line, issue.kind) for issue in audit.issues]
        self.assertEqual(kinds, [(1, "shadowed")])

    def test_invalid_owner_is_reported_and_rule_skipped(self) -> None:
        content = "*.py @good\n*.py not-an-owner\n"
        audit = audit_codeowners(content, ["a.py"])
        kinds = [(issue.line, issue.kind) for issue in audit.issues]
        self.assertIn((2, "invalid-owner"), kinds)
        self.assertEqual(resolve_owners(audit.rules, "a.py"), ("@good",))

    def test_unowned_files_are_listed(self) -> None:
        content = "/src/ @src\n"
        audit = audit_codeowners(content, ["src/a.py", "README.md", "README.md"])
        self.assertEqual(audit.owned, ("src/a.py",))
        self.assertEqual(audit.unowned, ("README.md",))
        self.assertFalse(audit.ok)

    def test_pattern_without_owners_leaves_files_unowned(self) -> None:
        content = "/src/ @src\n/src/gen/\n"
        audit = audit_codeowners(content, ["src/gen/x.py", "src/a.py"])
        self.assertEqual(audit.unowned, ("src/gen/x.py",))
        self.assertEqual(audit.owned, ("src/a.py",))


class TestCountsAndCoverage(unittest.TestCase):
    def test_per_owner_counts_are_sorted_and_deterministic(self) -> None:
        files = ["src/b.py", "src/a.py", "README.md", "docs/x.md", "src/a.py"]
        counts = owner_file_counts(CONTENT, files)
        self.assertEqual(
            list(counts.items()),
            [("@docs-team", 1), ("@everyone", 1), ("@src-team", 2)],
        )
        self.assertEqual(list(counts), sorted(counts))

    def test_multi_owner_file_counts_for_each_owner(self) -> None:
        counts = owner_file_counts("*.py @a @b\n", ["x.py"])
        self.assertEqual(counts, {"@a": 1, "@b": 1})

    def test_unowned_files_are_not_counted(self) -> None:
        self.assertEqual(owner_file_counts("/src/ @s\n", ["README.md"]), {})

    def test_coverage_percent(self) -> None:
        audit = audit_codeowners("/src/ @s\n", ["src/a.py", "src/b.py", "c.md", "d.md"])
        self.assertEqual(coverage_percent(audit), 50.0)

    def test_coverage_percent_rounds_to_two_places(self) -> None:
        audit = audit_codeowners("/a @s\n", ["a", "b", "c"])
        self.assertEqual(coverage_percent(audit), 33.33)

    def test_coverage_percent_empty_repository_is_full(self) -> None:
        audit = audit_codeowners("", [])
        self.assertEqual(coverage_percent(audit), 100.0)

    def test_duplicate_paths_counted_once(self) -> None:
        audit = audit_codeowners("* @s\n", ["a.py", "a.py"])
        self.assertEqual(audit.total, 1)
        self.assertEqual(owner_file_counts("* @s\n", ["a.py", "a.py"]), {"@s": 1})


if __name__ == "__main__":
    unittest.main()
