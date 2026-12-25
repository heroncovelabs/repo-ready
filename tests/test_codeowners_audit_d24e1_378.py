import unittest

from repo_ready.codeowners_audit_d24e1_378 import (
    audit_repo_owners,
    coverage_percent,
    owner_file_counts,
)

CONTENT = (
    "# default owners\n"
    "* @org/everyone\n"
    "*.py @py-team\n"
    "/src/ @src-team\n"
    "docs/ @docs-team\n"
    "/src/**/gen_*.py @gen-team\n"
    "*.md\n"
    "bad.txt not-an-owner\n"
)


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        audit = audit_repo_owners(CONTENT, ["app/main.py"])
        self.assertEqual(audit.owned, ("app/main.py",))
        self.assertEqual(owner_file_counts(audit), {"@py-team": 1})

    def test_later_rule_overrides_earlier_directory_rule(self) -> None:
        audit = audit_repo_owners(CONTENT, ["src/gen_x.py"])
        self.assertEqual(owner_file_counts(audit), {"@gen-team": 1})


class TestAnchoring(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        audit = audit_repo_owners("*.py @py\n", ["a/b/c/x.py"])
        self.assertEqual(audit.owned, ("a/b/c/x.py",))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        audit = audit_repo_owners("/build @ops\n", ["build/out.txt", "pkg/build/out.txt"])
        self.assertEqual(audit.owned, ("build/out.txt",))
        self.assertEqual(audit.unowned, ("pkg/build/out.txt",))

    def test_pattern_with_inner_slash_is_anchored(self) -> None:
        audit = audit_repo_owners("src/app @ops\n", ["src/app/x.py", "other/src/app/x.py"])
        self.assertEqual(audit.owned, ("src/app/x.py",))
        self.assertEqual(audit.unowned, ("other/src/app/x.py",))

    def test_directory_rule_owns_everything_beneath(self) -> None:
        audit = audit_repo_owners("docs/ @docs\n", ["docs/a/b.md", "docs"])
        self.assertIn("docs/a/b.md", audit.owned)


class TestDeadRules(unittest.TestCase):
    def test_fully_shadowed_rule_is_reported(self) -> None:
        content = "*.py @first\n*.py @second\n"
        audit = audit_repo_owners(content, ["x.py"])
        kinds = [(issue.line, issue.kind) for issue in audit.issues]
        self.assertEqual(kinds, [(1, "shadowed")])

    def test_rule_matching_nothing_is_not_reported_as_shadowed(self) -> None:
        audit = audit_repo_owners("*.rs @rust\n", ["x.py"])
        self.assertEqual(audit.issues, ())

    def test_invalid_owner_is_reported_and_rule_skipped(self) -> None:
        audit = audit_repo_owners("*.py @good\n*.py bad-owner\n", ["x.py"])
        kinds = [(issue.line, issue.kind) for issue in audit.issues]
        self.assertEqual(kinds, [(2, "invalid-owner")])
        self.assertEqual(owner_file_counts(audit), {"@good": 1})


class TestUnowned(unittest.TestCase):
    def test_unmatched_paths_are_unowned(self) -> None:
        audit = audit_repo_owners("/src/ @src\n", ["src/a.py", "README.md"])
        self.assertEqual(audit.owned, ("src/a.py",))
        self.assertEqual(audit.unowned, ("README.md",))

    def test_pattern_without_owners_leaves_files_unowned(self) -> None:
        audit = audit_repo_owners("*.md\n", ["README.md"])
        self.assertEqual(audit.unowned, ("README.md",))
        self.assertEqual(owner_file_counts(audit), {})

    def test_empty_file_list(self) -> None:
        audit = audit_repo_owners("* @all\n", [])
        self.assertEqual(audit.owned, ())
        self.assertEqual(audit.unowned, ())
        self.assertEqual(coverage_percent(audit), 100.0)


class TestCounts(unittest.TestCase):
    def test_counts_are_sorted_and_multi_owner_files_count_per_owner(self) -> None:
        content = "*.py @zeta @alpha\n*.md @alpha\n"
        audit = audit_repo_owners(content, ["a.py", "b.py", "c.md", "d.txt"])
        self.assertEqual(owner_file_counts(audit), {"@alpha": 3, "@zeta": 2})
        self.assertEqual(list(owner_file_counts(audit)), ["@alpha", "@zeta"])

    def test_duplicate_and_unsorted_input_is_deterministic(self) -> None:
        content = "* @a\n"
        first = audit_repo_owners(content, ["b.txt", "a.txt", "b.txt"])
        second = audit_repo_owners(content, ["a.txt", "b.txt"])
        self.assertEqual(first.owned, second.owned)
        self.assertEqual(owner_file_counts(first), {"@a": 2})

    def test_coverage_percentage_rounded(self) -> None:
        audit = audit_repo_owners("/a @o\n", ["a", "b", "c"])
        self.assertEqual(coverage_percent(audit), 33.33)

    def test_full_coverage_is_hundred(self) -> None:
        audit = audit_repo_owners("* @o\n", ["a", "b"])
        self.assertEqual(coverage_percent(audit), 100.0)

    def test_no_owners_is_zero_percent(self) -> None:
        audit = audit_repo_owners("", ["a", "b"])
        self.assertEqual(coverage_percent(audit), 0.0)
        self.assertEqual(owner_file_counts(audit), {})


if __name__ == "__main__":
    unittest.main()
