import unittest

from repo_ready.codeowners_audit_d26o7a_033 import (
    coverage_percent,
    owner_file_counts,
    summarize_ownership,
)
from repo_ready.codeowners import audit_codeowners, parse_codeowners, resolve_owners


class PrecedenceTests(unittest.TestCase):
    def test_last_matching_rule_wins(self):
        rules = parse_codeowners("* @a\nsrc/ @b\nsrc/x.py @c\n")
        self.assertEqual(resolve_owners(rules, "src/x.py"), ("@c",))
        self.assertEqual(resolve_owners(rules, "src/y.py"), ("@b",))
        self.assertEqual(resolve_owners(rules, "README.md"), ("@a",))

    def test_comments_and_blank_lines_are_ignored(self):
        rules = parse_codeowners("# header\n\n*.py @a # trailing\n")
        self.assertEqual(len(rules), 1)
        self.assertEqual(rules[0].owners, ("@a",))
        self.assertEqual(rules[0].line, 3)


class AnchoringTests(unittest.TestCase):
    def test_anchored_pattern_only_matches_root(self):
        rules = parse_codeowners("/build @a\n")
        self.assertEqual(resolve_owners(rules, "build/out.txt"), ("@a",))
        self.assertEqual(resolve_owners(rules, "lib/build/out.txt"), ())

    def test_unanchored_pattern_matches_at_any_depth(self):
        rules = parse_codeowners("build @a\n")
        self.assertEqual(resolve_owners(rules, "build/out.txt"), ("@a",))
        self.assertEqual(resolve_owners(rules, "lib/build/out.txt"), ("@a",))

    def test_directory_prefix_owns_contents_but_not_similar_names(self):
        rules = parse_codeowners("docs/ @d\n")
        self.assertEqual(resolve_owners(rules, "docs/a/b.md"), ("@d",))
        self.assertEqual(resolve_owners(rules, "docs.md"), ())

    def test_glob_does_not_cross_directories(self):
        rules = parse_codeowners("docs/* @d\n")
        self.assertEqual(resolve_owners(rules, "docs/a.md"), ("@d",))
        self.assertEqual(resolve_owners(rules, "docs/x/a.md"), ())


class DeadRuleTests(unittest.TestCase):
    def test_fully_overridden_rule_is_reported_as_shadowed(self):
        audit = audit_codeowners("*.py @a\nfoo.py @b\n", ["foo.py"])
        shadowed = [i for i in audit.issues if i.kind == "shadowed"]
        self.assertEqual([i.line for i in shadowed], [1])

    def test_rule_with_a_surviving_match_is_not_shadowed(self):
        audit = audit_codeowners("*.py @a\nfoo.py @b\n", ["foo.py", "bar.py"])
        self.assertEqual([i for i in audit.issues if i.kind == "shadowed"], [])

    def test_invalid_owner_is_reported_and_rule_skipped(self):
        audit = audit_codeowners("* @a\n*.py not-valid\n", ["a.py"])
        kinds = [(i.line, i.kind) for i in audit.issues]
        self.assertEqual(kinds, [(2, "invalid-owner")])
        self.assertEqual(audit.owned, ("a.py",))
        self.assertEqual(resolve_owners(parse_codeowners("* @a\n*.py not-valid\n"), "a.py"), ("@a",))


class UnownedTests(unittest.TestCase):
    def test_paths_without_a_rule_are_unowned(self):
        summary = summarize_ownership("docs/ @d\n", ["src/a.py", "docs/x.md"])
        self.assertEqual(summary.unowned, ("src/a.py",))
        self.assertEqual(summary.audit.owned, ("docs/x.md",))
        self.assertEqual(summary.coverage_percent, 50.0)

    def test_rule_without_owners_leaves_paths_unowned(self):
        summary = summarize_ownership("* @a\nsrc/\n", ["src/a.py", "README"])
        self.assertEqual(summary.unowned, ("src/a.py",))
        self.assertEqual(summary.audit.owned, ("README",))

    def test_empty_file_list_is_fully_covered(self):
        summary = summarize_ownership("* @a\n", [])
        self.assertEqual(summary.coverage_percent, 100.0)
        self.assertEqual(summary.owner_counts, ())

    def test_no_rules_means_nothing_is_covered(self):
        summary = summarize_ownership("", ["a.py", "b.py"])
        self.assertEqual(summary.unowned, ("a.py", "b.py"))
        self.assertEqual(summary.coverage_percent, 0.0)


class CountsAndCoverageTests(unittest.TestCase):
    CONTENT = "* @a\nsrc/ @b @a\n"

    def test_per_owner_counts_are_sorted_and_attributed_to_all_owners(self):
        counts = owner_file_counts(self.CONTENT, ["README", "src/x", "src/y", "lib/z"])
        self.assertEqual(counts, {"@a": 4, "@b": 2})
        self.assertEqual(list(counts), ["@a", "@b"])

    def test_duplicates_and_input_order_do_not_change_result(self):
        first = summarize_ownership(self.CONTENT, ["src/x", "README", "src/x"])
        second = summarize_ownership(self.CONTENT, ["README", "src/x"])
        self.assertEqual(first, second)
        self.assertEqual(first.owner_counts, (("@a", 2), ("@b", 1)))

    def test_coverage_percent_is_rounded_to_two_decimals(self):
        summary = summarize_ownership("src/ @s\n", ["src/a", "b", "c"])
        self.assertEqual(summary.coverage_percent, 33.33)
        self.assertEqual(coverage_percent(summary.audit), 33.33)

    def test_summary_exposes_issues(self):
        summary = summarize_ownership("* @a\n*.py bad\n", ["a.py"])
        self.assertEqual([i.kind for i in summary.issues], ["invalid-owner"])

    def test_absolute_path_is_rejected(self):
        with self.assertRaises(ValueError):
            summarize_ownership("* @a\n", ["/etc/passwd"])
        with self.assertRaises(ValueError):
            owner_file_counts("* @a\n", ["../outside"])


if __name__ == "__main__":
    unittest.main()
