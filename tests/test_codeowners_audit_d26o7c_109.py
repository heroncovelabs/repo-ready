import unittest

from repo_ready.codeowners_audit_d26o7c_109 import (
    audit_codeowners,
    coverage_percent,
    owner_file_counts,
    parse_codeowners,
    resolve_owners,
)

CONTENT = """\
# global owner
*            @everyone
/docs/       @docs-team
*.md         @writers
src/         @src-team   # trailing comment
src/*.py     @py-owner
docs/guide.md @guide-owner
bad/         not-an-owner
"""

FILES = [
    "README.md",
    "setup.py",
    "docs/index.rst",
    "docs/guide.md",
    "src/app.py",
    "src/lib/util.txt",
    "bad/thing.bin",
    "unowned/only/nothing.dat",
]


class ParseTests(unittest.TestCase):
    def test_comments_and_blank_lines_skipped(self) -> None:
        rules = parse_codeowners("# c\n\n   \n*  @a\n")
        self.assertEqual([(r.line, r.pattern) for r in rules], [(4, "*")])

    def test_trailing_comment_ends_owner_list(self) -> None:
        rules = parse_codeowners("src/ @a # note @b\n")
        self.assertEqual(rules[0].owners, ("@a",))

    def test_pattern_without_owners_is_kept(self) -> None:
        rules = parse_codeowners("docs/\n")
        self.assertEqual(rules[0].owners, ())

    def test_invalid_owner_listed(self) -> None:
        rule = parse_codeowners("x @ok not-valid\n")[0]
        self.assertEqual(rule.invalid_owners, ("not-valid",))


class PrecedenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rules = parse_codeowners(CONTENT)

    def test_last_match_wins(self) -> None:
        # "*" matches everything, but "*.md" comes later and wins for md files.
        self.assertEqual(resolve_owners(self.rules, "README.md"), ("@writers",))

    def test_later_specific_rule_overrides_earlier_directory_rule(self) -> None:
        self.assertEqual(resolve_owners(self.rules, "src/app.py"), ("@py-owner",))
        self.assertEqual(resolve_owners(self.rules, "src/lib/util.txt"), ("@src-team",))

    def test_fallback_to_earlier_rule_when_later_does_not_match(self) -> None:
        self.assertEqual(resolve_owners(self.rules, "setup.py"), ("@everyone",))

    def test_empty_owner_rule_makes_path_unowned(self) -> None:
        rules = parse_codeowners("* @a\ndocs/\n")
        self.assertEqual(resolve_owners(rules, "docs/x.txt"), ())
        self.assertEqual(resolve_owners(rules, "other.txt"), ("@a",))

    def test_invalid_rule_is_skipped_when_resolving(self) -> None:
        rules = parse_codeowners("* @a\nbad/ not-an-owner\n")
        self.assertEqual(resolve_owners(rules, "bad/thing.bin"), ("@a",))

    def test_no_rules_means_unowned(self) -> None:
        self.assertEqual(resolve_owners((), "a.txt"), ())


class AnchoringTests(unittest.TestCase):
    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        rules = parse_codeowners("*.md @w\n")
        self.assertEqual(resolve_owners(rules, "a/b/c.md"), ("@w",))

    def test_slash_in_pattern_anchors_to_root(self) -> None:
        rules = parse_codeowners("docs/*.md @w\n")
        self.assertEqual(resolve_owners(rules, "docs/a.md"), ("@w",))
        self.assertEqual(resolve_owners(rules, "x/docs/a.md"), ())

    def test_leading_slash_anchors_to_root(self) -> None:
        rules = parse_codeowners("/build @b\n")
        self.assertEqual(resolve_owners(rules, "build/out.bin"), ("@b",))
        self.assertEqual(resolve_owners(rules, "pkg/build/out.bin"), ())

    def test_directory_rule_covers_descendants(self) -> None:
        rules = parse_codeowners("src/ @s\n")
        self.assertEqual(resolve_owners(rules, "src/a/b.py"), ("@s",))

    def test_single_star_directory_only_direct_children(self) -> None:
        rules = parse_codeowners("docs/* @d\n")
        self.assertEqual(resolve_owners(rules, "docs/a.rst"), ("@d",))
        self.assertEqual(resolve_owners(rules, "docs/deep/a.rst"), ())

    def test_double_star_spans_directories(self) -> None:
        rules = parse_codeowners("**/logs/** @l\n")
        self.assertEqual(resolve_owners(rules, "a/b/logs/x/y.txt"), ("@l",))


class AuditTests(unittest.TestCase):
    def setUp(self) -> None:
        self.audit = audit_codeowners(CONTENT, FILES)

    def test_unowned_files_reported(self) -> None:
        # The catch-all "*" in CONTENT owns everything, so use a narrow file.
        audit = audit_codeowners("src/ @s\n", FILES)
        self.assertIn("README.md", audit.unowned)
        self.assertEqual(audit.owned, ("src/app.py", "src/lib/util.txt"))
        self.assertEqual(self.audit.unowned, ())

    def test_no_rules_all_unowned(self) -> None:
        audit = audit_codeowners("", ["a.txt"])
        self.assertEqual(audit.unowned, ("a.txt",))
        self.assertEqual(audit.coverage, 0)

    def test_invalid_owner_reported_with_line(self) -> None:
        kinds = [(i.line, i.kind) for i in self.audit.issues]
        self.assertIn((8, "invalid-owner"), kinds)

    def test_shadowed_dead_rule_reported(self) -> None:
        # Line 1 ("*") and line 2 ("README.md") only match README.md, which is
        # always won by the later line 3, so both are dead.
        audit = audit_codeowners("* @a\nREADME.md @b\n*.md @c\n", ["README.md"])
        self.assertEqual(
            [(i.line, i.kind) for i in audit.issues], [(1, "shadowed"), (2, "shadowed")]
        )

    def test_rule_with_no_matching_files_is_not_dead(self) -> None:
        audit = audit_codeowners("ghost/ @g\n", ["a.txt"])
        self.assertEqual(audit.issues, ())

    def test_duplicate_paths_counted_once(self) -> None:
        audit = audit_codeowners("* @a\n", ["a.txt", "a.txt", "./a.txt"])
        self.assertEqual(audit.total, 1)


class CountsAndCoverageTests(unittest.TestCase):
    def test_owner_file_counts_sorted_and_deterministic(self) -> None:
        rules = parse_codeowners(CONTENT)
        audit = audit_codeowners(CONTENT, FILES)
        counts = owner_file_counts(rules, audit.owned)
        self.assertEqual(list(counts), sorted(counts))
        self.assertEqual(counts["@src-team"], 1)
        self.assertEqual(counts["@writers"], 1)
        self.assertEqual(sum(counts.values()), len(audit.owned))

    def test_multiple_owners_count_each(self) -> None:
        rules = parse_codeowners("* @a @b\n")
        self.assertEqual(owner_file_counts(rules, ["x", "y"]), {"@a": 2, "@b": 2})

    def test_unowned_paths_ignored_in_counts(self) -> None:
        rules = parse_codeowners("docs/\n")
        self.assertEqual(owner_file_counts(rules, ["docs/a"]), {})

    def test_empty_input_counts(self) -> None:
        self.assertEqual(owner_file_counts((), []), {})

    def test_coverage_percent_rounded(self) -> None:
        audit = audit_codeowners("a.txt @a\n", ["a.txt", "b.txt", "c.txt"])
        self.assertEqual(coverage_percent(audit), 33.33)

    def test_coverage_full_and_empty(self) -> None:
        self.assertEqual(coverage_percent(audit_codeowners("* @a\n", ["x"])), 100.0)
        self.assertEqual(coverage_percent(audit_codeowners("", [])), 100.0)
        self.assertEqual(coverage_percent(audit_codeowners("", ["x"])), 0.0)


if __name__ == "__main__":
    unittest.main()
