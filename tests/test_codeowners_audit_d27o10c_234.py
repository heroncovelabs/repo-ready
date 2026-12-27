import unittest

from repo_ready.codeowners_audit_d27o10c_234 import (
    audit_codeowners,
    audit_coverage,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParseComments(unittest.TestCase):
    def test_inline_hash_comment_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(len(rules), 1)
        self.assertEqual(rules[0].owners, ("@js-owner",))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_inline_comment_produces_no_invalid_owner_issue(self) -> None:
        audit = audit_codeowners("*.js @js-owner #not an owner, really\n", ["a.js"])
        self.assertEqual(audit.issues, ())
        self.assertEqual(audit.owned, ("a.js",))

    def test_hash_directly_after_owner_starts_comment(self) -> None:
        self.assertEqual(owners_of("*.js @js #x @bad\n", "a.js"), ("@js",))

    def test_hash_only_comment_after_pattern_gives_no_owners(self) -> None:
        rules = parse_codeowners("*.js #no owner here\n")
        self.assertEqual(rules[0].owners, ())
        self.assertEqual(owners_of("*.js #no owner here\n", "a.js"), ())


class TestPrecedenceOrder(unittest.TestCase):
    def test_later_rule_overrides_earlier_rule(self) -> None:
        content = "* @default\n*.js @js\n"
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))

    def test_order_is_reversed_changes_winner(self) -> None:
        content = "*.js @js\n* @default\n"
        self.assertEqual(owners_of(content, "lib/app.js"), ("@default",))

    def test_most_specific_later_rule_wins_over_all_earlier(self) -> None:
        content = "* @a\n/web/ @b\n/web/app.js @c\n"
        self.assertEqual(owners_of(content, "web/app.js"), ("@c",))
        self.assertEqual(owners_of(content, "web/other.js"), ("@b",))

    def test_empty_owner_rule_wins_and_leaves_path_unowned(self) -> None:
        audit = audit_codeowners("* @default\n/vendor/\n", ["vendor/x.c", "src/a.c"])
        self.assertEqual(audit.unowned, ("vendor/x.c",))
        self.assertEqual(audit.owned, ("src/a.c",))


class TestAnchoredVsUnanchored(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("docs/ @docs\n", "a/b/docs/x.md"), ("@docs",))

    def test_anchored_name_matches_only_at_root(self) -> None:
        self.assertEqual(owners_of("/docs/ @docs\n", "a/docs/x.md"), ())
        self.assertEqual(owners_of("/docs/ @docs\n", "docs/x.md"), ("@docs",))

    def test_inner_slash_pattern_is_anchored(self) -> None:
        self.assertEqual(owners_of("build/logs @l\n", "x/build/logs/a"), ())
        self.assertEqual(owners_of("build/logs @l\n", "build/logs/a"), ("@l",))

    def test_unanchored_file_glob_matches_any_depth(self) -> None:
        self.assertEqual(owners_of("*.md @docs\n", "a/b/readme.md"), ("@docs",))


class TestDeadRules(unittest.TestCase):
    def test_fully_overridden_rule_is_reported_shadowed(self) -> None:
        audit = audit_codeowners("*.py @py\n* @all\n", ["a.py"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(1, "shadowed")])

    def test_rule_matching_no_tracked_path_is_not_reported(self) -> None:
        audit = audit_codeowners("*.go @go\n", ["a.py"])
        self.assertEqual(audit.issues, ())

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        audit = audit_codeowners("/src/ @src\n/src/gen/ @gen\n", ["src/a.py", "src/gen/b.py"])
        self.assertEqual(audit.issues, ())

    def test_invalid_owner_rule_is_reported_not_shadowed(self) -> None:
        audit = audit_codeowners("*.py nobody\n", ["a.py"])
        self.assertEqual([i.kind for i in audit.issues], ["invalid-owner"])


class TestUnownedFiles(unittest.TestCase):
    def test_no_matching_rule_leaves_file_unowned(self) -> None:
        report = audit_coverage("*.py @py\n", ["a.py", "README.md"])
        self.assertEqual(report.unowned, ("README.md",))

    def test_invalid_owner_only_rule_leaves_file_unowned(self) -> None:
        report = audit_coverage("* nobody\n", ["a"])
        self.assertEqual(report.unowned, ("a",))
        self.assertEqual(report.owned, 0)

    def test_paths_are_deduplicated_and_sorted(self) -> None:
        report = audit_coverage("", ["b", "a", "./b", "a"])
        self.assertEqual(report.unowned, ("a", "b"))
        self.assertEqual(report.total, 2)


class TestOwnerCountsAndCoverage(unittest.TestCase):
    def test_per_owner_counts_are_sorted_and_deterministic(self) -> None:
        content = "* @zed\n*.py @alpha @zed\n"
        paths = ["b.txt", "a.py", "c.py"]
        first = audit_coverage(content, paths)
        second = audit_coverage(content, list(reversed(paths)))
        self.assertEqual(first.owner_counts, (("@alpha", 2), ("@zed", 3)))
        self.assertEqual(first, second)

    def test_owner_listed_twice_on_one_line_counts_once(self) -> None:
        report = audit_coverage("* @a @a\n", ["x"])
        self.assertEqual(report.owner_counts, (("@a", 1),))

    def test_coverage_percent_rounds_to_two_decimals(self) -> None:
        report = audit_coverage("/src/ @src\n", ["src/a", "src/b", "c"])
        self.assertEqual(report.owned, 2)
        self.assertEqual(report.total, 3)
        self.assertEqual(report.coverage_percent, 66.67)

    def test_coverage_percent_full_and_empty(self) -> None:
        self.assertEqual(audit_coverage("* @a\n", ["x", "y"]).coverage_percent, 100.0)
        self.assertEqual(audit_coverage("", []).coverage_percent, 100.0)

    def test_coverage_percent_zero_when_nothing_owned(self) -> None:
        self.assertEqual(audit_coverage("", ["x"]).coverage_percent, 0.0)

    def test_report_carries_issues(self) -> None:
        report = audit_coverage("*.py nobody\n", ["a.py"])
        self.assertEqual([i.kind for i in report.issues], ["invalid-owner"])


class TestInvalidOwnerHandles(unittest.TestCase):
    def test_bare_name_is_invalid(self) -> None:
        self.assertFalse(is_valid_owner("octocat"))

    def test_valid_handles_accepted(self) -> None:
        for token in ("@octocat", "@org/team", "dev@example.com"):
            self.assertTrue(is_valid_owner(token), token)

    def test_invalid_handle_reported_with_line(self) -> None:
        audit = audit_codeowners("* @ok\n*.md @docs bad\n", ["a.md"])
        self.assertEqual([(i.line, i.kind) for i in audit.issues], [(2, "invalid-owner")])


if __name__ == "__main__":
    unittest.main()
