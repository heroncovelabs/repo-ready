import unittest

from repo_ready.codeowners_audit_d24e1_215 import (
    audit_codeowners,
    coverage_percent,
    owner_file_counts,
    parse_codeowners,
    resolve_owners,
)

CONTENT = """\
# comment line
* @global

docs/ @docs-team
*.md @writers
/src/app/ @app
src/app/secret.py @security  # trailing comment
"""


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines_and_keeps_line_numbers(self) -> None:
        rules = parse_codeowners(CONTENT)
        self.assertEqual([r.line for r in rules], [2, 4, 5, 6, 7])
        self.assertEqual(rules[-1].pattern, "src/app/secret.py")
        self.assertEqual(rules[-1].owners, ("@security",))

    def test_empty_content_has_no_rules(self) -> None:
        self.assertEqual(parse_codeowners(""), ())
        self.assertEqual(parse_codeowners("\n# only comments\n"), ())

    def test_pattern_without_owners_is_kept(self) -> None:
        rules = parse_codeowners("/build/\n")
        self.assertEqual(rules[0].owners, ())


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        rules = parse_codeowners(CONTENT)
        self.assertEqual(resolve_owners(rules, "src/app/secret.py"), ("@security",))
        self.assertEqual(resolve_owners(rules, "src/app/main.py"), ("@app",))
        self.assertEqual(resolve_owners(rules, "README.md"), ("@writers",))

    def test_later_catch_all_overrides_earlier_specific_rule(self) -> None:
        rules = parse_codeowners("docs/ @docs\n* @everyone\n")
        self.assertEqual(resolve_owners(rules, "docs/a.txt"), ("@everyone",))

    def test_empty_owner_rule_makes_path_unowned(self) -> None:
        rules = parse_codeowners("* @team\n/vendor/\n")
        self.assertEqual(resolve_owners(rules, "vendor/lib.c"), ())
        self.assertEqual(resolve_owners(rules, "other.c"), ("@team",))

    def test_invalid_owner_rule_is_ignored_when_resolving(self) -> None:
        rules = parse_codeowners("* @team\n/src/ @not_valid!\n")
        self.assertEqual(resolve_owners(rules, "src/a.py"), ("@team",))


class TestAnchoring(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        rules = parse_codeowners("*.log @ops\n")
        self.assertEqual(resolve_owners(rules, "a.log"), ("@ops",))
        self.assertEqual(resolve_owners(rules, "x/y/z.log"), ("@ops",))

    def test_leading_slash_anchors_to_root(self) -> None:
        rules = parse_codeowners("/build.log @ops\n")
        self.assertEqual(resolve_owners(rules, "build.log"), ("@ops",))
        self.assertEqual(resolve_owners(rules, "sub/build.log"), ())

    def test_inner_slash_anchors_pattern(self) -> None:
        rules = parse_codeowners("src/*.py @py\n")
        self.assertEqual(resolve_owners(rules, "src/a.py"), ("@py",))
        self.assertEqual(resolve_owners(rules, "other/src/a.py"), ())

    def test_directory_prefix_owns_everything_beneath(self) -> None:
        rules = parse_codeowners("/lib/ @lib\n")
        self.assertEqual(resolve_owners(rules, "lib/deep/x.py"), ("@lib",))
        self.assertEqual(resolve_owners(rules, "lib"), ())

    def test_single_star_directory_matches_direct_children_only(self) -> None:
        rules = parse_codeowners("docs/* @docs\n")
        self.assertEqual(resolve_owners(rules, "docs/a.md"), ("@docs",))
        self.assertEqual(resolve_owners(rules, "docs/sub/a.md"), ())

    def test_double_star_spans_directories(self) -> None:
        rules = parse_codeowners("**/logs/ @ops\n")
        self.assertEqual(resolve_owners(rules, "a/b/logs/x.txt"), ("@ops",))
        self.assertEqual(resolve_owners(rules, "logs/x.txt"), ("@ops",))

    def test_question_mark_does_not_cross_slash(self) -> None:
        rules = parse_codeowners("a?c @q\n")
        self.assertEqual(resolve_owners(rules, "abc"), ("@q",))
        self.assertEqual(resolve_owners(rules, "a/c"), ())


class TestDeadRulesAndInvalidOwners(unittest.TestCase):
    def test_fully_shadowed_rule_is_reported(self) -> None:
        audit = audit_codeowners(
            "docs/ @docs\n* @everyone\n", ["docs/a.md", "docs/b.md"]
        )
        shadowed = [i for i in audit.issues if i.kind == "shadowed"]
        self.assertEqual([i.line for i in shadowed], [1])
        self.assertIn("docs/", shadowed[0].message)

    def test_partially_shadowed_rule_is_not_reported(self) -> None:
        audit = audit_codeowners("docs/ @docs\n/docs/a.md @a\n", ["docs/a.md", "docs/b.md"])
        self.assertEqual([i for i in audit.issues if i.kind == "shadowed"], [])

    def test_rule_with_no_matching_paths_is_not_reported_as_shadowed(self) -> None:
        audit = audit_codeowners("/nothing/ @x\n", ["a.py"])
        self.assertEqual(audit.issues, ())

    def test_invalid_owner_handle_is_reported(self) -> None:
        audit = audit_codeowners("* @good @bad_name! user@example.com\n", ["a.py"])
        invalid = [i for i in audit.issues if i.kind == "invalid-owner"]
        self.assertEqual([i.line for i in invalid], [1])
        self.assertIn("@bad_name!", invalid[0].message)
        self.assertNotIn("user@example.com", invalid[0].message)

    def test_valid_handles_are_accepted(self) -> None:
        audit = audit_codeowners("* @octocat @org/team-a dev@example.com\n", ["a.py"])
        self.assertEqual(audit.issues, ())


class TestUnownedAndCounts(unittest.TestCase):
    def test_unowned_files_are_listed(self) -> None:
        audit = audit_codeowners("/src/ @dev\n", ["src/a.py", "README.md", "src/a.py"])
        self.assertEqual(audit.owned, ("src/a.py",))
        self.assertEqual(audit.unowned, ("README.md",))

    def test_paths_are_sorted_and_deduplicated(self) -> None:
        audit = audit_codeowners("* @dev\n", ["b.py", "a.py", "b.py"])
        self.assertEqual(audit.owned, ("a.py", "b.py"))
        self.assertEqual(audit.total, 2)

    def test_per_owner_counts_are_deterministic(self) -> None:
        content = "* @zed\n/src/ @amy @bob\n/src/x.py @amy\n"
        paths = ["src/a.py", "src/x.py", "README.md", "docs/z.md"]
        counts = owner_file_counts(content, paths)
        self.assertEqual(list(counts), ["@amy", "@bob", "@zed"])
        self.assertEqual(counts, {"@amy": 2, "@bob": 1, "@zed": 2})
        self.assertEqual(owner_file_counts(content, reversed(paths)), counts)

    def test_per_owner_counts_skip_unowned_files(self) -> None:
        counts = owner_file_counts("/src/ @dev\n", ["src/a.py", "README.md"])
        self.assertEqual(counts, {"@dev": 1})

    def test_per_owner_counts_empty(self) -> None:
        self.assertEqual(owner_file_counts("", []), {})
        self.assertEqual(owner_file_counts("* @dev\n", []), {})

    def test_coverage_percent(self) -> None:
        audit = audit_codeowners("/src/ @dev\n", ["src/a.py", "README.md", "x.md", "y.md"])
        self.assertEqual(coverage_percent(audit), 25.0)

    def test_coverage_percent_rounds_to_two_places(self) -> None:
        audit = audit_codeowners("/a @dev\n", ["a", "b", "c"])
        self.assertEqual(coverage_percent(audit), 33.33)

    def test_coverage_percent_is_100_without_paths(self) -> None:
        audit = audit_codeowners("* @dev\n", [])
        self.assertEqual(coverage_percent(audit), 100.0)


if __name__ == "__main__":
    unittest.main()
