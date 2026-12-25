import unittest

from repo_ready.codeowners_audit_d24e1_290 import (
    audit_codeowners,
    build_coverage_report,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners("# header\n\n*.py @py  # trailing\n")
        self.assertEqual([(r.line, r.pattern, r.owners) for r in rules], [(3, "*.py", ("@py",))])

    def test_pattern_without_owners_is_kept(self) -> None:
        rules = parse_codeowners("docs/\n")
        self.assertEqual(rules[0].owners, ())


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @all\n*.py @py\nsrc/*.py @src\n"
        rules = parse_codeowners(content)
        self.assertEqual(resolve_owners(rules, "src/a.py"), ("@src",))
        self.assertEqual(resolve_owners(rules, "lib/a.py"), ("@py",))
        self.assertEqual(resolve_owners(rules, "README.md"), ("@all",))

    def test_later_empty_owner_rule_unowns_path(self) -> None:
        rules = parse_codeowners("* @all\ndocs/\n")
        self.assertEqual(resolve_owners(rules, "docs/x.md"), ())
        self.assertEqual(resolve_owners(rules, "a.md"), ("@all",))


class TestAnchoring(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        rules = parse_codeowners("config.yml @ops\n")
        self.assertEqual(resolve_owners(rules, "config.yml"), ("@ops",))
        self.assertEqual(resolve_owners(rules, "a/b/config.yml"), ("@ops",))

    def test_slash_anchors_to_root(self) -> None:
        rules = parse_codeowners("/config.yml @ops\n")
        self.assertEqual(resolve_owners(rules, "config.yml"), ("@ops",))
        self.assertEqual(resolve_owners(rules, "a/config.yml"), ())

    def test_middle_slash_anchors_to_root(self) -> None:
        rules = parse_codeowners("src/*.py @src\n")
        self.assertEqual(resolve_owners(rules, "src/a.py"), ("@src",))
        self.assertEqual(resolve_owners(rules, "pkg/src/a.py"), ())

    def test_directory_owns_descendants_but_star_only_direct_children(self) -> None:
        rules = parse_codeowners("docs/ @d\ndocs/* @s\n")
        self.assertEqual(resolve_owners(rules, "docs/a/b.md"), ("@d",))
        self.assertEqual(resolve_owners(rules, "docs/a.md"), ("@s",))

    def test_double_star_spans_directories(self) -> None:
        rules = parse_codeowners("**/logs/ @ops\n")
        self.assertEqual(resolve_owners(rules, "a/b/logs/x.txt"), ("@ops",))

    def test_question_mark_does_not_cross_slash(self) -> None:
        rules = parse_codeowners("/a?c @q\n")
        self.assertEqual(resolve_owners(rules, "abc"), ("@q",))
        self.assertEqual(resolve_owners(rules, "a/c"), ())


class TestDeadRulesAndIssues(unittest.TestCase):
    def test_shadowed_rule_reported(self) -> None:
        audit = audit_codeowners("*.py @a\n*.py @b\n", ["x.py"])
        kinds = [(i.line, i.kind) for i in audit.issues]
        self.assertEqual(kinds, [(1, "shadowed")])

    def test_invalid_owner_reported_and_rule_skipped(self) -> None:
        audit = audit_codeowners("*.py @good\n*.py not-an-owner\n", ["x.py"])
        self.assertIn((2, "invalid-owner"), [(i.line, i.kind) for i in audit.issues])
        self.assertEqual(audit.owned, ("x.py",))

    def test_invalid_owner_handles(self) -> None:
        self.assertTrue(is_valid_owner("@user"))
        self.assertTrue(is_valid_owner("@org/team"))
        self.assertTrue(is_valid_owner("dev@example.com"))
        self.assertFalse(is_valid_owner("user"))
        self.assertFalse(is_valid_owner("@-bad"))
        self.assertFalse(is_valid_owner("@a" * 40))


class TestCoverage(unittest.TestCase):
    def test_unowned_files_are_listed(self) -> None:
        report = build_coverage_report("*.py @py\n", ["a.py", "README.md", "b.py"])
        self.assertEqual(report.owned, ("a.py", "b.py"))
        self.assertEqual(report.unowned, ("README.md",))
        self.assertEqual(report.percent, 66.67)

    def test_owner_counts_are_sorted_and_deterministic(self) -> None:
        content = "* @zed\n*.py @amy @zed\n"
        paths = ["b.txt", "a.py", "c.py"]
        first = build_coverage_report(content, paths)
        second = build_coverage_report(content, list(reversed(paths)))
        self.assertEqual(first.owner_counts, (("@amy", 2), ("@zed", 3)))
        self.assertEqual(first, second)

    def test_duplicate_paths_counted_once(self) -> None:
        report = build_coverage_report("* @a\n", ["x", "x", "./x"])
        self.assertEqual(report.owner_counts, (("@a", 1),))

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = build_coverage_report("* @a\n", [])
        self.assertEqual(report.owner_counts, ())
        self.assertEqual(report.percent, 100.0)
        self.assertEqual(report.unowned, ())

    def test_no_rules_leaves_everything_unowned(self) -> None:
        report = build_coverage_report("", ["a", "b"])
        self.assertEqual(report.owned, ())
        self.assertEqual(report.unowned, ("a", "b"))
        self.assertEqual(report.percent, 0.0)


if __name__ == "__main__":
    unittest.main()
