import unittest
from fractions import Fraction

from repo_ready.codeowners_audit_d24e1_339 import (
    audit_ownership,
    coverage_percent,
    owner_file_counts,
    parse_codeowners,
    resolve_owners,
)


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @all\n*.py @py\nsrc/app.py @app\n")
        self.assertEqual(resolve_owners(rules, "src/app.py"), ("@app",))
        self.assertEqual(resolve_owners(rules, "lib/util.py"), ("@py",))
        self.assertEqual(resolve_owners(rules, "README.md"), ("@all",))

    def test_comments_and_blank_lines_ignored(self) -> None:
        rules = parse_codeowners("# header\n\n*.md @docs  # trailing\n")
        self.assertEqual(resolve_owners(rules, "a.md"), ("@docs",))

    def test_empty_owner_list_unowns_path(self) -> None:
        rules = parse_codeowners("* @all\n/vendor/\n")
        self.assertEqual(resolve_owners(rules, "vendor/x.py"), ())
        self.assertEqual(resolve_owners(rules, "src/x.py"), ("@all",))

    def test_no_rules_means_unowned(self) -> None:
        self.assertEqual(resolve_owners((), "a.py"), ())


class TestAnchoring(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        rules = parse_codeowners("build.gradle @jvm\n")
        self.assertEqual(resolve_owners(rules, "build.gradle"), ("@jvm",))
        self.assertEqual(resolve_owners(rules, "app/mod/build.gradle"), ("@jvm",))

    def test_leading_slash_anchors_to_root(self) -> None:
        rules = parse_codeowners("/build.gradle @root\n")
        self.assertEqual(resolve_owners(rules, "build.gradle"), ("@root",))
        self.assertEqual(resolve_owners(rules, "app/build.gradle"), ())

    def test_inner_slash_anchors_pattern(self) -> None:
        rules = parse_codeowners("docs/api @api\n")
        self.assertEqual(resolve_owners(rules, "docs/api/v1.md"), ("@api",))
        self.assertEqual(resolve_owners(rules, "src/docs/api/v1.md"), ())

    def test_directory_prefix_and_star_children(self) -> None:
        rules = parse_codeowners("docs/* @shallow\n/src/ @src\n")
        self.assertEqual(resolve_owners(rules, "docs/a.md"), ("@shallow",))
        self.assertEqual(resolve_owners(rules, "docs/deep/a.md"), ())
        self.assertEqual(resolve_owners(rules, "src/x/y.py"), ("@src",))

    def test_glob_wildcards(self) -> None:
        rules = parse_codeowners("*.js @js\n/a?c.txt @q\n**/logs/** @ops\n")
        self.assertEqual(resolve_owners(rules, "x/y.js"), ("@js",))
        self.assertEqual(resolve_owners(rules, "abc.txt"), ("@q",))
        self.assertEqual(resolve_owners(rules, "a/logs/x/y.log"), ("@ops",))


class TestAudit(unittest.TestCase):
    def test_unowned_files_detected(self) -> None:
        report = audit_ownership("*.py @py\n", ["a.py", "README.md", "a.py"])
        self.assertEqual(report.audit.owned, ("a.py",))
        self.assertEqual(report.audit.unowned, ("README.md",))

    def test_dead_rule_reported_as_shadowed(self) -> None:
        content = "*.py @first\nmain.py @second\n"
        report = audit_ownership(content, ["main.py"])
        kinds = [(i.line, i.kind) for i in report.audit.issues]
        self.assertEqual(kinds, [(1, "shadowed")])

    def test_invalid_owner_reported(self) -> None:
        report = audit_ownership("*.py not-an-owner\n", ["a.py"])
        self.assertEqual(report.audit.issues[0].kind, "invalid-owner")
        self.assertEqual(report.audit.unowned, ("a.py",))

    def test_empty_tracked_paths_full_coverage(self) -> None:
        report = audit_ownership("* @all\n", [])
        self.assertEqual(report.percent, Fraction(100))
        self.assertEqual(report.owner_counts, {})
        self.assertTrue(report.audit.ok)


class TestCounts(unittest.TestCase):
    def test_per_owner_counts_sorted_and_deterministic(self) -> None:
        content = "* @zed\n*.py @alice @bob\n/docs/ @alice\n"
        paths = ["b.py", "a.py", "docs/x.md", "z.txt", "docs/y.py"]
        first = audit_ownership(content, paths).owner_counts
        second = audit_ownership(content, list(reversed(paths))).owner_counts
        self.assertEqual(first, second)
        self.assertEqual(list(first), ["@alice", "@bob", "@zed"])
        self.assertEqual(first, {"@alice": 4, "@bob": 2, "@zed": 1})

    def test_duplicate_paths_counted_once(self) -> None:
        counts = owner_file_counts(parse_codeowners("* @a\n"), ["x", "x", "y"])
        self.assertEqual(counts, {"@a": 2})

    def test_coverage_percent(self) -> None:
        report = audit_ownership("*.py @py\n", ["a.py", "b.py", "c.md", "d.md"])
        self.assertEqual(report.percent, Fraction(50))
        self.assertEqual(coverage_percent(report.audit), Fraction(50))

    def test_coverage_fraction_is_exact(self) -> None:
        report = audit_ownership("*.py @py\n", ["a.py", "b.md", "c.md"])
        self.assertEqual(report.percent, Fraction(100, 3))


if __name__ == "__main__":
    unittest.main()
