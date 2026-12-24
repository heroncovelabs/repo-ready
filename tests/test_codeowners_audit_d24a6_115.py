import json
import unittest

from repo_ready.codeowners_audit_d24a6_115 import (
    DeadRule,
    FileOwnership,
    InvalidEntry,
    OwnerRule,
    audit_coverage,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


def matches(pattern: str, path: str) -> bool:
    return OwnerRule(1, pattern, ()).matches(path)


class TestParse(unittest.TestCase):
    def test_comments_blank_lines_and_owners(self) -> None:
        rules = parse_codeowners(
            "# heading\n\n  *.py @py @py # trailing @nobody\r\n"
            "docs/ @org/docs dev@example.com\n   # indented\n/vendor/\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py",)),
                OwnerRule(4, "docs/", ("@org/docs", "dev@example.com")),
                OwnerRule(6, "/vendor/", ()),
            ),
        )

    def test_empty_content_and_byte_order_mark(self) -> None:
        self.assertEqual(parse_codeowners(""), ())
        self.assertEqual(parse_codeowners("\ufeff* @a"), (OwnerRule(1, "*", ("@a",)),))

    def test_escaped_space_stays_in_pattern(self) -> None:
        content = "/my\\ docs/ @docs\n"
        self.assertEqual(parse_codeowners(content)[0].pattern, "/my\\ docs/")
        self.assertEqual(owners_of(content, "my docs/a.md"), ("@docs",))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))

    def test_later_general_rule_beats_earlier_specific_rule(self) -> None:
        self.assertEqual(owners_of("/web/app.js @web\n* @all\n", "web/app.js"), ("@all",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        self.assertEqual(owners_of("* @all\n/vendor/\n", "vendor/x.c"), ())

    def test_invalid_line_is_skipped(self) -> None:
        self.assertEqual(owners_of("* @all\n*.md @docs nobody\n", "a.md"), ("@all",))
        self.assertEqual(owners_of("* @all\n!*.md @docs\n", "a.md"), ("@all",))

    def test_no_match(self) -> None:
        self.assertEqual(owners_of("*.py @py\n", "main.go"), ())


class TestMatching(unittest.TestCase):
    def assert_matches(self, pattern: str, hits: list[str], misses: list[str]) -> None:
        for path in hits:
            self.assertTrue(matches(pattern, path), (pattern, path))
        for path in misses:
            self.assertFalse(matches(pattern, path), (pattern, path))

    def test_unanchored_patterns_match_at_any_depth(self) -> None:
        self.assert_matches("apps/", ["apps/x", "a/apps/b/x"], ["apps", "myapps/x"])
        self.assert_matches("Makefile", ["Makefile", "a/b/Makefile"], ["Makefile.in"])
        self.assert_matches("*.js", ["a.js", "x/y/a.js"], ["a.jsx"])

    def test_anchored_patterns_match_only_from_root(self) -> None:
        self.assert_matches("/docs/", ["docs/a", "docs/a/b"], ["src/docs/a", "docs"])
        self.assert_matches("/*.js", ["a.js"], ["x/a.js"])
        self.assert_matches("build/logs", ["build/logs", "build/logs/x"], ["a/build/logs"])

    def test_directory_prefix_respects_segment_boundary(self) -> None:
        self.assert_matches("/doc", ["doc", "doc/a.md"], ["docs/a.md", "doc.md"])

    def test_star_segment_matches_direct_children_only(self) -> None:
        self.assert_matches("docs/*", ["docs/a.md"], ["docs/b/a.md", "docs"])
        self.assert_matches("/*", ["a.md"], ["b/a.md"])
        self.assert_matches("*", ["a.md", "b/c/a.md"], [])

    def test_question_mark_and_inner_star(self) -> None:
        self.assert_matches("/v?.txt", ["v1.txt"], ["v.txt", "v10.txt", "v/.txt"])
        self.assert_matches("/a/*/c", ["a/b/c", "a/b/c/d"], ["a/c", "a/b/b/c"])

    def test_double_star_spans_directories(self) -> None:
        self.assert_matches("**/logs", ["logs/a", "x/y/logs/a"], ["catalogs/a"])
        self.assert_matches("/src/**", ["src/a", "src/a/b"], ["src", "lib/src/a"])
        self.assert_matches("a/**/b", ["a/b", "a/x/y/b"], ["a/xb", "z/a/b"])
        self.assert_matches("**", ["a", "a/b"], [])
        self.assert_matches("/src/**/", ["src/a/b"], ["src/a"])

    def test_literal_characters(self) -> None:
        self.assert_matches("a.b", ["a.b"], ["axb", "A.b"])
        self.assert_matches("a\\*", ["a*"], ["ab"])

    def test_unsupported_patterns_match_nothing(self) -> None:
        self.assert_matches("[ab].txt", [], ["a.txt", "[ab].txt"])
        self.assert_matches("\\#a", [], ["#a"])
        self.assert_matches("/", [], ["a"])


class TestDeadRules(unittest.TestCase):
    def test_rule_overridden_for_every_match_is_shadowed(self) -> None:
        audit = audit_coverage(
            "/src/ @src\n/src/a/ @a\n/src/b/ @b\n", ["src/a/x", "src/b/y"]
        )
        self.assertEqual(audit.dead_rules, (DeadRule(1, "/src/", "shadowed", (2, 3)),))
        self.assertEqual(audit.shadowed_rules, audit.dead_rules)

    def test_partially_overridden_rule_is_alive(self) -> None:
        audit = audit_coverage("* @all\n*.py @py\n", ["a.py", "b.txt"])
        self.assertEqual(audit.dead_rules, ())

    def test_rule_matching_no_file_is_unmatched(self) -> None:
        audit = audit_coverage("* @all\n/gone/ @old\n", ["a"])
        self.assertEqual(audit.dead_rules, (DeadRule(2, "/gone/", "unmatched"),))
        self.assertEqual(audit.shadowed_rules, ())

    def test_always_overridden_rules_are_shadowed_without_matching_files(self) -> None:
        audit = audit_coverage("*.rb @x\n*.rb @y\n", ["a.py"])
        self.assertEqual(
            audit.dead_rules,
            (DeadRule(1, "*.rb", "shadowed", (2,)), DeadRule(2, "*.rb", "unmatched")),
        )
        audit = audit_coverage("/gone/ @x\n* @all\n", ["a.py"])
        self.assertEqual(audit.dead_rules, (DeadRule(1, "/gone/", "shadowed", (2,)),))

    def test_invalid_rule_neither_shadows_nor_is_dead(self) -> None:
        audit = audit_coverage("*.py @py\n* nobody\n", ["a.py"])
        self.assertEqual(audit.dead_rules, ())


class TestInvalidEntries(unittest.TestCase):
    def test_reports_each_invalid_token_in_file_order(self) -> None:
        audit = audit_coverage("*.md @ok bad @org/\n!x @-lead\n* @ok\n", ["a.md"])
        self.assertEqual(
            audit.invalid_entries,
            (
                InvalidEntry(1, "invalid-owner", "bad"),
                InvalidEntry(1, "invalid-owner", "@org/"),
                InvalidEntry(2, "invalid-pattern", "!x"),
                InvalidEntry(2, "invalid-owner", "@-lead"),
            ),
        )

    def test_valid_handles_are_accepted(self) -> None:
        audit = audit_coverage("* @user @org/team dev@example.com\n", ["a"])
        self.assertEqual(audit.invalid_entries, ())


class TestCoverage(unittest.TestCase):
    CONTENT = "*.py @py @org/core\n/vendor/\n/docs/ @docs\n/old/ @idle\n"
    PATHS = ["vendor/x.py", "b.py", "docs/a.md", "a.py", "README.md", "./a.py"]

    def test_files_and_unowned_paths(self) -> None:
        audit = audit_coverage(self.CONTENT, self.PATHS)
        self.assertEqual(
            audit.files,
            (
                FileOwnership("README.md", (), None),
                FileOwnership("a.py", ("@py", "@org/core"), 1),
                FileOwnership("b.py", ("@py", "@org/core"), 1),
                FileOwnership("docs/a.md", ("@docs",), 3),
                FileOwnership("vendor/x.py", (), 2),
            ),
        )
        self.assertEqual(audit.unowned, ("README.md", "vendor/x.py"))

    def test_owner_counts_and_percentage(self) -> None:
        audit = audit_coverage(self.CONTENT, self.PATHS)
        self.assertEqual(
            list(audit.owner_counts.items()),
            [("@docs", 1), ("@idle", 0), ("@org/core", 2), ("@py", 2)],
        )
        self.assertEqual(audit.coverage_percent, 60.0)

    def test_output_does_not_depend_on_path_order(self) -> None:
        first = audit_coverage(self.CONTENT, self.PATHS).to_dict()
        second = audit_coverage(self.CONTENT, reversed(self.PATHS)).to_dict()
        self.assertEqual(json.dumps(first), json.dumps(second))
        self.assertEqual(first["total_files"], 5)

    def test_percentage_rounding(self) -> None:
        audit = audit_coverage("/src/ @src\n", ["src/a", "src/b", "c"])
        self.assertEqual(audit.coverage_percent, 66.67)
        paths = [f"src/{n}" for n in range(30000)] + ["c"]
        self.assertEqual(audit_coverage("/src/ @src\n", paths).coverage_percent, 99.99)

    def test_boundary_percentages(self) -> None:
        self.assertEqual(audit_coverage("", ["a"]).coverage_percent, 0.0)
        self.assertEqual(audit_coverage("* @a\n", ["a"]).coverage_percent, 100.0)
        self.assertEqual(audit_coverage("", []).coverage_percent, 100.0)

    def test_rejects_bad_paths(self) -> None:
        for path in ("../x", "/etc/passwd", "", "."):
            with self.assertRaises(ValueError):
                audit_coverage("* @a\n", [path])
        with self.assertRaises(TypeError):
            audit_coverage("* @a\n", "README.md")


if __name__ == "__main__":
    unittest.main()
