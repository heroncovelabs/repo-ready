import unittest

from repo_ready.codeowners_audit_d24a6_051 import (
    DeadRule,
    OwnerRule,
    audit_codeowners,
    parse_codeowners,
    resolve_owners,
)


def matched(pattern: str, *paths: str) -> list[str]:
    rule = OwnerRule(1, pattern, ("@a",))
    return [path for path in paths if rule.matches(path)]


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), [path])[path]


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "\ufeff# heading\r\n\r\n  # indented\r\n*.py @py dev@example.com # why @no\r\n"
            "docs/ @org/docs\n/vendor/ # nobody\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(4, "*.py", ("@py", "dev@example.com")),
                OwnerRule(5, "docs/", ("@org/docs",)),
                OwnerRule(6, "/vendor/", ()),
            ),
        )

    def test_escaped_space_belongs_to_the_pattern(self) -> None:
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
        content = "* @default\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())


class TestPatterns(unittest.TestCase):
    def test_unanchored_patterns_match_at_any_depth(self) -> None:
        self.assertEqual(
            matched("docs/", "docs/a", "x/docs/b/c", "docs", "mydocs/a"),
            ["docs/a", "x/docs/b/c"],
        )
        self.assertEqual(matched("Makefile", "Makefile", "a/Makefile"), ["Makefile", "a/Makefile"])
        self.assertEqual(matched("*.js", "a.js", "x/y/b.js", "c.jsx"), ["a.js", "x/y/b.js"])
        self.assertEqual(matched("*", "a", "x/y/b"), ["a", "x/y/b"])

    def test_anchored_patterns_match_from_the_root(self) -> None:
        self.assertEqual(matched("/docs/", "docs/a/b", "x/docs/a"), ["docs/a/b"])
        self.assertEqual(matched("/*.js", "a.js", "x/a.js"), ["a.js"])
        self.assertEqual(matched("/*", "a", "x/a"), ["a"])
        self.assertEqual(matched("build/logs", "build/logs/a", "x/build/logs/a"), ["build/logs/a"])

    def test_directory_prefix_ends_on_a_segment_boundary(self) -> None:
        self.assertEqual(matched("/doc", "doc", "doc/a", "docs/a"), ["doc", "doc/a"])

    def test_single_star_stays_within_a_segment(self) -> None:
        self.assertEqual(matched("docs/*", "docs/a", "docs/x/a"), ["docs/a"])
        self.assertEqual(matched("/a/*/c", "a/b/c", "a/c", "a/b/b/c"), ["a/b/c"])
        self.assertEqual(matched("/v?.txt", "v1.txt", "v10.txt", "v/.txt"), ["v1.txt"])

    def test_double_star_spans_directories(self) -> None:
        self.assertEqual(matched("**/logs", "logs/a", "x/y/logs/a", "blogs/a"), ["logs/a", "x/y/logs/a"])
        self.assertEqual(matched("/src/**", "src/a", "src/x/b", "src", "x/src/a"), ["src/a", "src/x/b"])
        self.assertEqual(matched("a/**/b", "a/b", "a/x/y/b", "a/xb"), ["a/b", "a/x/y/b"])

    def test_double_star_with_trailing_slash_matches_only_directories(self) -> None:
        self.assertEqual(matched("**/", "a", "x/a", "x/y/a"), ["x/a", "x/y/a"])
        self.assertEqual(matched("/**/", "a", "x/a"), ["x/a"])
        self.assertEqual(matched("a/**/", "a/f", "a/x/f", "a/x/y/f"), ["a/x/f", "a/x/y/f"])

    def test_special_characters_are_literal_and_case_matters(self) -> None:
        self.assertEqual(matched("a+b.txt", "a+b.txt", "aab.txt", "a+bxtxt", "A+b.txt"), ["a+b.txt"])
        self.assertEqual(matched("\\*.txt", "*.txt", "a.txt"), ["*.txt"])

    def test_root_pattern_matches_no_file(self) -> None:
        self.assertEqual(matched("/", "a", "a/b"), [])

    def test_unsupported_syntax_is_reported_and_skipped(self) -> None:
        for pattern in ("!a.py", "[ab].py", "\\#a", "***/a.py"):
            with self.subTest(pattern=pattern):
                audit = audit_codeowners(f"* @all\n{pattern} @x\n", ["a.py", "#a"])
                self.assertEqual([r.line for r in audit.invalid_pattern_rules], [2])
                self.assertEqual(audit.owner_counts, {"@all": 2})
                self.assertEqual(audit.unmatched_rules, ())


class TestAudit(unittest.TestCase):
    def test_unowned_files(self) -> None:
        audit = audit_codeowners(
            "*.py @py\n/vendor/\n", ["z.md", "vendor/c.py", "a.py", "./a.py"]
        )
        self.assertEqual(audit.unowned, ("vendor/c.py", "z.md"))
        self.assertEqual(
            list(audit.owners_by_path.items()),
            [("a.py", ("@py",)), ("vendor/c.py", ()), ("z.md", ())],
        )
        self.assertEqual((audit.owned_files, audit.total_files), (1, 3))

    def test_dead_rule_lists_the_lines_that_win(self) -> None:
        audit = audit_codeowners(
            "*.py @py\n/src/ @src\n/tests/ @qa\n", ["src/a.py", "tests/b.py"]
        )
        self.assertEqual(
            audit.dead_rules, (DeadRule(OwnerRule(1, "*.py", ("@py",)), (2, 3)),)
        )

    def test_rule_winning_once_is_not_dead(self) -> None:
        audit = audit_codeowners("* @all\n/src/ @src\n", ["a", "src/b"])
        self.assertEqual(audit.dead_rules, ())

    def test_rule_matching_nothing_is_unmatched_not_dead(self) -> None:
        audit = audit_codeowners("*.go @go\n* @all\n", ["a.py"])
        self.assertEqual(audit.dead_rules, ())
        self.assertEqual([rule.line for rule in audit.unmatched_rules], [1])

    def test_invalid_owners_are_reported_and_their_line_skipped(self) -> None:
        audit = audit_codeowners("* @all\n*.md @docs nobody @org/ @a--b\n", ["a.md"])
        self.assertEqual([rule.line for rule in audit.invalid_owner_rules], [2])
        self.assertEqual(
            audit.invalid_owner_rules[0].invalid_owners, ("nobody", "@org/", "@a--b")
        )
        self.assertEqual(audit.owners_by_path, {"a.md": ("@all",)})
        self.assertEqual(audit.dead_rules, ())

    def test_valid_owner_forms(self) -> None:
        owners = ("@octocat", "@org/team_x", "dev+ci@example.com", "@mona_acme")
        self.assertEqual(OwnerRule(1, "*", owners).invalid_owners, ())
        too_long = "@" + "a" * 35 + "_acme"
        self.assertEqual(OwnerRule(1, "*", (too_long,)).invalid_owners, (too_long,))

    def test_owner_counts_are_deterministic(self) -> None:
        content = "* @zed @Amy @amy\n*.py @bob @AMY\n"
        paths = ["c.md", "b.py", "a.py"]
        audit = audit_codeowners(content, paths)
        self.assertEqual(
            list(audit.owner_counts.items()), [("@Amy", 3), ("@bob", 2), ("@zed", 1)]
        )
        self.assertEqual(audit, audit_codeowners(content, reversed(paths)))

    def test_coverage_percent(self) -> None:
        content = "/src/ @src\n"
        self.assertEqual(audit_codeowners(content, ["src/a", "src/b", "c"]).coverage_percent, 66.67)
        self.assertEqual(audit_codeowners(content, ["src/a"]).coverage_percent, 100.0)
        self.assertEqual(audit_codeowners(content, ["c"]).coverage_percent, 0.0)
        self.assertEqual(audit_codeowners(content, []).coverage_percent, 100.0)

    def test_coverage_never_rounds_up_to_complete(self) -> None:
        paths = [f"src/{number}" for number in range(30000)] + ["c"]
        self.assertEqual(audit_codeowners("/src/ @src\n", paths).coverage_percent, 99.99)

    def test_rejects_bad_paths(self) -> None:
        for path in ("../x", "/etc/passwd", "."):
            with self.subTest(path=path), self.assertRaises(ValueError):
                audit_codeowners("* @a\n", [path])
        with self.assertRaises(TypeError):
            audit_codeowners("* @a\n", "a.py")


if __name__ == "__main__":
    unittest.main()
