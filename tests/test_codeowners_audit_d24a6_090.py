import unittest

from repo_ready.codeowners_audit_d24a6_090 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_codeowners,
    parse_codeowners,
    pattern_matches,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), [path])[path]


class TestParse(unittest.TestCase):
    def test_comments_blank_lines_and_owners(self) -> None:
        rules = parse_codeowners(
            "\ufeff# heading\n\n  # indented\n*.py @py @py # trailing @no\n"
            "docs/ @org/docs dev@example.com\n/vendor/ #none\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(4, "*.py", ("@py",)),
                OwnerRule(5, "docs/", ("@org/docs", "dev@example.com")),
                OwnerRule(6, "/vendor/", ()),
            ),
        )

    def test_escaped_space_stays_in_pattern(self) -> None:
        self.assertEqual(parse_codeowners("my\\ docs/ @d\n"), (OwnerRule(1, "my\\ docs/", ("@d",)),))
        self.assertEqual(owners_of("my\\ docs/ @d\n", "my docs/a.md"), ("@d",))


class TestPatterns(unittest.TestCase):
    def check(self, pattern: str, matching: list[str], other: list[str]) -> None:
        for path in matching:
            self.assertTrue(pattern_matches(pattern, path), (pattern, path))
        for path in other:
            self.assertFalse(pattern_matches(pattern, path), (pattern, path))

    def test_unanchored_patterns_match_at_any_depth(self) -> None:
        self.check("*", ["a", "a/b/.c"], [])
        self.check("*.js", ["a.js", "x/y/a.js"], ["a.jsx"])
        self.check("apps/", ["apps/a", "x/apps/y/a"], ["apps", "myapps/a"])
        self.check("logs", ["logs", "x/logs/a"], ["catalogs/a", "logs2"])

    def test_anchored_patterns_match_only_from_root(self) -> None:
        self.check("/apps/", ["apps/a", "apps/x/a"], ["apps", "x/apps/a"])
        self.check("/*.js", ["a.js"], ["x/a.js"])
        self.check("/*", ["a"], ["x/a"])
        self.check("build/logs", ["build/logs", "build/logs/a"], ["x/build/logs/a"])

    def test_wildcards(self) -> None:
        self.check("docs/*", ["docs/a.md"], ["docs/x/a.md", "docs"])
        self.check("/v?.txt", ["v1.txt"], ["v10.txt", "v/.txt"])
        self.check("**/logs", ["logs/a", "x/y/logs/a"], ["catalogs/a"])
        self.check("/src/**", ["src/a", "src/x/y/a"], ["src", "lib/src/a"])
        self.check("a/**/b.c", ["a/b.c", "a/x/y/b.c"], ["a/xb.c", "ab.c"])

    def test_literal_characters_and_case(self) -> None:
        self.check("a+b.c", ["a+b.c"], ["aab.c", "a+bxc", "A+b.c"])
        self.check("a\\*", ["a*"], ["ab"])
        self.check("/", [], ["a"])

    def test_unsupported_syntax_matches_nothing(self) -> None:
        self.check("!a", [], ["a", "!a"])
        self.check("[ab].c", [], ["a.c", "[ab].c"])
        self.check("\\#a", [], ["#a"])


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "lib/a.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/a.js"), ("@web",))

    def test_later_general_rule_beats_earlier_specific_rule(self) -> None:
        self.assertEqual(owners_of("/web/ @web\n* @default\n", "web/a"), ("@default",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        self.assertEqual(owners_of("* @default\n/vendor/\n", "vendor/a"), ())

    def test_invalid_lines_are_skipped(self) -> None:
        for line in ("*.md @docs nobody", "!*.md @x", "[a-z].md @x", "\\#a.md @x"):
            for path in ("a.md", "#a.md"):
                self.assertEqual(owners_of(f"* @default\n{line}\n", path), ("@default",), line)

    def test_files_are_normalized_deduplicated_and_sorted(self) -> None:
        resolved = resolve_owners(parse_codeowners("*.py @py\n"), ["b", "./a.py", "a.py"])
        self.assertEqual(list(resolved.items()), [("a.py", ("@py",)), ("b", ())])

    def test_rejects_paths_outside_repository(self) -> None:
        for path in ("../x", "/etc/passwd"):
            with self.assertRaises(ValueError):
                resolve_owners((), [path])


class TestDeadRules(unittest.TestCase):
    def test_rule_overridden_for_every_file(self) -> None:
        report = audit_codeowners("/src/a.py @a\n*.md @m\n/src/ @s\n", ["src/a.py", "x.md"])
        self.assertEqual(report.dead_rules, (DeadRule(1, "/src/a.py", (3,)),))

    def test_all_overriding_lines_are_listed(self) -> None:
        report = audit_codeowners("/src/ @s\n*.py @p\n*.md @m\n", ["src/a.py", "src/a.md"])
        self.assertEqual(report.dead_rules, (DeadRule(1, "/src/", (2, 3)),))

    def test_rule_winning_one_file_is_alive(self) -> None:
        report = audit_codeowners("/src/ @s\n/src/gen/ @g\n", ["src/a", "src/gen/b"])
        self.assertEqual(report.dead_rules, ())

    def test_repeated_pattern_and_catch_all_need_no_files(self) -> None:
        report = audit_codeowners("/a/b @x\n/a/b @y\n", [])
        self.assertEqual(report.dead_rules, (DeadRule(1, "/a/b", (2,)),))
        report = audit_codeowners("*.go @go\n* @all\n", ["a.py"])
        self.assertEqual(report.dead_rules, (DeadRule(1, "*.go", (2,)),))

    def test_invalid_later_rule_does_not_shadow(self) -> None:
        report = audit_codeowners("*.py @py\n* nobody\n", ["a.py"])
        self.assertEqual(report.dead_rules, ())

    def test_unmatched_rule_is_not_dead(self) -> None:
        report = audit_codeowners("* @all\n*.go @go\n", ["a.py"])
        self.assertEqual(report.dead_rules, ())
        self.assertEqual(report.unmatched_rules, (OwnerRule(2, "*.go", ("@go",)),))


class TestInvalidRules(unittest.TestCase):
    def test_invalid_owner_handles(self) -> None:
        report = audit_codeowners("* @ok @org/team a@b.co\n*.md @docs bad @org/ @-x\n", ["a.md"])
        self.assertEqual(
            report.invalid_owners,
            tuple(InvalidOwner(2, "*.md", owner) for owner in ("bad", "@org/", "@-x")),
        )

    def test_managed_user_handles_are_valid(self) -> None:
        self.assertEqual(owners_of("* @mona-cat_corp\n", "a"), ("@mona-cat_corp",))
        too_long = "@" + "a" * 35 + "_corp"
        report = audit_codeowners(f"* @mona_ @_corp {too_long}\n", ["a"])
        self.assertEqual(
            [invalid.owner for invalid in report.invalid_owners], ["@mona_", "@_corp", too_long]
        )

    def test_unsupported_patterns(self) -> None:
        report = audit_codeowners("!a @x\n[ab].c @x\n\\#a @x\n\\[ab].c @x\n", ["[ab].c"])
        self.assertEqual([rule.line for rule in report.unsupported_rules], [1, 2, 3])
        self.assertEqual(report.owner_counts, (("@x", 1),))


class TestCoverage(unittest.TestCase):
    def test_unowned_files_counts_and_percentage(self) -> None:
        content = "*.py @z @a\n/docs/ @a\n/vendor/\n"
        files = ["z.txt", "b.py", "a.py", "docs/x.md", "vendor/c.py", "./a.py"]
        report = audit_codeowners(content, files)
        self.assertEqual(report.unowned, ("vendor/c.py", "z.txt"))
        self.assertEqual(report.owner_counts, (("@a", 3), ("@z", 2)))
        self.assertEqual((report.owned, report.total), (3, 5))
        self.assertEqual(report.coverage_percent, 60.0)
        self.assertEqual(report, audit_codeowners(content, reversed(files)))

    def test_percentage_rounding_and_bounds(self) -> None:
        self.assertEqual(audit_codeowners("/s/ @s\n", ["s/a", "s/b", "c"]).coverage_percent, 66.67)
        self.assertEqual(audit_codeowners("", ["a"]).coverage_percent, 0.0)
        self.assertEqual(audit_codeowners("* @a\n", ["a", "b/c"]).coverage_percent, 100.0)
        self.assertEqual(audit_codeowners("", []).coverage_percent, 100.0)

    def test_nearly_full_coverage_is_not_reported_as_full(self) -> None:
        files = [f"s/{number}" for number in range(30000)] + ["x"]
        self.assertEqual(audit_codeowners("/s/ @s\n", files).coverage_percent, 99.99)


if __name__ == "__main__":
    unittest.main()
