import unittest

from repo_ready.codeowners_audit_d26o7c_169 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_codeowners,
    is_valid_owner,
    matches_pattern,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), [path])[path]


class PatternTestCase(unittest.TestCase):
    def check(self, pattern: str, matching: list[str], other: list[str]) -> None:
        for path in matching:
            self.assertTrue(matches_pattern(pattern, path), (pattern, path))
        for path in other:
            self.assertFalse(matches_pattern(pattern, path), (pattern, path))


class TestParse(unittest.TestCase):
    def test_comments_and_blank_lines(self) -> None:
        content = (
            "\ufeff# heading\n\n  # indented\n*.py @py # trailing @not-owner\r\n"
            "docs/\t@org/docs dev@example.com\n/empty #none\n"
        )
        self.assertEqual(
            parse_codeowners(content),
            (
                OwnerRule(4, "*.py", ("@py",)),
                OwnerRule(5, "docs/", ("@org/docs", "dev@example.com")),
                OwnerRule(6, "/empty", ()),
            ),
        )

    def test_escaped_space_stays_in_pattern(self) -> None:
        content = "/my\\ docs/ @docs\n"
        self.assertEqual(parse_codeowners(content), (OwnerRule(1, "/my\\ docs/", ("@docs",)),))
        self.assertEqual(owners_of(content, "my docs/a.md"), ("@docs",))

    def test_hash_inside_pattern_is_not_a_comment(self) -> None:
        self.assertEqual(owners_of("/c#/ @cs\n", "c#/a.cs"), ("@cs",))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))

    def test_order_beats_specificity(self) -> None:
        self.assertEqual(owners_of("/web/app.js @web\n* @default\n", "web/app.js"), ("@default",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        content = "* @default\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())
        self.assertEqual(owners_of(content, "src/main.c"), ("@default",))

    def test_lines_github_rejects_are_skipped(self) -> None:
        content = "* @default\n*.md @docs nobody\n!*.md @x\n\\#a @x\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "#a"), ("@default",))

    def test_resolves_file_list_in_sorted_order(self) -> None:
        rules = parse_codeowners("*.py @py\n")
        resolved = resolve_owners(rules, ["z.py", "./a.go", "z.py"])
        self.assertEqual(list(resolved.items()), [("a.go", ()), ("z.py", ("@py",))])

    def test_rejects_paths_outside_repository(self) -> None:
        for path in ("../x", "/x"):
            with self.assertRaises(ValueError):
                resolve_owners((), [path])


class TestAnchoring(PatternTestCase):
    def test_unanchored_patterns_match_at_any_depth(self) -> None:
        self.check("*.js", ["a.js", "x/y/a.js"], ["a.jsx", "a.JS"])
        self.check("apps/", ["apps/a", "x/apps/y/a"], ["apps", "myapps/a"])
        self.check("logs", ["logs", "x/logs", "x/logs/a"], ["logs2/a"])

    def test_leading_slash_anchors_at_root(self) -> None:
        self.check("/docs/", ["docs/a", "docs/x/a"], ["docs", "x/docs/a"])
        self.check("/*.js", ["a.js"], ["x/a.js"])
        self.check("/doc", ["doc", "doc/a"], ["docs/a", "x/doc"])

    def test_inner_slash_anchors_at_root(self) -> None:
        self.check("build/logs", ["build/logs/a"], ["x/build/logs/a"])
        self.check("build/logs/", ["build/logs/a"], ["build/logs", "x/build/logs/a"])


class TestWildcards(PatternTestCase):
    def test_single_star(self) -> None:
        self.check("*", ["a", "x/y/a"], [])
        self.check("/*", ["a"], ["x/a"])
        self.check("docs/*", ["docs/a"], ["docs/x/a", "docs"])
        self.check("/src/*/test/", ["src/x/test/a"], ["src/test/a", "src/x/y/test/a"])

    def test_question_mark(self) -> None:
        self.check("/v?.txt", ["v1.txt"], ["v.txt", "v10.txt", "v/.txt"])

    def test_double_star(self) -> None:
        self.check("**", ["a", "x/a"], [])
        self.check("**/logs", ["logs/a", "x/y/logs/a"], ["catalogs/a"])
        self.check("/src/**", ["src/a", "src/x/y/a"], ["src", "x/src/a"])
        self.check("a/**/b", ["a/b", "a/x/y/b"], ["a/xb", "x/a/b"])

    def test_literal_characters(self) -> None:
        self.check("/app/[id]/a.b", ["app/[id]/a.b"], ["app/i/a.b", "app/[id]/aXb"])
        self.check("/a\\*", ["a*"], ["ab"])
        self.check("/", [], ["a"])


class TestOwners(unittest.TestCase):
    def test_valid_owners(self) -> None:
        for token in ("@a", "@a-b1", "@dev_corp", "@org/team_x.y", "a+b@example.co.uk", "@" + "a" * 39):
            self.assertTrue(is_valid_owner(token), token)

    def test_invalid_owners(self) -> None:
        for token in (
            "nobody",
            "@",
            "@-a",
            "@a-",
            "@a--b",
            "@org/",
            "@org/a/b",
            "a@host",
            "@a@example.com",
            "@a\n",
            "@" + "a" * 40,
        ):
            self.assertFalse(is_valid_owner(token), token)

    def test_audit_reports_invalid_owners_and_unsupported_patterns(self) -> None:
        audit = audit_codeowners("*.md @docs bad @org/\n!x @a\n", ["a.md"])
        self.assertEqual(audit.invalid_owners, (InvalidOwner(1, "bad"), InvalidOwner(1, "@org/")))
        self.assertEqual(audit.unsupported_rules, (OwnerRule(2, "!x", ("@a",)),))
        self.assertEqual(audit.unowned, ("a.md",))
        self.assertEqual(audit.owner_counts, ())


class TestDeadRules(unittest.TestCase):
    def test_rule_overridden_for_every_match_is_dead(self) -> None:
        audit = audit_codeowners("/src/ @a\n*.py @b\n*.go @c\n", ["src/a.py", "src/b.go"])
        self.assertEqual(audit.dead_rules, (DeadRule(1, "/src/", (2, 3)),))

    def test_rule_winning_for_some_path_is_alive(self) -> None:
        audit = audit_codeowners("/src/ @a\n/src/gen/ @b\n", ["src/a", "src/gen/b"])
        self.assertEqual(audit.dead_rules, ())

    def test_equivalent_or_catch_all_rule_shadows_without_files(self) -> None:
        audit = audit_codeowners("/a/ @x\n/a/ @y\n", [])
        self.assertEqual(audit.dead_rules, (DeadRule(1, "/a/", (2,)),))
        self.assertEqual(audit.unmatched_rules, (OwnerRule(2, "/a/", ("@y",)),))
        audit = audit_codeowners("*.py @x\n* @y\n", ["a.go"])
        self.assertEqual(audit.dead_rules, (DeadRule(1, "*.py", (2,)),))

    def test_skipped_line_does_not_shadow(self) -> None:
        audit = audit_codeowners("*.py @x\n* nobody\n", ["a.py"])
        self.assertEqual(audit.dead_rules, ())

    def test_unmatched_rule_is_not_dead(self) -> None:
        audit = audit_codeowners("* @x\n/gone/ @y\n", ["a"])
        self.assertEqual(audit.dead_rules, ())
        self.assertEqual(audit.unmatched_rules, (OwnerRule(2, "/gone/", ("@y",)),))


class TestCoverage(unittest.TestCase):
    CONTENT = "*.py @zed @Amy\n/docs/ @amy @AMY\n/gone/ @idle\n/vendor/\n"
    PATHS = ["b.py", "a.py", "docs/x.md", "vendor/v.py", "README", "./a.py"]

    def test_unowned_files_and_counts(self) -> None:
        audit = audit_codeowners(self.CONTENT, self.PATHS)
        self.assertEqual(audit.owned, ("a.py", "b.py", "docs/x.md"))
        self.assertEqual(audit.unowned, ("README", "vendor/v.py"))
        self.assertEqual(audit.owner_counts, (("@Amy", 3), ("@idle", 0), ("@zed", 2)))
        self.assertEqual(audit.total, 5)
        self.assertEqual(audit.coverage_percent, 60.0)

    def test_result_is_independent_of_path_order(self) -> None:
        self.assertEqual(
            audit_codeowners(self.CONTENT, self.PATHS),
            audit_codeowners(self.CONTENT, reversed(self.PATHS)),
        )

    def test_percentage_rounding(self) -> None:
        audit = audit_codeowners("/src/ @a\n", ["src/a", "src/b", "c"])
        self.assertEqual(audit.coverage_percent, 66.67)
        paths = [f"src/{number}" for number in range(30000)]
        audit = audit_codeowners("/src/ @a\n", [*paths, "c"])
        self.assertEqual(audit.coverage_percent, 99.99)

    def test_bounds(self) -> None:
        self.assertEqual(audit_codeowners("", ["a"]).coverage_percent, 0.0)
        self.assertEqual(audit_codeowners("* @a\n", ["a"]).coverage_percent, 100.0)
        self.assertEqual(audit_codeowners("", []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
