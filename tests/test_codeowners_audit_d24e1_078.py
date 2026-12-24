import json
import unittest

from repo_ready.codeowners_audit_d24e1_078 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    is_valid_owner,
    parse_codeowners,
    pattern_matches,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), [path])[path]


class TestParse(unittest.TestCase):
    def test_comments_blank_lines_and_line_numbers(self) -> None:
        content = (
            "\ufeff# heading\n\n  # indented\n*.py @py  # trailing @nobody\n"
            "docs/ @org/docs dev@example.com\r\n/empty\n"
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
        self.assertEqual(
            parse_codeowners(content), (OwnerRule(1, "/my\\ docs/", ("@docs",)),)
        )
        self.assertEqual(owners_of(content, "my docs/a.md"), ("@docs",))

    def test_empty_content(self) -> None:
        self.assertEqual(parse_codeowners(""), ())


class TestPatterns(unittest.TestCase):
    def check(self, pattern: str, matching: list[str], other: list[str]) -> None:
        for path in matching:
            self.assertTrue(pattern_matches(pattern, path), (pattern, path))
        for path in other:
            self.assertFalse(pattern_matches(pattern, path), (pattern, path))

    def test_unanchored_patterns_match_at_any_depth(self) -> None:
        self.check("*", ["a", "a/b/c"], [])
        self.check("*.js", ["a.js", "x/y/a.js"], ["a.jsx", "ajs"])
        self.check("apps/", ["apps/a", "x/apps/y/a"], ["apps", "myapps/a"])
        self.check("Makefile", ["Makefile", "x/Makefile"], ["makefile", "Makefile.in"])

    def test_anchored_patterns_match_only_from_root(self) -> None:
        self.check("/*.js", ["a.js"], ["x/a.js"])
        self.check("/*", ["a"], ["x/a"])
        self.check("/docs/", ["docs/a", "docs/x/a"], ["src/docs/a", "docs"])
        self.check("build/logs", ["build/logs", "build/logs/a"], ["x/build/logs/a"])

    def test_directory_prefix_stops_at_segment_boundary(self) -> None:
        self.check("/doc", ["doc", "doc/a"], ["docs/a", "doc.md"])

    def test_single_star_and_question_mark_do_not_cross_slash(self) -> None:
        self.check("docs/*", ["docs/a.md"], ["docs/x/a.md"])
        self.check("/src/*/api/", ["src/v1/api/a"], ["src/api/a", "src/v1/x/api/a"])
        self.check("/v?.txt", ["v1.txt"], ["v.txt", "v10.txt", "v/.txt"])

    def test_double_star(self) -> None:
        self.check("**", ["a", "a/b"], [])
        self.check("**/logs", ["logs/a", "x/y/logs/a"], ["catalogs/a"])
        self.check("/src/**", ["src/a", "src/x/y/a"], ["src", "lib/src/a"])
        self.check("a/**/b", ["a/b", "a/x/y/b"], ["a/xb", "x/a/b"])
        self.check("a/**/**/b", ["a/b", "a/x/y/b"], ["a/xb"])

    def test_metacharacters_are_literal(self) -> None:
        self.check("/a+(b).[c]", ["a+(b).[c]"], ["aab.c", "a+(b)xc"])
        self.check("/a\\*", ["a*"], ["ab"])

    def test_root_slash_matches_nothing(self) -> None:
        self.check("/", [], ["a", "a/b"])


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins_regardless_of_specificity(self) -> None:
        content = "* @all\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@all",))
        self.assertEqual(owners_of(content, "lib/a.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/a.js"), ("@web",))
        self.assertEqual(owners_of("/web/ @web\n* @all\n", "web/a.js"), ("@all",))

    def test_ownerless_rule_clears_ownership(self) -> None:
        content = "* @all\n/vendor/  # third party\n"
        self.assertEqual(owners_of(content, "vendor/a.c"), ())

    def test_invalid_rules_are_skipped(self) -> None:
        content = "* @all\n*.md @docs nobody\n!a.md @x\n\\#a @x\n"
        self.assertEqual(owners_of(content, "a.md"), ("@all",))
        self.assertEqual(owners_of(content, "#a"), ("@all",))

    def test_resolves_sorted_distinct_paths(self) -> None:
        resolved = resolve_owners(parse_codeowners("*.py @py\n"), ["b.py", "a", "./b.py"])
        self.assertEqual(list(resolved.items()), [("a", ()), ("b.py", ("@py",))])


class TestOwners(unittest.TestCase):
    def test_owner_syntax(self) -> None:
        for token in ("@a", "@a-b1", "@me_corp", "@org/team_x.y", "a+b@example.co.uk"):
            self.assertTrue(is_valid_owner(token), token)
        for token in (
            "a", "@", "@-a", "@a-", "@a--b", "@org/", "@org/t/x", "@a@b.co", "a@host",
            "@" + "a" * 40,
        ):
            self.assertFalse(is_valid_owner(token), token)

    def test_audit_reports_invalid_owners_and_patterns(self) -> None:
        audit = audit_coverage("*.md @ok bad @org/\n!x @a\n", ["a.md"])
        self.assertEqual(
            audit.invalid_owners,
            (InvalidOwner(1, "*.md", "bad"), InvalidOwner(1, "*.md", "@org/")),
        )
        self.assertEqual(audit.invalid_patterns, (OwnerRule(2, "!x", ("@a",)),))
        self.assertEqual(audit.unowned, ("a.md",))
        self.assertEqual(audit.owner_counts, ())
        self.assertEqual(audit.dead_rules, ())


class TestDeadRules(unittest.TestCase):
    def test_fully_overridden_rule_is_shadowed(self) -> None:
        audit = audit_coverage(
            "*.py @py\n* @all\n/src/ @src\n", ["a.py", "src/b.py", "c.txt"]
        )
        self.assertEqual(
            audit.dead_rules,
            (DeadRule(OwnerRule(1, "*.py", ("@py",)), "shadowed", (2, 3)),),
        )

    def test_partly_overridden_rule_is_live(self) -> None:
        audit = audit_coverage("* @all\n/src/ @src\n", ["a", "src/b"])
        self.assertEqual(audit.dead_rules, ())

    def test_rule_without_files_is_unmatched(self) -> None:
        audit = audit_coverage("* @all\n/gone/ @old\n", ["a"])
        self.assertEqual(
            audit.dead_rules, (DeadRule(OwnerRule(2, "/gone/", ("@old",)), "unmatched"),)
        )

    def test_invalid_later_rule_does_not_shadow(self) -> None:
        audit = audit_coverage("*.py @py\n* nobody\n", ["a.py"])
        self.assertEqual(audit.dead_rules, ())


class TestCoverage(unittest.TestCase):
    def test_unowned_files_counts_and_percentage(self) -> None:
        audit = audit_coverage(
            "*.py @Zed @org/py\n/docs/ @zed\n/gen/\n/old/ @old\n",
            ["b.py", "a.py", "docs/x.md", "gen/c.py", "LICENSE", "./a.py"],
        )
        self.assertEqual(audit.unowned, ("LICENSE", "gen/c.py"))
        self.assertEqual((audit.owned_files, audit.total_files), (3, 5))
        self.assertEqual(audit.coverage_percent, 60.0)
        self.assertEqual(
            audit.owner_counts, (("@old", 0), ("@org/py", 2), ("@Zed", 3))
        )

    def test_repeated_owner_on_a_rule_counts_once(self) -> None:
        audit = audit_coverage("* @a @A\n", ["x"])
        self.assertEqual(audit.owner_counts, (("@a", 1),))

    def test_result_does_not_depend_on_path_order(self) -> None:
        content = "* @b @a\n*.md @c\n"
        paths = ["x", "y.md", "z/w"]
        first = json.dumps(audit_coverage(content, paths).to_dict())
        second = json.dumps(audit_coverage(content, reversed(paths)).to_dict())
        self.assertEqual(first, second)

    def test_percentage_rounding(self) -> None:
        self.assertEqual(audit_coverage("/s/ @s", ["s/a", "s/b", "c"]).coverage_percent, 66.67)
        paths = ["other", *(f"s/{n}" for n in range(30000))]
        self.assertEqual(audit_coverage("/s/ @s", paths).coverage_percent, 99.99)

    def test_empty_inputs(self) -> None:
        self.assertEqual(audit_coverage("", []).coverage_percent, 100.0)
        self.assertEqual(audit_coverage("", ["a"]).coverage_percent, 0.0)

    def test_to_dict(self) -> None:
        audit = audit_coverage("a @x\n* @y\nb bad\n!c\n", ["a"])
        self.assertEqual(
            audit.to_dict(),
            {
                "total_files": 1,
                "owned_files": 1,
                "coverage_percent": 100.0,
                "owner_counts": {"@x": 0, "@y": 1},
                "effective_owners": {"a": ["@y"]},
                "unowned": [],
                "dead_rules": [
                    {"line": 1, "pattern": "a", "reason": "shadowed", "overridden_by": [2]}
                ],
                "invalid_owners": [{"line": 3, "pattern": "b", "owner": "bad"}],
                "invalid_patterns": [{"line": 4, "pattern": "!c"}],
            },
        )

    def test_rejects_bad_paths(self) -> None:
        for path in ("", ".", "/abs", "../x"):
            with self.assertRaises(ValueError, msg=path):
                audit_coverage("* @a\n", [path])
        with self.assertRaises(TypeError):
            audit_coverage("* @a\n", "a.py")


if __name__ == "__main__":
    unittest.main()
