import unittest

from repo_ready.codeowners_audit_d24e1_227 import (
    InvalidOwner,
    OwnerRule,
    ShadowedRule,
    audit_coverage,
    parse_rules,
    resolve_all,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_all(parse_rules(content), [path])[path]


class PatternTestCase(unittest.TestCase):
    def check(self, pattern: str, matching: list[str], other: list[str]) -> None:
        rule = OwnerRule(1, pattern, ("@a",))
        for path in matching:
            self.assertTrue(rule.matches(path), f"{pattern} should match {path}")
        for path in other:
            self.assertFalse(rule.matches(path), f"{pattern} should not match {path}")


class TestParse(unittest.TestCase):
    def test_comments_blank_lines_and_line_numbers(self) -> None:
        content = (
            "\ufeff# heading\n\n  # indented comment\n*.py @py dev@example.com # note\n"
            "docs/ @org/docs\r\n/empty\n"
        )
        self.assertEqual(
            parse_rules(content),
            (
                OwnerRule(4, "*.py", ("@py", "dev@example.com")),
                OwnerRule(5, "docs/", ("@org/docs",)),
                OwnerRule(6, "/empty", ()),
            ),
        )

    def test_escaped_space_stays_in_pattern(self) -> None:
        content = "/my\\ docs/ @docs\n"
        self.assertEqual(parse_rules(content), (OwnerRule(1, "/my\\ docs/", ("@docs",)),))
        self.assertEqual(owners_of(content, "my docs/a.md"), ("@docs",))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @all\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@all",))
        self.assertEqual(owners_of(content, "lib/a.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/a.js"), ("@web",))

    def test_specificity_does_not_beat_order(self) -> None:
        self.assertEqual(owners_of("/web/a.js @web\n* @all\n", "web/a.js"), ("@all",))

    def test_ownerless_rule_clears_ownership(self) -> None:
        self.assertEqual(owners_of("* @all\n/vendor/\n", "vendor/a.c"), ())

    def test_invalid_lines_are_skipped(self) -> None:
        for line in ("*.md @docs nobody", "!*.md @docs", "*.m[cd] @docs", "\\#a.md @docs"):
            self.assertEqual(owners_of(f"* @all\n{line}\n", "#a.md"), ("@all",), line)


class TestAnchoring(PatternTestCase):
    def test_unanchored_patterns_match_at_any_depth(self) -> None:
        self.check("*.js", ["a.js", "x/y/a.js"], ["a.jsx"])
        self.check("apps/", ["apps/a", "x/apps/y/a"], ["apps", "myapps/a"])
        self.check("Makefile", ["Makefile", "x/Makefile"], ["Makefile.in"])

    def test_anchored_patterns_match_only_from_root(self) -> None:
        self.check("/*.js", ["a.js"], ["x/a.js"])
        self.check("/docs/", ["docs/a", "docs/x/a"], ["x/docs/a", "docs"])
        self.check("/doc", ["doc", "doc/a"], ["docs/a", "x/doc"])
        self.check("build/logs", ["build/logs/a"], ["x/build/logs/a"])


class TestWildcards(PatternTestCase):
    def test_single_star_and_question_mark_stay_in_segment(self) -> None:
        self.check("*", ["a", "x/y/a"], [])
        self.check("/*", ["a"], ["x/a"])
        self.check("docs/*", ["docs/a"], ["docs/x/a"])
        self.check("/src/*/api", ["src/x/api/a"], ["src/x/y/api/a", "src/api/a"])
        self.check("/v?", ["v1", "v1/a"], ["v10", "v"])

    def test_double_star_spans_directories(self) -> None:
        self.check("**", ["a", "x/a"], [])
        self.check("/**", ["a", "x/a"], [])
        self.check("**/logs", ["logs/a", "x/y/logs/a"], ["catalogs/a"])
        self.check("a/**/b", ["a/b", "a/x/y/b"], ["a/xb", "x/a/b"])
        self.check("/src/**", ["src/a", "src/x/y/a"], ["src", "x/src/a"])

    def test_regex_characters_and_escapes_are_literal(self) -> None:
        self.check("a.b+", ["a.b+"], ["axb+", "a.bb"])
        self.check("a\\*", ["a*"], ["ab"])
        self.check("\\[id\\]", ["[id]"], ["i"])


class TestResolveAll(unittest.TestCase):
    def test_paths_are_normalized_deduplicated_and_sorted(self) -> None:
        resolved = resolve_all(parse_rules("*.py @py\n"), ["z", "./a.py", "a.py"])
        self.assertEqual(list(resolved.items()), [("a.py", ("@py",)), ("z", ())])

    def test_rejects_bad_paths(self) -> None:
        for path in ("../a", "/a", ""):
            with self.assertRaises(ValueError):
                resolve_all((), [path])
        with self.assertRaises(TypeError):
            resolve_all((), "a.py")


class TestShadowedRules(unittest.TestCase):
    def test_rule_overridden_for_every_path_is_shadowed(self) -> None:
        audit = audit_coverage("*.py @py\n/a/ @a\n/b/ @b\n", ["a/x.py", "b/x.py"])
        self.assertEqual(audit.shadowed, (ShadowedRule(1, "*.py", (2, 3)),))

    def test_partially_overridden_rule_is_alive(self) -> None:
        audit = audit_coverage("*.py @py\n/a/ @a\n", ["a/x.py", "x.py"])
        self.assertEqual(audit.shadowed, ())

    def test_shadowed_without_matching_paths(self) -> None:
        audit = audit_coverage("/x/ @a\n/x/ @b\n/y/ @c\n", ["z"])
        self.assertEqual(audit.shadowed, (ShadowedRule(1, "/x/", (2,)),))
        for pattern in ("*", "**", "/**", "**/*", "/**/*"):
            audit = audit_coverage(f"/x/ @a\n{pattern} @b\n", [])
            self.assertEqual(audit.shadowed, (ShadowedRule(1, "/x/", (2,)),), pattern)
            audit = audit_coverage(f"{pattern} @b\n", ["a", "x/y/a"])
            self.assertEqual(audit.unowned, (), pattern)

    def test_skipped_line_does_not_shadow(self) -> None:
        audit = audit_coverage("*.py @py\n* nobody\n", ["a.py"])
        self.assertEqual(audit.shadowed, ())


class TestInvalidLines(unittest.TestCase):
    def test_invalid_owner_handles_are_reported(self) -> None:
        audit = audit_coverage("* @ok a@b.co @org/team\n*.md @docs bad @org/\n", ["a.md"])
        self.assertEqual(
            audit.invalid_owners,
            (InvalidOwner(2, "*.md", "bad"), InvalidOwner(2, "*.md", "@org/")),
        )
        self.assertEqual(audit.unowned, ())

    def test_unsupported_patterns_are_reported(self) -> None:
        audit = audit_coverage("!a @a\nb[0-9] @a\n\\#c @a\nd @a\n", [])
        self.assertEqual([rule.line for rule in audit.unsupported], [1, 2, 3])


class TestCoverage(unittest.TestCase):
    def test_unowned_paths_counts_and_percentage(self) -> None:
        content = "*.py @zoe @amy\n/lib/ @amy\n/vendor/\n"
        paths = ["vendor/v.py", "b.py", "lib/c", "README", "a.py", "./a.py"]
        audit = audit_coverage(content, paths)
        self.assertEqual(audit.owned, ("a.py", "b.py", "lib/c"))
        self.assertEqual(audit.unowned, ("README", "vendor/v.py"))
        self.assertEqual(audit.owner_counts, (("@amy", 3), ("@zoe", 2)))
        self.assertEqual((audit.total, audit.coverage_percent), (5, 60.0))
        self.assertEqual(audit, audit_coverage(content, reversed(paths)))

    def test_repeated_and_differently_cased_owners_count_once(self) -> None:
        audit = audit_coverage("*.py @Org/Dev @org/dev\n*.js @org/dev\n", ["a.py", "a.js"])
        self.assertEqual(audit.owner_counts, (("@Org/Dev", 2),))

    def test_percentage_rounding_and_bounds(self) -> None:
        self.assertEqual(audit_coverage("a @a\nb @a\n", ["a", "b", "c"]).coverage_percent, 66.67)
        self.assertEqual(audit_coverage("", ["a"]).coverage_percent, 0.0)
        self.assertEqual(audit_coverage("", []).coverage_percent, 100.0)
        paths = [f"src/{number}" for number in range(30000)] + ["x"]
        self.assertEqual(audit_coverage("/src/ @a\n", paths).coverage_percent, 99.99)


if __name__ == "__main__":
    unittest.main()
