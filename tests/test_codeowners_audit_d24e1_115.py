import unittest

from repo_ready.codeowners_audit_d24e1_115 import (
    InvalidOwner,
    OwnerRule,
    OwnerStats,
    ShadowedRule,
    audit_codeowners,
    parse_codeowners,
    pattern_matches,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), [path])[path]


class TestParse(unittest.TestCase):
    def test_comments_blank_lines_and_line_numbers(self) -> None:
        content = (
            "\ufeff# heading\r\n\r\n*.py @py  # inline @ignored\r\n"
            "  docs/ @org/docs dev@example.com\n/empty # nobody\n"
        )
        self.assertEqual(
            parse_codeowners(content),
            (
                OwnerRule(3, "*.py", ("@py",)),
                OwnerRule(4, "docs/", ("@org/docs", "dev@example.com")),
                OwnerRule(5, "/empty", ()),
            ),
        )

    def test_escaped_space_stays_in_pattern(self) -> None:
        self.assertEqual(owners_of("/my\\ file.txt @me\n", "my file.txt"), ("@me",))

    def test_empty_content(self) -> None:
        self.assertEqual(parse_codeowners(""), ())


class TestPatterns(unittest.TestCase):
    def check(self, pattern: str, matching: list[str], other: list[str]) -> None:
        for path in matching:
            self.assertTrue(pattern_matches(pattern, path), (pattern, path))
        for path in other:
            self.assertFalse(pattern_matches(pattern, path), (pattern, path))

    def test_unanchored_patterns_match_at_any_depth(self) -> None:
        self.check("*.js", ["a.js", "x/y/a.js"], ["a.jsx", "A.JS"])
        self.check("apps/", ["apps/a", "x/apps/y/a"], ["apps", "myapps/a"])
        self.check("Makefile", ["Makefile", "x/Makefile"], ["Makefile.am"])

    def test_anchored_patterns_match_from_root(self) -> None:
        self.check("/*.js", ["a.js"], ["x/a.js"])
        self.check("/docs/", ["docs/a", "docs/x/a"], ["x/docs/a", "docs"])
        self.check("build/logs", ["build/logs", "build/logs/a"], ["x/build/logs/a"])
        self.check("/doc", ["doc", "doc/a"], ["docs/a"])

    def test_single_star_and_question_mark_stay_in_segment(self) -> None:
        self.check("docs/*", ["docs/a.md"], ["docs/x/a.md", "x/docs/a.md"])
        self.check("/v?.txt", ["v1.txt"], ["v.txt", "v10.txt", "v/.txt"])
        self.check("/a*c", ["ac", "abc"], ["a/c"])

    def test_double_star_spans_directories(self) -> None:
        self.check("**/logs", ["logs/a", "x/y/logs/a"], ["catalogs/a"])
        self.check("/src/**", ["src/a", "src/x/y/a"], ["src", "x/src/a"])
        self.check("a/**/b", ["a/b", "a/x/y/b"], ["ab", "x/a/b"])
        self.check("a/**/**/b", ["a/b", "a/x/b"], ["ab"])

    def test_catch_all_and_bare_slash(self) -> None:
        for pattern in ("*", "**", "/**"):
            self.check(pattern, ["a", ".github/x/y"], [])
        self.check("/", [], ["a", "x/a"])

    def test_regex_characters_are_literal(self) -> None:
        self.check("/a.b+(c)", ["a.b+(c)"], ["axb+(c)", "a.bb(c)"])


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "lib/a.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/a.js"), ("@web",))

    def test_order_beats_specificity(self) -> None:
        self.assertEqual(owners_of("/web/a.js @web\n* @default\n", "web/a.js"), ("@default",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        self.assertEqual(owners_of("* @default\n/vendor/\n", "vendor/a"), ())

    def test_invalid_lines_are_skipped(self) -> None:
        for line in ("*.md @docs nobody", "!*.md @docs", "[a-z].md @docs", "\\#a.md @docs"):
            for path in ("a.md", "#a.md"):
                self.assertEqual(owners_of(f"* @default\n{line}\n", path), ("@default",), line)


class TestAudit(unittest.TestCase):
    def test_unowned_files_and_effective_owners(self) -> None:
        audit = audit_codeowners(
            "*.py @py\n/vendor/\n", ["vendor/c.py", "b.py", "README.md", "./b.py"]
        )
        self.assertEqual(
            list(audit.effective_owners.items()),
            [("README.md", ()), ("b.py", ("@py",)), ("vendor/c.py", ())],
        )
        self.assertEqual(audit.unowned, ("README.md", "vendor/c.py"))

    def test_shadowed_rule_lists_overriding_lines(self) -> None:
        audit = audit_codeowners("*.py @py\n/a/ @a\n/b/ @b\n", ["a/x.py", "b/y.py"])
        self.assertEqual(audit.shadowed_rules, (ShadowedRule(1, "*.py", (2, 3)),))

    def test_partially_overridden_rule_is_alive(self) -> None:
        audit = audit_codeowners("* @all\n/a/ @a\n", ["a/x", "y"])
        self.assertEqual(audit.shadowed_rules, ())
        self.assertEqual(audit.unmatched_rules, ())

    def test_rules_without_files(self) -> None:
        audit = audit_codeowners("/x/ @a\n/x/ @b\n/y/ @c\n", ["z"])
        self.assertEqual(audit.shadowed_rules, (ShadowedRule(1, "/x/", (2,)),))
        self.assertEqual([rule.line for rule in audit.unmatched_rules], [2, 3])
        audit = audit_codeowners("/x/ @a\n* @b\n", ["z"])
        self.assertEqual(audit.shadowed_rules, (ShadowedRule(1, "/x/", (2,)),))

    def test_invalid_rule_neither_owns_nor_shadows(self) -> None:
        audit = audit_codeowners("*.md @docs\n* bad @ok @org/\n", ["a.md", "b"])
        self.assertEqual(
            audit.invalid_owners, (InvalidOwner(2, "*", "bad"), InvalidOwner(2, "*", "@org/"))
        )
        self.assertEqual(audit.shadowed_rules, ())
        self.assertEqual(audit.unowned, ("b",))

    def test_owner_handle_validation(self) -> None:
        valid = ("@octo-cat", "@mona_octo", "@org/team_x", "dev+ci@example.com")
        invalid = ("octocat", "@", "@-a", "@a_", "@_a", "@a/b/c", "a@b", "@" + "a" * 38 + "_b")
        audit = audit_codeowners(f"* {' '.join(valid + invalid)}\n", [])
        self.assertEqual(tuple(item.owner for item in audit.invalid_owners), invalid)

    def test_unsupported_patterns_are_reported(self) -> None:
        audit = audit_codeowners("!a @x\n[ab] @x\n\\[ab\\] @x\n", ["[ab]"])
        self.assertEqual([rule.line for rule in audit.invalid_patterns], [1, 2])
        self.assertEqual(audit.unowned, ())

    def test_owner_stats_are_sorted_and_count_each_owner_once_per_file(self) -> None:
        content = "* @Zed @amy @zed\n/a/ @AMY\n"
        files = ["a/1", "b", "c"]
        audit = audit_codeowners(content, files)
        self.assertEqual(
            audit.owner_stats, (OwnerStats("@amy", 3, 100.0), OwnerStats("@Zed", 2, 66.67))
        )
        self.assertEqual(audit, audit_codeowners(content, reversed(files)))

    def test_coverage_percent(self) -> None:
        audit = audit_codeowners("/src/ @src\n", ["src/a", "src/b", "c"])
        self.assertEqual((audit.owned_files, audit.total_files), (2, 3))
        self.assertEqual(audit.coverage_percent, 66.67)
        self.assertEqual(audit_codeowners("", ["a"]).coverage_percent, 0.0)
        self.assertEqual(audit_codeowners("* @a\n", ["a"]).coverage_percent, 100.0)
        self.assertEqual(audit_codeowners("", []).coverage_percent, 100.0)

    def test_coverage_never_rounds_up_to_complete(self) -> None:
        files = ["gap", *(f"src/{index}" for index in range(30000))]
        self.assertEqual(audit_codeowners("/src/ @src\n", files).coverage_percent, 99.99)

    def test_rejects_paths_outside_repository(self) -> None:
        for path in ("../x", "/etc/passwd", ""):
            with self.assertRaises(ValueError):
                audit_codeowners("* @a\n", [path])


if __name__ == "__main__":
    unittest.main()
