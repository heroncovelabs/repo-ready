import unittest

from repo_ready.codeowners_audit_d26o8a_145 import (
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    matches,
    parse_rules,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_rules(content), path)


def dead_lines(content: str, files: list[str]) -> list[tuple[int, tuple[int, ...]]]:
    return [(dead.rule.line, dead.shadowed_by) for dead in audit_coverage(content, files).dead_rules]


class TestParse(unittest.TestCase):
    def test_comments_and_blank_lines(self) -> None:
        content = (
            "\ufeff# heading\r\n\r\n*.py @py  # trailing @nobody\r\n"
            "   # indented\n\tdocs/ @org/docs dev@example.com\n/empty\n"
        )
        self.assertEqual(
            parse_rules(content),
            (
                OwnerRule(3, "*.py", ("@py",)),
                OwnerRule(5, "docs/", ("@org/docs", "dev@example.com")),
                OwnerRule(6, "/empty", ()),
            ),
        )

    def test_escaped_space_belongs_to_pattern(self) -> None:
        content = "/my\\ docs/ @docs\n"
        self.assertEqual(parse_rules(content)[0].pattern, "/my\\ docs/")
        self.assertEqual(owners_of(content, "my docs/a.md"), ("@docs",))

    def test_empty_content(self) -> None:
        self.assertEqual(parse_rules(""), ())


class TestMatching(unittest.TestCase):
    def check(self, pattern: str, hits: tuple[str, ...], misses: tuple[str, ...]) -> None:
        for path in hits:
            self.assertTrue(matches(pattern, path), (pattern, path))
        for path in misses:
            self.assertFalse(matches(pattern, path), (pattern, path))

    def test_unanchored_patterns_match_at_any_depth(self) -> None:
        self.check("*.js", ("a.js", "x/y/a.js"), ("a.jsx", "a_js"))
        self.check("apps/", ("apps/a", "x/apps/y/a"), ("apps", "myapps/a"))
        self.check("Makefile", ("Makefile", "x/Makefile"), ("Makefile.in", "makefile"))

    def test_anchored_patterns_match_only_from_root(self) -> None:
        self.check("/*.js", ("a.js",), ("x/a.js",))
        self.check("/docs/", ("docs/a", "docs/x/a"), ("docs", "x/docs/a"))
        self.check("build/logs", ("build/logs", "build/logs/a"), ("x/build/logs/a",))

    def test_directory_prefix_ends_on_segment_boundary(self) -> None:
        self.check("/doc", ("doc", "doc/a"), ("docs/a", "docs"))

    def test_single_star_and_question_mark_stay_in_segment(self) -> None:
        self.check("*", ("a", "x/y/a"), ())
        self.check("/*", ("a",), ("x/a",))
        self.check("docs/*", ("docs/a",), ("docs/x/a", "x/docs/a"))
        self.check("/apps/*/src/", ("apps/x/src/a",), ("apps/src/a", "apps/x/y/src/a"))
        self.check("/v?.txt", ("v1.txt",), ("v.txt", "v10.txt"))

    def test_double_star_spans_directories(self) -> None:
        self.check("**", ("a", "x/a"), ())
        self.check("**/logs", ("logs/a", "x/y/logs/a"), ("catalogs/a",))
        self.check("/src/**", ("src/a", "src/x/y/a"), ("src", "lib/src/a"))
        self.check("a/**/b", ("a/b", "a/x/y/b"), ("a/xb", "b"))

    def test_regex_characters_are_literal(self) -> None:
        self.check("/a+(b).c", ("a+(b).c",), ("aab.c", "a+(b)xc"))
        self.check("/a\\*b", ("a*b",), ("axb",))

    def test_root_slash_matches_nothing(self) -> None:
        self.check("/", (), ("a", "x/a"))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web @org/ui\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "lib/a.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/a.js"), ("@web", "@org/ui"))

    def test_later_general_rule_beats_earlier_specific_rule(self) -> None:
        self.assertEqual(owners_of("/web/a.js @web\n* @all\n", "web/a.js"), ("@all",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        self.assertEqual(owners_of("* @all\n/vendor/\n", "vendor/a.c"), ())

    def test_invalid_lines_are_skipped(self) -> None:
        for line in ("*.md @docs nobody", "!*.md @docs", "*.m[d] @docs", "\\#a.md @docs"):
            self.assertEqual(owners_of(f"* @all\n{line}\n", "#a.md"), ("@all",), line)


class TestDeadRules(unittest.TestCase):
    def test_rule_overridden_for_every_file(self) -> None:
        content = "/src/ @src\n/src/a/ @a\n/src/b/ @b\n"
        self.assertEqual(dead_lines(content, ["src/a/x", "src/b/x"]), [(1, (2, 3))])

    def test_rule_winning_once_is_alive(self) -> None:
        content = "/src/ @src\n/src/a/ @a\n"
        self.assertEqual(dead_lines(content, ["src/a/x", "src/x"]), [])

    def test_duplicate_and_catch_all_shadow_without_matching_files(self) -> None:
        self.assertEqual(dead_lines("/a/ @x\n/a/ @y\n", []), [(1, (2,))])
        self.assertEqual(dead_lines("/a/ @x\n* @y\n", ["b"]), [(1, (2,))])

    def test_unmatched_rule_is_not_dead(self) -> None:
        self.assertEqual(dead_lines("* @all\n/gone/ @x\n", ["a"]), [])

    def test_invalid_rule_neither_shadows_nor_is_dead(self) -> None:
        self.assertEqual(dead_lines("* bad\n*.py @py\n* nobody\n", ["a.py"]), [])


class TestAudit(unittest.TestCase):
    def test_unowned_files(self) -> None:
        audit = audit_coverage("*.py @py\n/vendor/\n", ["z.md", "vendor/a.py", "a.py"])
        self.assertEqual(audit.unowned, ("vendor/a.py", "z.md"))
        self.assertEqual(audit.owners, {"a.py": ("@py",), "vendor/a.py": (), "z.md": ()})
        self.assertFalse(audit.ok)

    def test_invalid_owners_and_patterns(self) -> None:
        audit = audit_coverage("* @ok\n*.md @a bad @org/\n!x @a\n", ["a.md"])
        self.assertEqual(
            audit.invalid_owners,
            (InvalidOwner(2, "*.md", "bad"), InvalidOwner(2, "*.md", "@org/")),
        )
        self.assertEqual([rule.line for rule in audit.invalid_patterns], [3])
        self.assertEqual(audit.owner_file_counts, {"@ok": 1})
        self.assertFalse(audit.ok)

    def test_owner_handle_syntax(self) -> None:
        valid = ("@octo-cat", "@org/team_x", "dev@example.com", "@mona-cat_acme")
        invalid = ("octocat", "@", "@-a", "@a_", "@_a", "@org/", "a@b", "@" + "a" * 36 + "_acme")
        rule = OwnerRule(1, "*", valid + invalid)
        self.assertEqual(rule.invalid_owners, invalid)

    def test_counts_and_coverage_are_deterministic(self) -> None:
        content = "*.py @z @a @z\n/docs/ @a\n"
        files = ["b.py", "docs/x", "./b.py", "a.py", "c.txt", "d.txt", "e.txt"]
        audit = audit_coverage(content, files)
        self.assertEqual(list(audit.owner_file_counts.items()), [("@a", 3), ("@z", 2)])
        self.assertEqual((audit.owned_files, audit.total_files), (3, 6))
        self.assertEqual(audit.coverage_percent, 50.0)
        reordered = audit_coverage(content, reversed(files))
        self.assertEqual(reordered, audit)
        self.assertEqual(list(reordered.owners), list(audit.owners))

    def test_coverage_rounding(self) -> None:
        audit = audit_coverage("/a/ @a\n", ["a/1", "a/2", "b"])
        self.assertEqual(audit.coverage_percent, 66.67)
        nearly = audit_coverage("/a/ @a\n", [f"a/{n}" for n in range(30000)] + ["b"])
        self.assertEqual(nearly.coverage_percent, 99.99)

    def test_full_empty_and_zero_coverage(self) -> None:
        full = audit_coverage("* @all\n", ["a", "x/b"])
        self.assertEqual((full.coverage_percent, full.ok), (100.0, True))
        self.assertEqual(audit_coverage("", []).coverage_percent, 100.0)
        self.assertEqual(audit_coverage("", ["a"]).coverage_percent, 0.0)

    def test_rejects_paths_outside_repository(self) -> None:
        with self.assertRaises(ValueError):
            audit_coverage("* @a\n", ["../x"])


if __name__ == "__main__":
    unittest.main()
