import unittest

from repo_ready.codeowners_audit_d25o6a_133 import (
    CodeownersFile,
    audit_codeowners,
    owners_for_path,
    parse_codeowners,
    pattern_matches,
)


def _rule(text: str, index: int = 0):
    return parse_codeowners(text).rules[index]


class TestParse(unittest.TestCase):
    def test_comments_and_blank_lines_ignored(self) -> None:
        parsed = parse_codeowners("# header\n\n   # indented comment\n*.py @alice\n")
        self.assertEqual(len(parsed.rules), 1)
        self.assertEqual(parsed.rules[0].line_no, 4)
        self.assertEqual(parsed.rules[0].owners, ("@alice",))

    def test_inline_comment_stripped(self) -> None:
        parsed = parse_codeowners("src/ @alice # the source tree\n")
        rule = parsed.rules[0]
        self.assertEqual(rule.pattern, "src")
        self.assertEqual(rule.owners, ("@alice",))
        self.assertTrue(rule.directory_only)
        self.assertFalse(rule.anchored)

    def test_anchored_and_directory_flags(self) -> None:
        self.assertTrue(_rule("/docs/ @d\n").anchored)
        self.assertTrue(_rule("/docs/ @d\n").directory_only)
        self.assertTrue(_rule("docs/guide.md @d\n").anchored)
        self.assertFalse(_rule("docs/guide.md @d\n").directory_only)
        self.assertFalse(_rule("*.md @d\n").anchored)

    def test_rule_without_owners_is_valid(self) -> None:
        rule = _rule("vendor/\n")
        self.assertEqual(rule.owners, ())

    def test_invalid_owner_reported_with_line(self) -> None:
        parsed = parse_codeowners("*.py @alice bad-owner\n\n/x @org/team nope@\n")
        self.assertEqual(parsed.rules[0].owners, ("@alice",))
        self.assertEqual(parsed.rules[1].owners, ("@org/team",))
        self.assertEqual(
            parsed.invalid_owners, ((1, "bad-owner"), (3, "nope@"))
        )

    def test_email_owner_is_valid(self) -> None:
        parsed = parse_codeowners("*.md dev@example.com\n")
        self.assertEqual(parsed.rules[0].owners, ("dev@example.com",))
        self.assertEqual(parsed.invalid_owners, ())

    def test_empty_text_gives_no_rules(self) -> None:
        self.assertEqual(parse_codeowners(""), CodeownersFile(rules=(), invalid_owners=()))

    def test_negated_pattern_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_codeowners("*.py @a\n!keep.py @b\n")

    def test_root_only_pattern_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_codeowners("/ @a\n")

    def test_non_string_text_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_codeowners(None)  # type: ignore[arg-type]


class TestPatternMatching(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        rule = _rule("*.js @web\n")
        self.assertTrue(pattern_matches(rule, "a.js"))
        self.assertTrue(pattern_matches(rule, "a/b/c.js"))
        self.assertFalse(pattern_matches(rule, "c.jsx"))

    def test_anchored_pattern_only_matches_from_root(self) -> None:
        rule = _rule("/build @ops\n")
        self.assertTrue(pattern_matches(rule, "build"))
        self.assertTrue(pattern_matches(rule, "build/out.txt"))
        self.assertFalse(pattern_matches(rule, "src/build"))
        self.assertFalse(pattern_matches(rule, "builder"))

    def test_unanchored_directory_matches_nested_directory(self) -> None:
        rule = _rule("docs/ @d\n")
        self.assertTrue(pattern_matches(rule, "docs/x.md"))
        self.assertTrue(pattern_matches(rule, "a/docs/x.md"))
        self.assertFalse(pattern_matches(rule, "docs"))
        self.assertFalse(pattern_matches(rule, "mydocs/x.md"))

    def test_path_with_slash_is_anchored(self) -> None:
        rule = _rule("src/app.py @a\n")
        self.assertTrue(pattern_matches(rule, "src/app.py"))
        self.assertFalse(pattern_matches(rule, "pkg/src/app.py"))

    def test_star_does_not_cross_directories(self) -> None:
        rule = _rule("/src/*.py @a\n")
        self.assertTrue(pattern_matches(rule, "src/a.py"))
        self.assertFalse(pattern_matches(rule, "src/x/a.py"))

    def test_question_mark_matches_one_character(self) -> None:
        rule = _rule("file?.txt @a\n")
        self.assertTrue(pattern_matches(rule, "file1.txt"))
        self.assertFalse(pattern_matches(rule, "file12.txt"))

    def test_double_star_middle_matches_zero_or_more_directories(self) -> None:
        rule = _rule("/docs/**/*.md @a\n")
        self.assertTrue(pattern_matches(rule, "docs/a.md"))
        self.assertTrue(pattern_matches(rule, "docs/x/y/a.md"))
        self.assertFalse(pattern_matches(rule, "other/a.md"))

    def test_trailing_double_star_matches_everything_below(self) -> None:
        rule = _rule("/src/** @a\n")
        self.assertTrue(pattern_matches(rule, "src/a/b/c.py"))
        self.assertFalse(pattern_matches(rule, "lib/a.py"))

    def test_dot_is_literal(self) -> None:
        rule = _rule("a.b @a\n")
        self.assertTrue(pattern_matches(rule, "a.b"))
        self.assertFalse(pattern_matches(rule, "axb"))

    def test_leading_dot_slash_and_slash_are_normalised(self) -> None:
        rule = _rule("/src/a.py @a\n")
        self.assertTrue(pattern_matches(rule, "./src/a.py"))
        self.assertTrue(pattern_matches(rule, "/src/a.py"))

    def test_invalid_paths_rejected(self) -> None:
        rule = _rule("*.py @a\n")
        for bad in ("", "./", "docs/"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    pattern_matches(rule, bad)
        with self.assertRaises(TypeError):
            pattern_matches(rule, None)  # type: ignore[arg-type]


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        parsed = parse_codeowners("* @everyone\n*.py @py\n/src/ @src\n")
        self.assertEqual(owners_for_path(parsed, "src/app.py"), ("@src",))
        self.assertEqual(owners_for_path(parsed, "tool.py"), ("@py",))
        self.assertEqual(owners_for_path(parsed, "README.md"), ("@everyone",))

    def test_later_rule_without_owners_unowns_path(self) -> None:
        parsed = parse_codeowners("* @team\n/vendor/ \n")
        self.assertEqual(owners_for_path(parsed, "vendor/lib.c"), ())
        self.assertEqual(owners_for_path(parsed, "main.c"), ("@team",))

    def test_no_matching_rule_gives_no_owners(self) -> None:
        parsed = parse_codeowners("/docs/ @docs\n")
        self.assertEqual(owners_for_path(parsed, "src/a.py"), ())

    def test_anchored_rule_does_not_shadow_nested_path(self) -> None:
        parsed = parse_codeowners("* @all\n/build/ @ops\n")
        self.assertEqual(owners_for_path(parsed, "pkg/build/x.o"), ("@all",))
        self.assertEqual(owners_for_path(parsed, "build/x.o"), ("@ops",))


class TestAudit(unittest.TestCase):
    def test_counts_coverage_and_unowned(self) -> None:
        parsed = parse_codeowners(
            "* @everyone\n"
            "*.py @py\n"
            "/docs/ @docs\n"
            "/vendor/ \n"
        )
        files = ["src/a.py", "docs/x.md", "README.md", "vendor/lib.c", "b.py"]
        result = audit_codeowners(parsed, files)
        self.assertEqual(result["total_files"], 5)
        self.assertEqual(result["owned_files"], 4)
        self.assertEqual(result["unowned"], ["vendor/lib.c"])
        self.assertEqual(
            result["owner_counts"], {"@docs": 1, "@everyone": 1, "@py": 2}
        )
        self.assertEqual(result["coverage_percent"], 80.0)
        self.assertEqual(result["dead_rules"], [])
        self.assertEqual(result["invalid_owners"], [])

    def test_duplicates_counted_once_and_sorted(self) -> None:
        parsed = parse_codeowners("* @a\n")
        result = audit_codeowners(parsed, ["z.txt", "a.txt", "z.txt"])
        self.assertEqual(result["total_files"], 2)
        self.assertEqual(result["owner_counts"], {"@a": 2})

    def test_coverage_rounds_to_two_decimals(self) -> None:
        parsed = parse_codeowners("/a.txt @a\n")
        files = ["a.txt", "b.txt", "c.txt"]
        result = audit_codeowners(parsed, files)
        self.assertEqual(result["coverage_percent"], 33.33)

    def test_effective_owners_per_file(self) -> None:
        parsed = parse_codeowners("* @everyone\n*.py @py\n/vendor/ \n")
        result = audit_codeowners(parsed, ["vendor/lib.c", "b.py", "README.md"])
        self.assertEqual(
            result["effective_owners"],
            {
                "README.md": ("@everyone",),
                "b.py": ("@py",),
                "vendor/lib.c": (),
            },
        )
        self.assertEqual(list(result["effective_owners"]), ["README.md", "b.py", "vendor/lib.c"])

    def test_empty_file_list_is_fully_covered(self) -> None:
        parsed = parse_codeowners("* @a\n")
        result = audit_codeowners(parsed, [])
        self.assertEqual(result["total_files"], 0)
        self.assertEqual(result["owned_files"], 0)
        self.assertEqual(result["coverage_percent"], 100.0)
        self.assertEqual(result["unowned"], [])

    def test_all_unowned_gives_zero_percent(self) -> None:
        parsed = parse_codeowners("/only/ @a\n")
        result = audit_codeowners(parsed, ["x.txt"])
        self.assertEqual(result["coverage_percent"], 0.0)
        self.assertEqual(result["unowned"], ["x.txt"])
        self.assertEqual(result["owner_counts"], {})

    def test_dead_rule_shadowed_by_later_rule(self) -> None:
        parsed = parse_codeowners("*.py @early\n/x.py @late\n")
        result = audit_codeowners(parsed, ["x.py"])
        self.assertEqual(
            result["dead_rules"],
            [{"line": 1, "pattern": "*.py", "reason": "shadowed"}],
        )
        self.assertEqual(result["owner_counts"], {"@late": 1})

    def test_dead_rule_that_matches_no_file(self) -> None:
        parsed = parse_codeowners("/gone/ @old\n* @new\n")
        result = audit_codeowners(parsed, ["a.txt"])
        self.assertEqual(
            result["dead_rules"],
            [{"line": 1, "pattern": "gone", "reason": "no-match"}],
        )

    def test_rule_that_wins_is_not_dead(self) -> None:
        parsed = parse_codeowners("* @all\n/a.txt @a\n")
        result = audit_codeowners(parsed, ["a.txt", "b.txt"])
        self.assertEqual(result["dead_rules"], [])

    def test_invalid_owners_reported(self) -> None:
        parsed = parse_codeowners("* @ok bad\n/x @team/\n")
        result = audit_codeowners(parsed, ["x"])
        self.assertEqual(
            result["invalid_owners"],
            [{"line": 1, "owner": "bad"}, {"line": 2, "owner": "@team/"}],
        )

    def test_invalid_inputs_rejected(self) -> None:
        parsed = parse_codeowners("* @a\n")
        with self.assertRaises(TypeError):
            audit_codeowners("not parsed", ["a"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            audit_codeowners(parsed, "a.txt")
        with self.assertRaises(ValueError):
            audit_codeowners(parsed, ["dir/"])
        self.assertIsInstance(parsed, CodeownersFile)


if __name__ == "__main__":
    unittest.main()
