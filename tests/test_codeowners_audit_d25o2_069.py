import unittest

from repo_ready.codeowners_audit_d25o2_069 import (
    audit_coverage,
    effective_owner,
    match_pattern,
    parse_codeowners,
)

SAMPLE = """\
# global default
* @org/core

/docs/ @docs-team   # docs owners
*.md @writer
/src/ @alice
src/secret.py
docs/bad @not_valid
"""


class TestParse(unittest.TestCase):
    def test_comments_and_blank_lines_ignored(self) -> None:
        parsed = parse_codeowners("# only a comment\n\n   \n")
        self.assertEqual(parsed.rules, ())
        self.assertEqual(parsed.invalid_owners, ())

    def test_rule_fields_and_line_numbers(self) -> None:
        parsed = parse_codeowners(SAMPLE)
        self.assertEqual(parsed.rules[0].line, 2)
        self.assertEqual(parsed.rules[0].pattern, "*")
        self.assertEqual(parsed.rules[0].owners, ("@org/core",))
        docs = parsed.rules[1]
        self.assertEqual(docs.line, 4)
        self.assertEqual(docs.pattern, "/docs/")
        self.assertTrue(docs.anchored)
        self.assertTrue(docs.directory)
        self.assertEqual(docs.owners, ("@docs-team",))

    def test_unanchored_and_anchored_flags(self) -> None:
        parsed = parse_codeowners("*.md @writer\n/src/ @alice\nsrc/x.py @bob\n")
        md, src, nested = parsed.rules
        self.assertFalse(md.anchored)
        self.assertFalse(md.directory)
        self.assertTrue(src.anchored)
        self.assertTrue(src.directory)
        self.assertTrue(nested.anchored)
        self.assertFalse(nested.directory)

    def test_pattern_without_owners_is_a_rule(self) -> None:
        parsed = parse_codeowners("/build/\n")
        self.assertEqual(len(parsed.rules), 1)
        self.assertEqual(parsed.rules[0].owners, ())

    def test_invalid_owner_handles_reported_with_line(self) -> None:
        parsed = parse_codeowners(SAMPLE)
        self.assertEqual(parsed.invalid_owners, ((8, "@not_valid"),))

    def test_valid_handle_forms_accepted(self) -> None:
        parsed = parse_codeowners("* @user1 @org/team-a dev@example.com\n")
        self.assertEqual(parsed.invalid_owners, ())

    def test_bare_word_owner_is_invalid(self) -> None:
        parsed = parse_codeowners("* alice\n")
        self.assertEqual(parsed.invalid_owners, ((1, "alice"),))

    def test_non_string_text_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_codeowners(None)  # type: ignore[arg-type]


class TestMatchPattern(unittest.TestCase):
    def test_unanchored_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("*.md", "README.md"))
        self.assertTrue(match_pattern("*.md", "docs/guide/intro.md"))
        self.assertFalse(match_pattern("*.md", "README.txt"))

    def test_unanchored_name_matches_any_segment(self) -> None:
        self.assertTrue(match_pattern("build", "a/build/out.txt"))
        self.assertFalse(match_pattern("build", "a/rebuild/out.txt"))

    def test_anchored_only_matches_from_root(self) -> None:
        self.assertTrue(match_pattern("/docs/", "docs/index.md"))
        self.assertFalse(match_pattern("/docs/", "pkg/docs/index.md"))

    def test_slash_inside_pattern_anchors(self) -> None:
        self.assertTrue(match_pattern("src/secret.py", "src/secret.py"))
        self.assertFalse(match_pattern("src/secret.py", "lib/src/secret.py"))

    def test_star_does_not_cross_segments(self) -> None:
        self.assertTrue(match_pattern("/src/*.py", "src/a.py"))
        self.assertFalse(match_pattern("/src/*.py", "src/sub/a.py"))

    def test_double_star_crosses_segments(self) -> None:
        self.assertTrue(match_pattern("/src/**/x.py", "src/x.py"))
        self.assertTrue(match_pattern("/src/**/x.py", "src/a/b/x.py"))
        self.assertFalse(match_pattern("/src/**/x.py", "other/x.py"))

    def test_question_mark_matches_one_char(self) -> None:
        self.assertTrue(match_pattern("file?.txt", "dir/file1.txt"))
        self.assertFalse(match_pattern("file?.txt", "dir/file12.txt"))

    def test_directory_pattern_matches_contents(self) -> None:
        self.assertTrue(match_pattern("/docs/", "docs/a/b.md"))
        self.assertFalse(match_pattern("/docs/", "docsx/a.md"))

    def test_invalid_arguments_rejected(self) -> None:
        with self.assertRaises(TypeError):
            match_pattern(1, "a")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            match_pattern("", "a")
        with self.assertRaises(ValueError):
            match_pattern("*", "")
        with self.assertRaises(ValueError):
            match_pattern("*", "/abs/path")


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        parsed = parse_codeowners("* @org/core\n*.md @writer\n/docs/ @docs-team\n")
        self.assertEqual(effective_owner(parsed, "docs/x.md"), ("@docs-team",))
        self.assertEqual(effective_owner(parsed, "README.md"), ("@writer",))
        self.assertEqual(effective_owner(parsed, "app.py"), ("@org/core",))

    def test_later_rule_overrides_earlier_even_if_less_specific(self) -> None:
        parsed = parse_codeowners("/docs/ @docs-team\n* @everyone\n")
        self.assertEqual(effective_owner(parsed, "docs/a.md"), ("@everyone",))

    def test_empty_owner_rule_clears_ownership(self) -> None:
        parsed = parse_codeowners("* @org/core\n/vendor/\n")
        self.assertEqual(effective_owner(parsed, "vendor/lib.py"), ())
        self.assertEqual(effective_owner(parsed, "src/app.py"), ("@org/core",))

    def test_no_match_means_unowned(self) -> None:
        parsed = parse_codeowners("/src/ @alice\n")
        self.assertEqual(effective_owner(parsed, "README.md"), ())


class TestAudit(unittest.TestCase):
    def setUp(self) -> None:
        self.parsed = parse_codeowners(
            "* @org/core\n"
            "*.md @writer\n"
            "/docs/ @docs-team\n"
            "/vendor/\n"
            "*.md @writer\n"
            "bad @no_pe\n"
        )

    def test_full_audit_result(self) -> None:
        files = ["README.md", "docs/a.md", "src/app.py", "vendor/x.py", "src/app.py"]
        result = audit_coverage(self.parsed, files)
        self.assertEqual(result["total_files"], 4)
        self.assertEqual(result["owned_files"], 3)
        self.assertEqual(result["unowned"], ["vendor/x.py"])
        # docs/a.md matches /docs/ (line 3) but the later *.md (line 5) wins.
        self.assertEqual(
            result["owner_counts"],
            {"@org/core": 1, "@writer": 2},
        )
        self.assertEqual(result["coverage_percent"], 75.0)
        # Line 2 (*.md) is shadowed by the identical pattern on line 5.
        self.assertEqual(result["dead_rule_lines"], [2])
        self.assertEqual(result["invalid_owners"], [{"line": 6, "owner": "@no_pe"}])

    def test_dead_rule_detection(self) -> None:
        parsed = parse_codeowners("*.py @a\n*.py @b\n/x/ @c\n")
        self.assertEqual(audit_coverage(parsed, [])["dead_rule_lines"], [1])

    def test_catch_all_shadows_earlier_rules(self) -> None:
        parsed = parse_codeowners("/docs/ @a\n*.md @b\n* @c\n")
        self.assertEqual(audit_coverage(parsed, [])["dead_rule_lines"], [1, 2])

    def test_anchored_star_does_not_shadow_earlier_rules(self) -> None:
        parsed = parse_codeowners("*.md @a\n/* @b\n")
        self.assertEqual(audit_coverage(parsed, [])["dead_rule_lines"], [])

    def test_unowned_files_detected(self) -> None:
        parsed = parse_codeowners("/src/ @alice\n")
        result = audit_coverage(parsed, ["src/a.py", "README.md", "README.md"])
        self.assertEqual(result["unowned"], ["README.md"])
        self.assertEqual(result["owned_files"], 1)
        self.assertEqual(result["coverage_percent"], 50.0)

    def test_empty_file_list_is_full_coverage(self) -> None:
        result = audit_coverage(parse_codeowners("* @a\n"), [])
        self.assertEqual(result["total_files"], 0)
        self.assertEqual(result["owned_files"], 0)
        self.assertEqual(result["unowned"], [])
        self.assertEqual(result["owner_counts"], {})
        self.assertEqual(result["coverage_percent"], 100.0)

    def test_coverage_rounded_to_two_decimals(self) -> None:
        parsed = parse_codeowners("/a/ @x\n")
        files = ["a/1", "b/1", "b/2"]
        self.assertEqual(audit_coverage(parsed, files)["coverage_percent"], 33.33)

    def test_owner_counts_sorted_and_deterministic(self) -> None:
        parsed = parse_codeowners("* @zed @alpha\n")
        result = audit_coverage(parsed, ["b.py", "a.py"])
        self.assertEqual(list(result["owner_counts"]), ["@alpha", "@zed"])
        self.assertEqual(result["owner_counts"], {"@alpha": 2, "@zed": 2})

    def test_invalid_inputs_rejected(self) -> None:
        parsed = parse_codeowners("* @a\n")
        with self.assertRaises(TypeError):
            audit_coverage("not parsed", [])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            audit_coverage(parsed, [1])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            audit_coverage(parsed, [""])


if __name__ == "__main__":
    unittest.main()
