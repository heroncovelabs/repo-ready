import unittest

from repo_ready.codeowners_audit_d25o4_033 import (
    CodeownersError,
    CodeownersRule,
    audit_coverage,
    compile_pattern,
    is_valid_owner,
    parse_codeowners,
    pattern_matches,
    resolve_file_owners,
    resolve_owners,
)

SAMPLE = """\
# global owner
*                 @org/everyone
/docs/            @docs-team
*.py              @py-dev   # python files
/src/core/        @core-lead
src/core/gen/     
*.log
"""


class TestParse(unittest.TestCase):
    def test_comments_and_blank_lines_skipped_and_line_numbers_kept(self) -> None:
        rules = parse_codeowners(SAMPLE)
        self.assertEqual([r.line for r in rules], [2, 3, 4, 5, 6, 7])
        self.assertEqual(rules[2].owners, ("@py-dev",))

    def test_unowning_rule_has_no_owners(self) -> None:
        rules = parse_codeowners(SAMPLE)
        self.assertEqual(rules[4].owners, ())
        self.assertEqual(rules[5].owners, ())

    def test_invalid_owner_handle_rejected_with_line(self) -> None:
        with self.assertRaises(CodeownersError) as ctx:
            parse_codeowners("*.py notanowner\n")
        self.assertIn("line 1", str(ctx.exception))

    def test_non_string_text_rejected(self) -> None:
        with self.assertRaises(CodeownersError):
            parse_codeowners(None)  # type: ignore[arg-type]

    def test_empty_text_gives_no_rules(self) -> None:
        self.assertEqual(parse_codeowners(""), [])


class TestOwnerValidation(unittest.TestCase):
    def test_valid_handles(self) -> None:
        for owner in ("@user", "@org/team", "dev@example.com", "@a-b"):
            with self.subTest(owner=owner):
                self.assertTrue(is_valid_owner(owner))

    def test_invalid_handles(self) -> None:
        for owner in ("user", "@", "@-bad", "@org/", "@/team", "a@b", ""):
            with self.subTest(owner=owner):
                self.assertFalse(is_valid_owner(owner))


class TestPatterns(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("*.py", "a.py"))
        self.assertTrue(pattern_matches("*.py", "x/y/a.py"))
        self.assertFalse(pattern_matches("*.py", "a.pyc"))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        self.assertTrue(pattern_matches("/docs/", "docs/a.md"))
        self.assertFalse(pattern_matches("/docs/", "pkg/docs/a.md"))
        self.assertTrue(pattern_matches("src/core/", "src/core/x.py"))
        self.assertFalse(pattern_matches("src/core/", "other/src/core/x.py"))

    def test_directory_rule_matches_contents_not_plain_file(self) -> None:
        self.assertTrue(pattern_matches("docs/", "docs/deep/file.md"))
        self.assertFalse(pattern_matches("docs/", "docs"))

    def test_question_mark_and_star_stay_in_segment(self) -> None:
        self.assertTrue(pattern_matches("/a?c.txt", "abc.txt"))
        self.assertFalse(pattern_matches("/a?c.txt", "a/c.txt"))
        self.assertFalse(pattern_matches("/a*.txt", "a/b.txt"))

    def test_double_star_spans_segments(self) -> None:
        self.assertTrue(pattern_matches("/logs/**", "logs/x/y.log"))
        self.assertTrue(pattern_matches("a/**/b.txt", "a/b.txt"))
        self.assertTrue(pattern_matches("a/**/b.txt", "a/x/y/b.txt"))
        self.assertFalse(pattern_matches("a/**/b.txt", "c/a/b.txt"))

    def test_leading_slash_is_anchoring_only(self) -> None:
        self.assertEqual(
            pattern_matches("/README.md", "README.md"),
            pattern_matches("README.md", "README.md"),
        )
        self.assertFalse(pattern_matches("/README.md", "sub/README.md"))
        self.assertTrue(pattern_matches("README.md", "sub/README.md"))

    def test_invalid_patterns_rejected(self) -> None:
        for bad in ("", "/", "a//b", "a**b", "a\\b", "/"):
            with self.subTest(bad=bad):
                with self.assertRaises(CodeownersError):
                    compile_pattern(bad)

    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(CodeownersError):
            pattern_matches("*.py", "")


class TestPrecedence(unittest.TestCase):
    def setUp(self) -> None:
        self.rules = parse_codeowners(SAMPLE)

    def test_last_matching_rule_wins(self) -> None:
        self.assertEqual(resolve_owners(self.rules, "lib/a.py"), ("@py-dev",))
        self.assertEqual(resolve_owners(self.rules, "src/core/a.py"), ("@core-lead",))

    def test_later_general_rule_overrides_earlier_specific(self) -> None:
        rules = parse_codeowners("/src/ @a\n*.py @b\n")
        self.assertEqual(resolve_owners(rules, "src/m.py"), ("@b",))

    def test_unowning_rule_clears_ownership(self) -> None:
        self.assertEqual(resolve_owners(self.rules, "debug.log"), ())

    def test_leading_slash_in_path_is_tolerated(self) -> None:
        self.assertEqual(resolve_owners(self.rules, "/docs/a.md"), ("@docs-team",))

    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(CodeownersError):
            resolve_owners(self.rules, "  ")


class TestResolveFileOwners(unittest.TestCase):
    def test_maps_each_file_to_effective_owners_in_sorted_order(self) -> None:
        rules = parse_codeowners("* @all\n/docs/ @docs\n*.log\n")
        result = resolve_file_owners(rules, ["src/x.py", "docs/a.md", "out.log", "docs/a.md"])
        self.assertEqual(
            result,
            {
                "docs/a.md": ("@docs",),
                "out.log": (),
                "src/x.py": ("@all",),
            },
        )
        self.assertEqual(list(result), ["docs/a.md", "out.log", "src/x.py"])

    def test_empty_file_list_gives_empty_mapping(self) -> None:
        self.assertEqual(resolve_file_owners(parse_codeowners("* @all\n"), []), {})

    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(CodeownersError):
            resolve_file_owners(parse_codeowners("* @all\n"), ["a.py", ""])


class TestAudit(unittest.TestCase):
    def test_counts_coverage_unowned_and_dead_rules(self) -> None:
        rules = parse_codeowners(
            "* @everyone\n"
            "*.py @py\n"
            "/src/ @src @py\n"
            "*.md @docs\n"
        )
        files = ["src/a.py", "src/b.txt", "README.md", "x.py", "src/a.py"]
        result = audit_coverage(rules, files)
        self.assertEqual(result["files_total"], 4)
        self.assertEqual(result["owned"], 4)
        self.assertEqual(result["unowned"], [])
        self.assertEqual(result["coverage_pct"], 100.0)
        # Rule 1 ("*") never wins: every file is claimed by a later rule.
        self.assertEqual(result["per_owner"], {"@docs": 1, "@py": 3, "@src": 2})
        self.assertEqual(result["dead_rules"], [1])

    def test_unowned_files_and_percentage(self) -> None:
        rules = parse_codeowners("/docs/ @docs\n")
        files = ["docs/a.md", "src/b.py", "src/c.py", "docs/a.md"]
        result = audit_coverage(rules, files)
        self.assertEqual(result["files_total"], 3)
        self.assertEqual(result["owned"], 1)
        self.assertEqual(result["unowned"], ["src/b.py", "src/c.py"])
        self.assertEqual(result["coverage_pct"], 33.33)
        self.assertEqual(result["per_owner"], {"@docs": 1})
        self.assertEqual(result["dead_rules"], [])

    def test_shadowed_rule_is_dead(self) -> None:
        rules = parse_codeowners("/src/ @old\n/src/ @new\n")
        result = audit_coverage(rules, ["src/x.py"])
        self.assertEqual(result["dead_rules"], [1])
        self.assertEqual(result["per_owner"], {"@new": 1})

    def test_unowning_rule_that_wins_is_not_dead(self) -> None:
        rules = parse_codeowners("* @all\n*.log\n")
        result = audit_coverage(rules, ["out.log"])
        self.assertEqual(result["unowned"], ["out.log"])
        self.assertEqual(result["dead_rules"], [1])
        self.assertEqual(result["coverage_pct"], 0.0)

    def test_empty_file_list_is_fully_covered(self) -> None:
        rules = parse_codeowners("* @all\n")
        result = audit_coverage(rules, [])
        self.assertEqual(result["files_total"], 0)
        self.assertEqual(result["coverage_pct"], 100.0)
        self.assertEqual(result["dead_rules"], [1])

    def test_invalid_owner_reported(self) -> None:
        regex = compile_pattern("*")
        rules = [CodeownersRule(1, "*", ("bad-owner",), regex)]
        result = audit_coverage(rules, ["a.txt"])
        self.assertEqual(result["invalid_owners"], ["bad-owner"])

    def test_empty_path_in_file_list_rejected(self) -> None:
        with self.assertRaises(CodeownersError):
            audit_coverage(parse_codeowners("* @a\n"), ["ok.txt", ""])


if __name__ == "__main__":
    unittest.main()
