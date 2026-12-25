import unittest

from repo_ready.codeowners_audit_d25o2_157 import (
    audit_codeowners,
    is_valid_owner,
    match_pattern,
    normalize_path,
    parse_codeowners,
    resolve_file_owners,
    resolve_owners,
)


class TestParse(unittest.TestCase):
    def test_comments_and_blank_lines_skipped_with_line_numbers(self) -> None:
        text = "# header\n\n*.py @py-team\n   \n# note\ndocs/ @docs\n"
        rules = parse_codeowners(text)
        self.assertEqual(
            [(r.line, r.pattern, r.owners) for r in rules],
            [(3, "*.py", ("@py-team",)), (6, "docs/", ("@docs",))],
        )

    def test_inline_comment_ends_owner_list(self) -> None:
        rules = parse_codeowners("*.md @alice # docs only @bob\n")
        self.assertEqual(rules[0].owners, ("@alice",))

    def test_escaped_hash_pattern_is_kept(self) -> None:
        rules = parse_codeowners("\\#special @alice\n")
        self.assertEqual(rules[0].pattern, "\\#special")

    def test_pattern_without_owners(self) -> None:
        rules = parse_codeowners("build/\n")
        self.assertEqual(rules[0].owners, ())

    def test_empty_text_has_no_rules(self) -> None:
        self.assertEqual(parse_codeowners(""), ())

    def test_non_string_text_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_codeowners(None)  # type: ignore[arg-type]


class TestOwnerValidation(unittest.TestCase):
    def test_valid_handles(self) -> None:
        for token in ("@alice", "@my-user", "@org/team-name", "dev@example.com"):
            with self.subTest(token=token):
                self.assertTrue(is_valid_owner(token))

    def test_invalid_handles(self) -> None:
        for token in (
            "alice",
            "@",
            "@-bad",
            "@bad-",
            "@double--hyphen",
            "@org/",
            "@/team",
            "not an email",
            "a@b",
        ):
            with self.subTest(token=token):
                self.assertFalse(is_valid_owner(token))

    def test_username_length_boundary(self) -> None:
        self.assertTrue(is_valid_owner("@" + "a" * 39))
        self.assertFalse(is_valid_owner("@" + "a" * 40))

    def test_non_string_is_invalid(self) -> None:
        self.assertFalse(is_valid_owner(None))
        self.assertFalse(is_valid_owner(42))


class TestPathNormalisation(unittest.TestCase):
    def test_leading_dot_slash_removed(self) -> None:
        self.assertEqual(normalize_path("./src/a.py"), "src/a.py")

    def test_malformed_paths_rejected(self) -> None:
        for bad in ("", "./", "/abs/path", "a//b", "a/"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    normalize_path(bad)

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            normalize_path(3)  # type: ignore[arg-type]


class TestMatching(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("*.py", "a.py"))
        self.assertTrue(match_pattern("*.py", "src/pkg/a.py"))
        self.assertFalse(match_pattern("*.py", "a.pyc"))

    def test_unanchored_directory_matches_at_any_depth(self) -> None:
        self.assertTrue(match_pattern("docs", "docs/index.md"))
        self.assertTrue(match_pattern("docs", "pkg/docs/index.md"))
        self.assertFalse(match_pattern("docs", "mydocs/index.md"))

    def test_anchored_with_leading_slash(self) -> None:
        self.assertTrue(match_pattern("/build", "build/out.txt"))
        self.assertFalse(match_pattern("/build", "src/build/out.txt"))

    def test_anchored_with_inner_slash(self) -> None:
        self.assertTrue(match_pattern("docs/api", "docs/api/x.md"))
        self.assertFalse(match_pattern("docs/api", "src/docs/api/x.md"))

    def test_trailing_slash_is_directory_only(self) -> None:
        self.assertTrue(match_pattern("logs/", "logs/app/run.log"))
        self.assertFalse(match_pattern("logs/", "logs"))
        self.assertFalse(match_pattern("logs/", "logs.txt"))

    def test_single_star_does_not_cross_slash(self) -> None:
        self.assertTrue(match_pattern("docs/*", "docs/a.md"))
        self.assertFalse(match_pattern("docs/*", "docs/sub/a.md"))

    def test_question_mark_matches_one_non_slash_char(self) -> None:
        self.assertTrue(match_pattern("file?.txt", "file1.txt"))
        self.assertFalse(match_pattern("file?.txt", "file12.txt"))
        self.assertFalse(match_pattern("a?b", "a/b"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(match_pattern("**/logs", "a/b/logs/x.txt"))
        self.assertTrue(match_pattern("/apps/**", "apps/x/y.py"))
        self.assertTrue(match_pattern("/apps/**/z.py", "apps/z.py"))
        self.assertTrue(match_pattern("/apps/**/z.py", "apps/q/r/z.py"))

    def test_escaped_hash_pattern_matches_literal_hash(self) -> None:
        self.assertTrue(match_pattern("\\#notes", "#notes"))

    def test_empty_body_never_matches(self) -> None:
        self.assertFalse(match_pattern("/", "a.py"))


class TestResolve(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        rules = parse_codeowners("* @default\n*.py @py\n/src/ @src\n")
        self.assertEqual(resolve_owners(rules, "src/app.py"), ("@src",))
        self.assertEqual(resolve_owners(rules, "tools/app.py"), ("@py",))
        self.assertEqual(resolve_owners(rules, "README.md"), ("@default",))

    def test_later_rule_overrides_even_when_less_specific(self) -> None:
        rules = parse_codeowners("/src/ @src\n* @everyone\n")
        self.assertEqual(resolve_owners(rules, "src/a.py"), ("@everyone",))

    def test_empty_owner_rule_unowns_path(self) -> None:
        rules = parse_codeowners("* @team\n/vendor/\n")
        self.assertEqual(resolve_owners(rules, "vendor/lib.c"), ())
        self.assertEqual(resolve_owners(rules, "app.c"), ("@team",))

    def test_invalid_rule_is_ignored(self) -> None:
        rules = parse_codeowners("* @team\n*.py alice\n")
        self.assertEqual(resolve_owners(rules, "x.py"), ("@team",))

    def test_no_matching_rule_is_unowned(self) -> None:
        rules = parse_codeowners("/docs/ @docs\n")
        self.assertEqual(resolve_owners(rules, "src/a.py"), ())

    def test_malformed_path_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve_owners(parse_codeowners("* @a\n"), "")


class TestResolveFileOwners(unittest.TestCase):
    def test_maps_each_distinct_path_to_its_owners(self) -> None:
        rules = parse_codeowners("* @default\n*.py @py\n/vendor/\n")
        result = resolve_file_owners(rules, ["vendor/lib.c", "a.py", "./a.py", "README.md"])
        self.assertEqual(
            result,
            {
                "README.md": ("@default",),
                "a.py": ("@py",),
                "vendor/lib.c": (),
            },
        )
        self.assertEqual(list(result), ["README.md", "a.py", "vendor/lib.c"])

    def test_empty_file_list_gives_empty_mapping(self) -> None:
        self.assertEqual(resolve_file_owners(parse_codeowners("* @a\n"), []), {})

    def test_string_and_bad_paths_rejected(self) -> None:
        rules = parse_codeowners("* @a\n")
        with self.assertRaises(TypeError):
            resolve_file_owners(rules, "a.py")
        with self.assertRaises(TypeError):
            resolve_file_owners(rules, [None])
        with self.assertRaises(ValueError):
            resolve_file_owners(rules, ["a//b"])


class TestAudit(unittest.TestCase):
    TEXT = (
        "# owners\n"
        "* @everyone\n"
        "*.py @py-team\n"
        "/docs/ @docs\n"
        "/vendor/\n"
        "/unused/ @ghost\n"
        "*.md alice\n"
    )
    PATHS = [
        "README.md",
        "src/app.py",
        "docs/index.md",
        "vendor/lib.c",
        "tools/run.py",
        "src/app.py",
    ]

    def test_counts_coverage_and_unowned(self) -> None:
        result = audit_codeowners(self.TEXT, self.PATHS)
        self.assertEqual(result["files"], 5)
        self.assertEqual(result["owned"], 4)
        self.assertEqual(result["unowned"], 1)
        self.assertEqual(result["coverage_percent"], 80.0)
        self.assertEqual(result["unowned_paths"], ["vendor/lib.c"])
        self.assertFalse(result["ok"])

    def test_owner_counts_are_per_owner_and_sorted(self) -> None:
        result = audit_codeowners(self.TEXT, self.PATHS)
        self.assertEqual(
            result["owner_counts"],
            {"@docs": 1, "@everyone": 1, "@py-team": 2},
        )
        self.assertEqual(list(result["owner_counts"]), ["@docs", "@everyone", "@py-team"])

    def test_invalid_owner_reported(self) -> None:
        result = audit_codeowners(self.TEXT, self.PATHS)
        self.assertEqual(
            result["invalid_owners"],
            [{"line": 7, "pattern": "*.md", "owner": "alice"}],
        )

    def test_dead_rules_no_match_and_shadowed(self) -> None:
        result = audit_codeowners(self.TEXT, self.PATHS)
        self.assertEqual(
            result["dead_rules"],
            [{"line": 6, "pattern": "/unused/", "reason": "no-match"}],
        )

    def test_shadowed_rule_only_when_all_matches_overridden(self) -> None:
        text = "*.py @a\n/src/*.py @b\n"
        result = audit_codeowners(text, ["src/x.py"])
        self.assertEqual(result["dead_rules"], [{"line": 1, "pattern": "*.py", "reason": "shadowed"}])
        result = audit_codeowners(text, ["src/x.py", "y.py"])
        self.assertEqual(result["dead_rules"], [])

    def test_fully_owned_clean_repo_is_ok(self) -> None:
        result = audit_codeowners("* @team\n", ["a.py", "b/c.md"])
        self.assertTrue(result["ok"])
        self.assertEqual(result["coverage_percent"], 100.0)
        self.assertEqual(result["owner_counts"], {"@team": 2})
        self.assertEqual(result["dead_rules"], [])

    def test_empty_tracked_set_is_full_coverage(self) -> None:
        result = audit_codeowners("* @team\n", [])
        self.assertEqual(result["files"], 0)
        self.assertEqual(result["coverage_percent"], 100.0)
        self.assertEqual(result["owner_counts"], {})
        self.assertEqual(result["dead_rules"], [{"line": 1, "pattern": "*", "reason": "no-match"}])
        self.assertTrue(result["ok"])

    def test_no_rules_leaves_everything_unowned(self) -> None:
        result = audit_codeowners("", ["a.py", "b.py"])
        self.assertEqual(result["owned"], 0)
        self.assertEqual(result["coverage_percent"], 0.0)
        self.assertEqual(result["unowned_paths"], ["a.py", "b.py"])

    def test_coverage_rounded_to_two_decimals(self) -> None:
        result = audit_codeowners("/a @x\n", ["a", "b", "c"])
        self.assertEqual(result["coverage_percent"], 33.33)

    def test_duplicate_paths_counted_once(self) -> None:
        result = audit_codeowners("* @x\n", ["a.py", "./a.py", "a.py"])
        self.assertEqual(result["files"], 1)

    def test_bad_inputs_rejected(self) -> None:
        with self.assertRaises(TypeError):
            audit_codeowners("* @x\n", "a.py")
        with self.assertRaises(TypeError):
            audit_codeowners("* @x\n", [1])
        with self.assertRaises(ValueError):
            audit_codeowners("* @x\n", ["a//b"])


if __name__ == "__main__":
    unittest.main()
