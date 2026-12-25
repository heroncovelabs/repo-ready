import unittest

from repo_ready.codeowners_audit_d25o3_033 import (
    Rule,
    audit_codeowners,
    find_shadowed_rules,
    find_unowned,
    is_valid_owner,
    owner_file_counts,
    parse_rules,
    pattern_matches,
    resolve_file_owners,
    resolve_owners,
)


class TestParseRules(unittest.TestCase):
    def test_comments_and_blank_lines_skipped_with_line_numbers(self) -> None:
        content = "# header\n\n*.py @dev  # python\n   # indented comment\n/docs/ @docs\n"
        self.assertEqual(
            parse_rules(content),
            (
                Rule(3, "*.py", ("@dev",)),
                Rule(5, "/docs/", ("@docs",)),
            ),
        )

    def test_rule_without_owners_is_kept(self) -> None:
        self.assertEqual(parse_rules("/build/\n"), (Rule(1, "/build/", ()),))

    def test_escaped_hash_pattern_is_a_pattern(self) -> None:
        self.assertEqual(parse_rules("\\#notes @dev\n"), (Rule(1, "\\#notes", ("@dev",)),))

    def test_empty_content_has_no_rules(self) -> None:
        self.assertEqual(parse_rules(""), ())

    def test_non_string_content_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_rules(None)  # type: ignore[arg-type]


class TestOwnerValidation(unittest.TestCase):
    def test_valid_handles(self) -> None:
        for token in ("@dev", "@org/team-name", "a.b+c@example.com", "@a-b"):
            with self.subTest(token=token):
                self.assertTrue(is_valid_owner(token))

    def test_invalid_handles(self) -> None:
        for token in ("dev", "@-dev", "@dev-", "@a--b", "@", "@org/", "x@y", "@" + "a" * 40):
            with self.subTest(token=token):
                self.assertFalse(is_valid_owner(token))

    def test_rule_reports_invalid_owners(self) -> None:
        rule = parse_rules("*.md dev @ok\n")[0]
        self.assertEqual(rule.invalid_owners, ("dev",))
        self.assertFalse(rule.is_valid)


class TestPatternMatching(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("*.js", "a.js"))
        self.assertTrue(pattern_matches("*.js", "src/deep/a.js"))
        self.assertFalse(pattern_matches("*.js", "a.jsx"))

    def test_anchored_pattern_only_matches_at_root(self) -> None:
        self.assertTrue(pattern_matches("/build/", "build/out.txt"))
        self.assertFalse(pattern_matches("/build/", "src/build/out.txt"))
        self.assertTrue(pattern_matches("docs/guide.md", "docs/guide.md"))
        self.assertFalse(pattern_matches("docs/guide.md", "x/docs/guide.md"))

    def test_directory_pattern_matches_contents_at_any_depth(self) -> None:
        self.assertTrue(pattern_matches("docs/", "docs/a/b.md"))
        self.assertTrue(pattern_matches("docs", "x/docs/a.md"))
        self.assertFalse(pattern_matches("docs/", "mydocs/a.md"))
        self.assertFalse(pattern_matches("docs/", "docs"))

    def test_star_segment_matches_direct_children_only(self) -> None:
        self.assertTrue(pattern_matches("docs/*", "docs/a.md"))
        self.assertFalse(pattern_matches("docs/*", "docs/a/b.md"))

    def test_double_star_spans_directories(self) -> None:
        self.assertTrue(pattern_matches("**/logs", "logs"))
        self.assertTrue(pattern_matches("**/logs", "a/b/logs/x.txt"))
        self.assertTrue(pattern_matches("doc/**", "doc/a/b.md"))
        self.assertFalse(pattern_matches("doc/**", "doc"))

    def test_question_mark_matches_one_non_slash_char(self) -> None:
        self.assertTrue(pattern_matches("?.txt", "a.txt"))
        self.assertFalse(pattern_matches("?.txt", "ab.txt"))
        self.assertFalse(pattern_matches("a?b", "a/b"))

    def test_escaped_hash_pattern_matches_literal_hash(self) -> None:
        self.assertTrue(pattern_matches("\\#notes", "#notes"))
        self.assertTrue(pattern_matches("\\#notes", "sub/#notes"))

    def test_empty_pattern_matches_nothing(self) -> None:
        self.assertFalse(pattern_matches("/", "a"))

    def test_invalid_path_rejected(self) -> None:
        for bad in ("", "/abs/a.py", "a/../b.py", "./a.py", "a//b.py"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    pattern_matches("*.py", bad)
        with self.assertRaises(TypeError):
            pattern_matches("*.py", 3)  # type: ignore[arg-type]


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        rules = parse_rules("* @all\n*.py @py\n/src/ @src\n")
        self.assertEqual(resolve_owners(rules, "src/app.py"), ("@src",))
        self.assertEqual(resolve_owners(rules, "tool.py"), ("@py",))
        self.assertEqual(resolve_owners(rules, "README"), ("@all",))

    def test_invalid_owner_rule_is_skipped(self) -> None:
        rules = parse_rules("*.py @py\n*.py notanowner\n")
        self.assertEqual(resolve_owners(rules, "a.py"), ("@py",))

    def test_winning_rule_without_owners_leaves_path_unowned(self) -> None:
        rules = parse_rules("*.py @py\n/vendor/\n")
        self.assertEqual(resolve_owners(rules, "vendor/x.py"), ())
        self.assertEqual(resolve_owners(rules, "a.py"), ("@py",))

    def test_no_rules_means_unowned(self) -> None:
        self.assertEqual(resolve_owners((), "a.py"), ())

    def test_multiple_owners_returned_in_order(self) -> None:
        rules = parse_rules("*.py @a @org/team a@example.com\n")
        self.assertEqual(resolve_owners(rules, "x.py"), ("@a", "@org/team", "a@example.com"))


class TestUnownedAndDeadRules(unittest.TestCase):
    def test_unowned_files_listed_sorted_and_deduplicated(self) -> None:
        rules = parse_rules("*.py @py\n")
        self.assertEqual(
            find_unowned(rules, ["z.md", "a.py", "z.md", "b.txt"]),
            ("b.txt", "z.md"),
        )

    def test_fully_overridden_rules_are_shadowed(self) -> None:
        rules = parse_rules("*.py @a\n/src/ @b\n*.py @c\n")
        shadowed = find_shadowed_rules(rules, ["src/x.py"])
        self.assertEqual([r.line for r in shadowed], [1, 2])

    def test_rule_winning_for_some_path_is_not_shadowed(self) -> None:
        rules = parse_rules("*.py @a\n/src/ @b\n")
        self.assertEqual(find_shadowed_rules(rules, ["src/x.py", "t.py"]), ())

    def test_rule_matching_nothing_is_not_reported_shadowed(self) -> None:
        rules = parse_rules("*.go @go\n*.py @py\n")
        self.assertEqual(find_shadowed_rules(rules, ["a.py"]), ())

    def test_invalid_owner_rule_not_reported_as_shadowed(self) -> None:
        rules = parse_rules("*.py bad\n*.py @py\n")
        self.assertEqual(find_shadowed_rules(rules, ["a.py"]), ())


class TestResolveFileOwners(unittest.TestCase):
    def test_owners_for_each_path_sorted_with_unowned_empty(self) -> None:
        rules = parse_rules("* @all\n*.py @py\n/vendor/ \n")
        self.assertEqual(
            resolve_file_owners(rules, ["vendor/x.py", "b.md", "a.py", "a.py"]),
            {
                "a.py": ("@py",),
                "b.md": ("@all",),
                "vendor/x.py": (),
            },
        )

    def test_empty_file_list_gives_empty_mapping(self) -> None:
        self.assertEqual(resolve_file_owners(parse_rules("* @all\n"), []), {})


class TestOwnerCounts(unittest.TestCase):
    def test_counts_per_owner_sorted_by_owner(self) -> None:
        rules = parse_rules("* @zed\n*.py @amy\n*.md @amy @zed\n")
        counts = owner_file_counts(rules, ["a.py", "b.py", "c.md", "d.txt"])
        self.assertEqual(counts, {"@amy": 3, "@zed": 2})
        self.assertEqual(list(counts), ["@amy", "@zed"])

    def test_unowned_paths_absent_from_counts(self) -> None:
        self.assertEqual(owner_file_counts((), ["a.py"]), {})


class TestAuditCodeowners(unittest.TestCase):
    CONTENT = (
        "# header\n"
        "*.py @dev\n"
        "docs/ @docs-team\n"
        "/secret.key\n"
        "bad.txt not-an-owner\n"
    )

    def test_full_audit_result(self) -> None:
        result = audit_codeowners(
            self.CONTENT,
            ["src/app.py", "docs/index.md", "secret.key", "bad.txt", "README.md", "src/app.py"],
        )
        self.assertEqual(
            result,
            {
                "rules": 4,
                "invalid_owners": [
                    {"line": 5, "pattern": "bad.txt", "owners": ["not-an-owner"]}
                ],
                "shadowed_rules": [],
                "total_paths": 5,
                "owned_paths": ["docs/index.md", "src/app.py"],
                "unowned_paths": ["README.md", "bad.txt", "secret.key"],
                "owner_file_counts": {"@dev": 1, "@docs-team": 1},
                "coverage_percent": 40.0,
                "ok": False,
            },
        )

    def test_shadowed_rules_reported(self) -> None:
        result = audit_codeowners("*.py @a\n/src/ @b\n*.py @c\n", ["src/x.py"])
        self.assertEqual(
            result["shadowed_rules"],
            [{"line": 1, "pattern": "*.py"}, {"line": 2, "pattern": "/src/"}],
        )
        self.assertFalse(result["ok"])

    def test_fully_covered_clean_file_is_ok(self) -> None:
        result = audit_codeowners("* @all\n", ["a.py", "b/c.md"])
        self.assertTrue(result["ok"])
        self.assertEqual(result["coverage_percent"], 100.0)
        self.assertEqual(result["owner_file_counts"], {"@all": 2})

    def test_no_tracked_paths_is_full_coverage(self) -> None:
        result = audit_codeowners("* @all\n", [])
        self.assertEqual(result["total_paths"], 0)
        self.assertEqual(result["coverage_percent"], 100.0)
        self.assertTrue(result["ok"])

    def test_coverage_rounds_to_two_decimals(self) -> None:
        result = audit_codeowners("*.py @a\n", ["a.py", "b.md", "c.md"])
        self.assertEqual(result["coverage_percent"], 33.33)

    def test_string_tracked_paths_rejected(self) -> None:
        with self.assertRaises(TypeError):
            audit_codeowners("* @a\n", "a.py")

    def test_invalid_tracked_path_rejected(self) -> None:
        with self.assertRaises(ValueError):
            audit_codeowners("* @a\n", ["", "a.py"])


if __name__ == "__main__":
    unittest.main()
