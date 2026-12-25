import unittest

from repo_ready.codeowners_audit_d25o2_145 import (
    audit_coverage,
    compile_pattern,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
    resolve_owners_for_files,
)


class TestParse(unittest.TestCase):
    def test_comments_and_blank_lines_ignored(self) -> None:
        text = "# header\n\n   \n*.py @py-team  # trailing\n"
        parsed = parse_codeowners(text)
        self.assertEqual(len(parsed.rules), 1)
        rule = parsed.rules[0]
        self.assertEqual(rule.line_no, 4)
        self.assertEqual(rule.pattern, "*.py")
        self.assertEqual(rule.owners, ("@py-team",))

    def test_rule_without_owners_is_kept(self) -> None:
        parsed = parse_codeowners("docs/\n")
        self.assertEqual(parsed.rules[0].owners, ())

    def test_non_string_text_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_codeowners(None)  # type: ignore[arg-type]


class TestPatterns(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        regex, anchored = compile_pattern("*.log")
        self.assertFalse(anchored)
        self.assertIsNotNone(regex.fullmatch("app.log"))
        self.assertIsNotNone(regex.fullmatch("a/b/app.log"))
        self.assertIsNone(regex.fullmatch("app.logs"))

    def test_anchored_pattern_only_matches_from_root(self) -> None:
        regex, anchored = compile_pattern("/docs/*.md")
        self.assertTrue(anchored)
        self.assertIsNotNone(regex.fullmatch("docs/intro.md"))
        self.assertIsNone(regex.fullmatch("pkg/docs/intro.md"))

    def test_middle_slash_anchors_pattern(self) -> None:
        regex, anchored = compile_pattern("apps/web")
        self.assertTrue(anchored)
        self.assertIsNotNone(regex.fullmatch("apps/web"))
        self.assertIsNone(regex.fullmatch("libs/apps/web"))

    def test_directory_pattern_matches_any_depth_and_contents(self) -> None:
        regex, anchored = compile_pattern("docs/")
        self.assertFalse(anchored)
        self.assertIsNotNone(regex.fullmatch("docs/a.md"))
        self.assertIsNotNone(regex.fullmatch("site/docs/a/b.md"))
        self.assertIsNone(regex.fullmatch("docsy/a.md"))

    def test_double_star_spans_zero_or_more_directories(self) -> None:
        regex, _ = compile_pattern("a/**/b.txt")
        self.assertIsNotNone(regex.fullmatch("a/b.txt"))
        self.assertIsNotNone(regex.fullmatch("a/x/y/b.txt"))
        self.assertIsNone(regex.fullmatch("ab.txt"))

    def test_question_mark_matches_one_character(self) -> None:
        regex, _ = compile_pattern("file?.txt")
        self.assertIsNotNone(regex.fullmatch("file1.txt"))
        self.assertIsNone(regex.fullmatch("file12.txt"))

    def test_star_does_not_cross_segments(self) -> None:
        regex, _ = compile_pattern("/src/*.py")
        self.assertIsNone(regex.fullmatch("src/pkg/mod.py"))

    def test_empty_or_rootless_pattern_rejected(self) -> None:
        with self.assertRaises(ValueError):
            compile_pattern("")
        with self.assertRaises(ValueError):
            compile_pattern("/")


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        cfg = parse_codeowners("* @everyone\n*.py @py\n/src/app.py @app\n")
        self.assertEqual(resolve_owners(cfg, "src/app.py"), ("@app",))
        self.assertEqual(resolve_owners(cfg, "tools/x.py"), ("@py",))
        self.assertEqual(resolve_owners(cfg, "README.md"), ("@everyone",))

    def test_earlier_rule_does_not_override_later_one(self) -> None:
        cfg = parse_codeowners("/src/ @first\n/src/ @second\n")
        self.assertEqual(resolve_owners(cfg, "src/a.py"), ("@second",))

    def test_empty_owner_rule_clears_ownership(self) -> None:
        cfg = parse_codeowners("* @team\n/vendor/\n")
        self.assertEqual(resolve_owners(cfg, "vendor/lib.c"), ())
        self.assertEqual(resolve_owners(cfg, "main.c"), ("@team",))

    def test_path_normalisation(self) -> None:
        cfg = parse_codeowners("/src/ @team\n")
        self.assertEqual(resolve_owners(cfg, "./src/a.py"), ("@team",))
        self.assertEqual(resolve_owners(cfg, "src\\a.py"), ("@team",))

    def test_invalid_path_rejected(self) -> None:
        cfg = parse_codeowners("* @team\n")
        for bad in ("", "./", 3):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    resolve_owners(cfg, bad)  # type: ignore[arg-type]


class TestAudit(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = parse_codeowners(
            "# owners\n"
            "* @everyone\n"
            "*.py @py-team\n"
            "/docs/ @docs\n"
            "*.md\n"
            "/src/ @src @py-team\n"
            "/src/legacy/ @legacy\n"
            "/src/ @src-final\n"
        )

    def test_counts_coverage_and_unowned(self) -> None:
        files = ["README.md", "src/a.py", "src/legacy/old.txt", "docs/x.md", "bin/tool"]
        result = audit_coverage(self.cfg, files)
        self.assertEqual(result.total_files, 5)
        self.assertEqual(result.owned_files, 3)
        # "*.md" is the last match for both markdown files and clears owners.
        self.assertEqual(result.unowned, ("README.md", "docs/x.md"))
        self.assertEqual(result.coverage_percent, 60.0)
        self.assertEqual(result.per_owner, {"@everyone": 1, "@src-final": 2})

    def test_unowned_when_last_matching_rule_has_no_owners(self) -> None:
        cfg = parse_codeowners("* @team\n*.md\n")
        result = audit_coverage(cfg, ["a.md", "b.txt"])
        self.assertEqual(result.unowned, ("a.md",))
        self.assertEqual(result.owned_files, 1)
        self.assertEqual(result.coverage_percent, 50.0)

    def test_no_matching_rule_is_unowned(self) -> None:
        cfg = parse_codeowners("/src/ @src\n")
        result = audit_coverage(cfg, ["src/a.py", "other/b.py", "c.txt"])
        self.assertEqual(result.unowned, ("c.txt", "other/b.py"))
        self.assertEqual(result.coverage_percent, 33.33)
        self.assertEqual(result.per_owner, {"@src": 1})

    def test_shadowed_dead_rules_detected(self) -> None:
        result = audit_coverage(self.cfg, ["src/a.py", "docs/x.md", "README.md"])
        # Winners: src/a.py -> line 8; docs/x.md and README.md -> line 5.
        # Lines 2, 3, 4, 6 and 7 never decide ownership for these files.
        self.assertEqual(result.shadowed_rules, (2, 3, 4, 6, 7))

    def test_invalid_owner_handles_reported(self) -> None:
        cfg = parse_codeowners("* @good @bad_user!! not-an-owner\n*.py user@example.com\n")
        result = audit_coverage(cfg, ["a.py"])
        self.assertEqual(
            result.invalid_owners,
            ((1, "@bad_user!!"), (1, "not-an-owner")),
        )

    def test_duplicates_counted_once_and_empty_list(self) -> None:
        result = audit_coverage(self.cfg, ["a.py", "./a.py", "a.py"])
        self.assertEqual(result.total_files, 1)
        empty = audit_coverage(self.cfg, [])
        self.assertEqual(empty.total_files, 0)
        self.assertEqual(empty.coverage_percent, 100.0)
        self.assertEqual(empty.per_owner, {})

    def test_result_is_deterministic(self) -> None:
        files = ["z.py", "a.py", "m.md"]
        self.assertEqual(audit_coverage(self.cfg, files), audit_coverage(self.cfg, files))
        self.assertEqual(audit_coverage(self.cfg, files).unowned, ("m.md",))

    def test_bad_codeowners_argument_rejected(self) -> None:
        with self.assertRaises(ValueError):
            audit_coverage("* @team", ["a.py"])  # type: ignore[arg-type]


class TestResolveFiles(unittest.TestCase):
    def test_maps_each_file_to_effective_owners(self) -> None:
        cfg = parse_codeowners("* @everyone\n*.py @py\n/vendor/ @vendor\n/vendor/keep.py\n")
        result = resolve_owners_for_files(
            cfg, ["vendor/lib.c", "app/main.py", "README.md", "./vendor/keep.py"]
        )
        self.assertEqual(
            result,
            {
                "README.md": ("@everyone",),
                "app/main.py": ("@py",),
                "vendor/keep.py": (),
                "vendor/lib.c": ("@vendor",),
            },
        )

    def test_empty_list_gives_empty_mapping(self) -> None:
        cfg = parse_codeowners("* @team\n")
        self.assertEqual(resolve_owners_for_files(cfg, []), {})

    def test_bad_inputs_rejected(self) -> None:
        cfg = parse_codeowners("* @team\n")
        with self.assertRaises(ValueError):
            resolve_owners_for_files("* @team", ["a.py"])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            resolve_owners_for_files(cfg, ["a.py", ""])


class TestOwnerValidation(unittest.TestCase):
    def test_valid_handles(self) -> None:
        for handle in ("@octocat", "@org/team-name", "dev@example.com"):
            with self.subTest(handle=handle):
                self.assertTrue(is_valid_owner(handle))

    def test_invalid_handles(self) -> None:
        for handle in ("octocat", "@", "@-bad", "@bad_user", "@org/", "", "a b@c.d"):
            with self.subTest(handle=handle):
                self.assertFalse(is_valid_owner(handle))
        self.assertFalse(is_valid_owner(None))  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
