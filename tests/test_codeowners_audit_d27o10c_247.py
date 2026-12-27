import unittest

from repo_ready.codeowners_audit_d27o10c_247 import (
    OwnerRule,
    audit_coverage,
    is_valid_owner,
    parse_codeowners,
    resolve_owner,
    resolve_owners_for_files,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owner(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# header\n\n*.py @py  # trailing\ndocs/ @org/docs a@example.com\n"
            "\\#notes @me\n/empty\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py",)),
                OwnerRule(4, "docs/", ("@org/docs", "a@example.com")),
                OwnerRule(5, "\\#notes", ("@me",)),
                OwnerRule(6, "/empty", ()),
            ),
        )

    def test_empty_input_gives_no_rules(self) -> None:
        self.assertEqual(parse_codeowners(""), ())
        self.assertEqual(parse_codeowners("# only comments\n\n"), ())

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_codeowners(None)  # type: ignore[arg-type]

    def test_valid_owner_forms(self) -> None:
        self.assertTrue(is_valid_owner("@octocat"))
        self.assertTrue(is_valid_owner("@org/team-name"))
        self.assertTrue(is_valid_owner("dev@example.com"))

    def test_invalid_owner_forms(self) -> None:
        for bad in ("octocat", "@", "@-bad", "@bad-", "@a" * 25, "@org/", "a@b", "@x/y/z"):
            with self.subTest(bad=bad):
                self.assertFalse(is_valid_owner(bad))
        self.assertFalse(is_valid_owner(42))  # type: ignore[arg-type]

    def test_username_length_boundary(self) -> None:
        self.assertTrue(is_valid_owner("@" + "a" * 39))
        self.assertFalse(is_valid_owner("@" + "a" * 40))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "app.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/index.js"), ("@web",))

    def test_later_broader_rule_overrides_earlier(self) -> None:
        content = "*.py @narrow\n* @broad\n"
        self.assertEqual(owners_of(content, "a/b.py"), ("@broad",))

    def test_empty_owner_rule_makes_path_unowned(self) -> None:
        content = "* @team\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())
        self.assertEqual(owners_of(content, "src/lib.c"), ("@team",))

    def test_no_match_returns_empty(self) -> None:
        self.assertEqual(owners_of("/docs/ @docs\n", "src/a.py"), ())

    def test_invalid_rule_is_skipped_during_resolution(self) -> None:
        content = "* @team\n*.py notanowner\n"
        self.assertEqual(owners_of(content, "a.py"), ("@team",))

    def test_resolve_rejects_malformed_paths(self) -> None:
        rules = parse_codeowners("* @team\n")
        for bad in ("", "dir/", 5):
            with self.subTest(bad=bad):
                with self.assertRaises((ValueError, TypeError)):
                    resolve_owner(rules, bad)  # type: ignore[arg-type]


class TestFileListResolution(unittest.TestCase):
    def test_resolves_each_file_with_precedence(self) -> None:
        rules = parse_codeowners("* @default\n/web/ @web\n*.md @docs\n")
        result = resolve_owners_for_files(rules, ["web/a.js", "README.md", "x.py"])
        self.assertEqual(
            result,
            {
                "README.md": ("@docs",),
                "web/a.js": ("@web",),
                "x.py": ("@default",),
            },
        )

    def test_empty_file_list_gives_empty_mapping(self) -> None:
        self.assertEqual(resolve_owners_for_files(parse_codeowners("* @a\n"), []), {})

    def test_file_with_no_matching_rule_maps_to_empty_tuple(self) -> None:
        rules = parse_codeowners("/docs/ @docs\n")
        self.assertEqual(resolve_owners_for_files(rules, ["src/a.py"]), {"src/a.py": ()})

    def test_two_rules_apply_last_one_wins(self) -> None:
        rules = parse_codeowners("/src/*.py @first\n/src/ @second\n/src/a.py @third\n")
        self.assertEqual(
            resolve_owners_for_files(rules, ["src/a.py", "src/b.py"]),
            {"src/a.py": ("@third",), "src/b.py": ("@second",)},
        )

    def test_last_rule_owning_nothing_wins_over_earlier_owner(self) -> None:
        rules = parse_codeowners("* @team\n/gen/ \n")
        self.assertEqual(resolve_owners_for_files(rules, ["gen/out.c"]), {"gen/out.c": ()})

    def test_first_and_last_file_items_resolved(self) -> None:
        rules = parse_codeowners("* @team\n")
        result = resolve_owners_for_files(rules, ["a", "z"])
        self.assertEqual(list(result), ["a", "z"])
        self.assertEqual(result["z"], ("@team",))


class TestAnchoring(unittest.TestCase):
    def test_pattern_without_slash_matches_at_any_depth(self) -> None:
        content = "build @ci\n"
        self.assertEqual(owners_of(content, "build"), ("@ci",))
        self.assertEqual(owners_of(content, "a/b/build"), ("@ci",))

    def test_leading_slash_anchors_to_root(self) -> None:
        content = "/build @ci\n"
        self.assertEqual(owners_of(content, "build"), ("@ci",))
        self.assertEqual(owners_of(content, "a/build"), ())

    def test_middle_slash_anchors_to_root(self) -> None:
        content = "docs/api @api\n"
        self.assertEqual(owners_of(content, "docs/api/x.md"), ("@api",))
        self.assertEqual(owners_of(content, "src/docs/api/x.md"), ())

    def test_directory_pattern_owns_everything_beneath(self) -> None:
        content = "/src/ @src\n"
        self.assertEqual(owners_of(content, "src/a/b/c.py"), ("@src",))
        self.assertEqual(owners_of(content, "src"), ())

    def test_unanchored_directory_matches_at_any_depth(self) -> None:
        content = "logs/ @ops\n"
        self.assertEqual(owners_of(content, "app/logs/x.txt"), ("@ops",))
        self.assertEqual(owners_of(content, "logs"), ())

    def test_single_star_does_not_cross_slash(self) -> None:
        content = "/docs/* @docs\n"
        self.assertEqual(owners_of(content, "docs/a.md"), ("@docs",))
        self.assertEqual(owners_of(content, "docs/sub/a.md"), ())

    def test_question_mark_matches_one_non_slash_char(self) -> None:
        content = "file?.txt @f\n"
        self.assertEqual(owners_of(content, "dir/file1.txt"), ("@f",))
        self.assertEqual(owners_of(content, "file12.txt"), ())

    def test_double_star_spans_directories(self) -> None:
        content = "/**/secrets.env @sec\n"
        self.assertEqual(owners_of(content, "secrets.env"), ("@sec",))
        self.assertEqual(owners_of(content, "a/b/secrets.env"), ("@sec",))

    def test_trailing_double_star_matches_beneath(self) -> None:
        content = "/apps/** @apps\n"
        self.assertEqual(owners_of(content, "apps/x/y.py"), ("@apps",))


class TestAudit(unittest.TestCase):
    def test_counts_and_coverage(self) -> None:
        content = "* @default\n*.py @py\n"
        report = audit_coverage(content, ["a.py", "b.py", "README.md", "c.txt"])
        self.assertEqual(report.total_files, 4)
        self.assertEqual(report.owned_files, 4)
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_counts, {"@default": 2, "@py": 2})
        self.assertEqual(report.unowned, ())
        self.assertTrue(report.ok)

    def test_unowned_files_detected(self) -> None:
        content = "/src/ @src\n"
        report = audit_coverage(content, ["src/a.py", "docs/b.md", "c.md"])
        self.assertEqual(report.unowned, ("c.md", "docs/b.md"))
        self.assertEqual(report.owned_files, 1)
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(report.owner_counts, {"@src": 1})
        self.assertFalse(report.ok)

    def test_explicitly_unowned_rule_counts_as_unowned(self) -> None:
        content = "* @team\n/vendor/\n"
        report = audit_coverage(content, ["vendor/x.c", "src/y.c"])
        self.assertEqual(report.unowned, ("vendor/x.c",))
        self.assertEqual(report.owner_counts, {"@team": 1})
        self.assertEqual(report.coverage_percent, 50.0)

    def test_no_rules_means_nothing_owned(self) -> None:
        report = audit_coverage("# nothing\n", ["a.py"])
        self.assertEqual(report.unowned, ("a.py",))
        self.assertEqual(report.coverage_percent, 0.0)

    def test_empty_file_list_is_full_coverage(self) -> None:
        report = audit_coverage("* @team\n", [])
        self.assertEqual(report.total_files, 0)
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_counts, {})
        self.assertTrue(report.ok)

    def test_duplicate_files_counted_once(self) -> None:
        report = audit_coverage("* @team\n", ["a.py", "a.py", "a.py"])
        self.assertEqual(report.total_files, 1)
        self.assertEqual(report.owner_counts, {"@team": 1})

    def test_owner_counts_sorted_and_multi_owner(self) -> None:
        content = "* @zeta @alpha\n"
        report = audit_coverage(content, ["a", "b"])
        self.assertEqual(list(report.owner_counts), ["@alpha", "@zeta"])
        self.assertEqual(report.owner_counts, {"@alpha": 2, "@zeta": 2})

    def test_dead_rule_detected_when_fully_shadowed(self) -> None:
        content = "*.py @early\n* @late\n"
        report = audit_coverage(content, ["a.py", "b.py"])
        self.assertEqual(report.dead_rules, (1,))
        self.assertFalse(report.ok)

    def test_rule_matching_nothing_is_not_dead(self) -> None:
        content = "*.rs @rust\n* @team\n"
        report = audit_coverage(content, ["a.py"])
        self.assertEqual(report.dead_rules, ())

    def test_partially_shadowed_rule_is_not_dead(self) -> None:
        content = "/src/ @src\n/src/gen/ @gen\n"
        report = audit_coverage(content, ["src/a.py", "src/gen/b.py"])
        self.assertEqual(report.dead_rules, ())
        self.assertEqual(report.owner_counts, {"@gen": 1, "@src": 1})

    def test_invalid_owners_reported_and_rule_ignored(self) -> None:
        content = "* @team\n*.py not-a-handle\n"
        report = audit_coverage(content, ["a.py"])
        self.assertEqual(report.invalid_owners, ((2, "not-a-handle"),))
        self.assertEqual(report.owner_counts, {"@team": 1})
        self.assertEqual(report.dead_rules, ())
        self.assertFalse(report.ok)

    def test_invalid_rule_cannot_be_dead(self) -> None:
        content = "* @team\n*.py bad\n"
        report = audit_coverage(content, ["a.py"])
        self.assertNotIn(2, report.dead_rules)

    def test_coverage_rounding_two_decimals(self) -> None:
        report = audit_coverage("/a/ @a\n", ["a/1", "b", "c"])
        self.assertEqual(report.coverage_percent, 33.33)

    def test_malformed_paths_rejected(self) -> None:
        for bad in ([""], ["dir/"], [3]):
            with self.subTest(bad=bad):
                with self.assertRaises((ValueError, TypeError)):
                    audit_coverage("* @team\n", bad)  # type: ignore[arg-type]

    def test_leading_slash_paths_normalised(self) -> None:
        report = audit_coverage("/src/ @src\n", ["/src/a.py"])
        self.assertEqual(report.owned_files, 1)
        self.assertEqual(report.unowned, ())


if __name__ == "__main__":
    unittest.main()
