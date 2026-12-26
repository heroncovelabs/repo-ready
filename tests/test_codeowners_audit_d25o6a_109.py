import unittest

from repo_ready.codeowners_audit_d25o6a_109 import (
    CodeownersRule,
    OwnershipReport,
    audit_ownership,
    parse_rules,
)


class TestParse(unittest.TestCase):
    def test_comments_and_blank_lines_are_skipped(self) -> None:
        rules = parse_rules("# header\n\n*.py @py  # trailing\n\\#notes @me\n")
        self.assertEqual(
            rules,
            (
                CodeownersRule(3, "*.py", ("@py",)),
                CodeownersRule(4, "\\#notes", ("@me",)),
            ),
        )

    def test_rejects_non_string_content(self) -> None:
        with self.assertRaises(TypeError):
            parse_rules(b"* @a\n")  # type: ignore[arg-type]


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        report = audit_ownership(content, ["README.md", "lib/app.js", "web/app.js"])
        self.assertEqual(
            report.effective_owners,
            {
                "README.md": ("@default",),
                "lib/app.js": ("@js",),
                "web/app.js": ("@web",),
            },
        )

    def test_earlier_rule_never_overrides_later_one(self) -> None:
        report = audit_ownership("/web/ @web\n* @default\n", ["web/app.js"])
        self.assertEqual(report.effective_owners, {"web/app.js": ("@default",)})

    def test_rule_without_owners_makes_path_unowned(self) -> None:
        report = audit_ownership("* @default\n/vendor/\n", ["vendor/lib.c", "src/main.c"])
        self.assertEqual(report.unowned, ("vendor/lib.c",))
        self.assertEqual(report.owned, ("src/main.c",))

    def test_invalid_owner_line_is_skipped_for_resolution(self) -> None:
        report = audit_ownership("* @default\n*.md @docs not-an-owner\n", ["README.md"])
        self.assertEqual(report.effective_owners, {"README.md": ("@default",)})


class TestAnchoring(unittest.TestCase):
    def test_unanchored_directory_matches_at_any_depth(self) -> None:
        report = audit_ownership("apps/ @apps\n", ["apps/x.py", "nested/apps/y/z.py"])
        self.assertEqual(report.owned, ("apps/x.py", "nested/apps/y/z.py"))

    def test_anchored_directory_matches_only_at_root(self) -> None:
        report = audit_ownership("/docs/ @docs\n", ["docs/a/b.md", "src/docs/b.md"])
        self.assertEqual(report.owned, ("docs/a/b.md",))
        self.assertEqual(report.unowned, ("src/docs/b.md",))

    def test_pattern_with_inner_slash_is_anchored(self) -> None:
        report = audit_ownership("build/logs @logs\n", ["build/logs/x.log", "src/build/logs/x.log"])
        self.assertEqual(report.owned, ("build/logs/x.log",))
        self.assertEqual(report.unowned, ("src/build/logs/x.log",))

    def test_unanchored_file_name_matches_at_any_depth(self) -> None:
        report = audit_ownership("Makefile @build\n", ["Makefile", "tools/Makefile"])
        self.assertEqual(report.owned, ("Makefile", "tools/Makefile"))


class TestGlobs(unittest.TestCase):
    def test_star_segment_matches_direct_children_only(self) -> None:
        report = audit_ownership("docs/* @docs\n", ["docs/start.md", "docs/build/t.md"])
        self.assertEqual(report.owned, ("docs/start.md",))
        self.assertEqual(report.unowned, ("docs/build/t.md",))

    def test_question_mark_matches_exactly_one_character(self) -> None:
        report = audit_ownership("/v?.txt @v\n", ["v1.txt", "v10.txt"])
        self.assertEqual(report.owned, ("v1.txt",))
        self.assertEqual(report.unowned, ("v10.txt",))

    def test_leading_double_star_matches_any_depth(self) -> None:
        report = audit_ownership("**/logs @logs\n", ["logs/a", "build/logs/a", "catalogs/a"])
        self.assertEqual(report.owned, ("build/logs/a", "logs/a"))
        self.assertEqual(report.unowned, ("catalogs/a",))

    def test_trailing_double_star_matches_everything_inside(self) -> None:
        report = audit_ownership("/src/** @src\n", ["src/a/b/c.py", "lib/src/c.py"])
        self.assertEqual(report.owned, ("src/a/b/c.py",))
        self.assertEqual(report.unowned, ("lib/src/c.py",))


class TestDeadRulesAndOwnerHandles(unittest.TestCase):
    def test_fully_overridden_rule_is_reported_as_shadowed(self) -> None:
        report = audit_ownership("*.py @py\n* @all\n", ["a.py", "b.py"])
        self.assertEqual([(i.line, i.kind) for i in report.issues], [(1, "shadowed")])
        self.assertEqual(report.owner_counts, {"@all": 2})

    def test_partially_used_rule_is_not_shadowed(self) -> None:
        report = audit_ownership("/src/ @src\n/src/gen/ @gen\n", ["src/a.py", "src/gen/b.py"])
        self.assertEqual(report.issues, ())
        self.assertTrue(report.ok)

    def test_invalid_owner_is_reported_with_line(self) -> None:
        report = audit_ownership("* @ok\n*.md @docs bad\n", ["a.md"])
        self.assertEqual([(i.line, i.kind) for i in report.issues], [(2, "invalid-owner")])
        self.assertEqual(report.invalid_owner_handles, ("bad",))
        self.assertFalse(report.ok)

    def test_invalid_handles_are_deduplicated_and_sorted(self) -> None:
        report = audit_ownership("* zed bob zed\n", ["a"])
        self.assertEqual(report.invalid_owner_handles, ("bob", "zed"))


class TestUnownedAndCounts(unittest.TestCase):
    def test_unowned_when_no_rule_matches(self) -> None:
        report = audit_ownership("*.py @py\n", ["main.go"])
        self.assertEqual(report.unowned, ("main.go",))
        self.assertEqual(report.owned, ())
        self.assertEqual(report.coverage_percent, 0.0)

    def test_coverage_percent_is_rounded_to_two_decimals(self) -> None:
        report = audit_ownership("/src/ @src\n", ["src/a", "src/b", "c"])
        self.assertEqual(report.coverage_percent, 66.67)

    def test_full_coverage_is_one_hundred_percent(self) -> None:
        report = audit_ownership("* @all\n", ["a", "b/c"])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertTrue(report.ok)

    def test_no_tracked_paths_is_fully_covered(self) -> None:
        report = audit_ownership("* @all\n", [])
        self.assertEqual((report.total, report.coverage_percent), (0, 100.0))
        self.assertEqual(report.owner_counts, {})

    def test_owner_counts_sorted_and_count_each_owner(self) -> None:
        report = audit_ownership(
            "* @zed\n*.py @alice @bob\n",
            ["a.py", "b.py", "c.txt", "d.md"],
        )
        self.assertEqual(report.owner_counts, {"@alice": 2, "@bob": 2, "@zed": 2})
        self.assertEqual(list(report.owner_counts), ["@alice", "@bob", "@zed"])

    def test_owner_counts_exclude_unowned_paths(self) -> None:
        report = audit_ownership("*.py @py\n/vendor/\n", ["vendor/x.py", "y.py", "z.txt"])
        self.assertEqual(report.owner_counts, {"@py": 1})
        self.assertEqual(report.unowned, ("vendor/x.py", "z.txt"))
        self.assertEqual(report.coverage_percent, 33.33)

    def test_paths_are_normalised_and_deduplicated(self) -> None:
        report = audit_ownership("*.py @py\n", ["./a.py", "a.py", "dir\\b.py"])
        self.assertEqual(report.owned, ("a.py", "dir/b.py"))
        self.assertEqual(report.total, 2)

    def test_empty_content_leaves_everything_unowned(self) -> None:
        report = audit_ownership("", ["a.py"])
        self.assertIsInstance(report, OwnershipReport)
        self.assertEqual(report.unowned, ("a.py",))
        self.assertEqual(report.issues, ())


class TestInputValidation(unittest.TestCase):
    def test_rejects_non_string_content(self) -> None:
        with self.assertRaises(TypeError):
            audit_ownership(None, ["a"])  # type: ignore[arg-type]

    def test_rejects_non_string_path(self) -> None:
        with self.assertRaises(TypeError):
            audit_ownership("* @a\n", [3])  # type: ignore[list-item]

    def test_rejects_empty_path(self) -> None:
        with self.assertRaises(ValueError):
            audit_ownership("* @a\n", ["  "])

    def test_rejects_repository_root_as_path(self) -> None:
        with self.assertRaises(ValueError):
            audit_ownership("* @a\n", ["."])

    def test_rejects_absolute_and_escaping_paths(self) -> None:
        for bad in ("/etc/passwd", "../x", "a/../../b"):
            with self.subTest(path=bad):
                with self.assertRaises(ValueError):
                    audit_ownership("* @a\n", [bad])


if __name__ == "__main__":
    unittest.main()
