import unittest

from repo_ready.codeowners import CodeownersRule
from repo_ready.codeowners_audit_d27o9a_057 import (
    audit_repository,
    owner_file_counts,
    parse_rules,
    resolve_paths,
)

SAMPLE = (
    "# owners file\n"
    "* @default\n"
    "*.js @js-team\n"
    "/web/ @web-team\n"
    "/docs/*.md @docs\n"
    "/bad/ not-an-owner\n"
    "/private/\n"
)

SAMPLE_PATHS = [
    "README.md",
    "src/app.js",
    "web/index.html",
    "web/app.js",
    "docs/guide.md",
    "docs/sub/x.md",
    "bad/file.txt",
    "private/key.pem",
]


class TestParse(unittest.TestCase):
    def test_comments_blank_lines_and_prefixes_and_globs_parsed(self) -> None:
        content = (
            "# header comment\n"
            "\n"
            "*.py @py  # trailing comment\n"
            "/docs/ @docs\n"
            "src/**/*.ts @ts-team\n"
        )
        self.assertEqual(
            parse_rules(content),
            (
                CodeownersRule(3, "*.py", ("@py",)),
                CodeownersRule(4, "/docs/", ("@docs",)),
                CodeownersRule(5, "src/**/*.ts", ("@ts-team",)),
            ),
        )

    def test_empty_content_has_no_rules(self) -> None:
        self.assertEqual(parse_rules(""), ())
        self.assertEqual(parse_rules("# only a comment\n\n"), ())

    def test_non_string_content_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_rules(None)  # type: ignore[arg-type]


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        owners = resolve_paths(SAMPLE, ["src/app.js", "web/app.js"])
        self.assertEqual(owners["src/app.js"], ("@js-team",))
        # /web/ (line 4) comes after *.js (line 3), so it wins for web/app.js.
        self.assertEqual(owners["web/app.js"], ("@web-team",))

    def test_catch_all_applies_when_nothing_else_matches(self) -> None:
        owners = resolve_paths(SAMPLE, ["README.md"])
        self.assertEqual(owners, {"README.md": ("@default",)})

    def test_later_rule_overrides_earlier_for_same_path(self) -> None:
        content = "*.py @first\n*.py @second\n"
        self.assertEqual(resolve_paths(content, ["a.py"]), {"a.py": ("@second",)})


class TestAnchoring(unittest.TestCase):
    def test_slash_prefixed_directory_is_anchored_to_root(self) -> None:
        content = "* @default\n/src/ @src\n"
        owners = resolve_paths(content, ["src/deep/y.txt", "lib/src/x.txt"])
        self.assertEqual(owners["src/deep/y.txt"], ("@src",))
        self.assertEqual(owners["lib/src/x.txt"], ("@default",))

    def test_pattern_without_slash_matches_at_any_depth(self) -> None:
        content = "*.py @py\n"
        owners = resolve_paths(content, ["m.py", "pkg/deep/n.py"])
        self.assertEqual(owners, {"m.py": ("@py",), "pkg/deep/n.py": ("@py",)})

    def test_name_with_slash_inside_is_anchored(self) -> None:
        content = "docs/guide.md @docs\n"
        owners = resolve_paths(content, ["docs/guide.md", "x/docs/guide.md"])
        self.assertEqual(owners["docs/guide.md"], ("@docs",))
        self.assertEqual(owners["x/docs/guide.md"], ())

    def test_star_in_last_segment_matches_direct_children_only(self) -> None:
        owners = resolve_paths("docs/* @d\n", ["docs/a.md", "docs/sub/b.md"])
        self.assertEqual(owners, {"docs/a.md": ("@d",), "docs/sub/b.md": ()})

    def test_anchored_glob_matches_only_at_root(self) -> None:
        content = "/docs/*.md @docs\n"
        owners = resolve_paths(content, ["docs/guide.md", "sub/docs/guide.md"])
        self.assertEqual(owners["docs/guide.md"], ("@docs",))
        self.assertEqual(owners["sub/docs/guide.md"], ())


class TestUnowned(unittest.TestCase):
    def test_rule_without_owners_leaves_path_unowned(self) -> None:
        owners = resolve_paths(SAMPLE, ["private/key.pem"])
        self.assertEqual(owners, {"private/key.pem": ()})

    def test_no_matching_rule_is_unowned(self) -> None:
        self.assertEqual(resolve_paths("*.py @py\n", ["a.txt"]), {"a.txt": ()})

    def test_invalid_owner_rule_is_skipped_so_earlier_rule_applies(self) -> None:
        owners = resolve_paths(SAMPLE, ["bad/file.txt"])
        self.assertEqual(owners, {"bad/file.txt": ("@default",)})

    def test_audit_lists_unowned_and_coverage(self) -> None:
        audit = audit_repository(SAMPLE, SAMPLE_PATHS)
        self.assertEqual(audit["total"], 8)
        self.assertEqual(audit["unowned"], ["private/key.pem"])
        self.assertEqual(len(audit["owned"]), 7)
        self.assertEqual(audit["coverage_percent"], 87.5)
        self.assertFalse(audit["ok"])

    def test_coverage_rounds_to_two_decimals(self) -> None:
        audit = audit_repository("a.py @x\n", ["a.py", "b.txt", "c.txt"])
        self.assertEqual(audit["owned"], ["a.py"])
        self.assertEqual(audit["unowned"], ["b.txt", "c.txt"])
        self.assertEqual(audit["coverage_percent"], 33.33)

    def test_fully_owned_tree_is_ok(self) -> None:
        audit = audit_repository("* @all\n", ["a.txt", "b/c.txt"])
        self.assertEqual(audit["unowned"], [])
        self.assertEqual(audit["coverage_percent"], 100.0)
        self.assertTrue(audit["ok"])

    def test_empty_tracked_list_is_fully_covered(self) -> None:
        audit = audit_repository(SAMPLE, [])
        self.assertEqual(audit["total"], 0)
        self.assertEqual(audit["owned"], [])
        self.assertEqual(audit["unowned"], [])
        self.assertEqual(audit["coverage_percent"], 100.0)
        self.assertEqual(audit["owner_counts"], {})
        self.assertEqual(audit["owners_by_path"], {})

    def test_empty_content_leaves_everything_unowned(self) -> None:
        audit = audit_repository("", ["a.txt"])
        self.assertEqual(audit["unowned"], ["a.txt"])
        self.assertEqual(audit["coverage_percent"], 0.0)
        self.assertEqual(audit["rules"], 0)


class TestDeadRulesAndInvalidOwners(unittest.TestCase):
    def test_fully_overridden_rule_is_reported_as_shadowed(self) -> None:
        audit = audit_repository("/a.txt @one\n/a.txt @two\n", ["a.txt"])
        self.assertEqual(
            audit["issues"],
            [
                {
                    "line": 1,
                    "kind": "shadowed",
                    "message": "/a.txt: every matching path is overridden by line(s) 2",
                }
            ],
        )
        self.assertFalse(audit["ok"])

    def test_rule_that_wins_somewhere_is_not_shadowed(self) -> None:
        audit = audit_repository("* @all\n*.py @py\n", ["a.py", "b.txt"])
        self.assertEqual(audit["issues"], [])

    def test_invalid_owner_reported_with_line_and_token(self) -> None:
        audit = audit_repository(SAMPLE, SAMPLE_PATHS)
        self.assertEqual(
            audit["issues"],
            [
                {
                    "line": 6,
                    "kind": "invalid-owner",
                    "message": "/bad/: invalid owner(s) not-an-owner",
                }
            ],
        )

    def test_valid_rules_produce_no_issues(self) -> None:
        audit = audit_repository("* @default\n", ["a.txt"])
        self.assertEqual(audit["issues"], [])
        self.assertTrue(audit["ok"])


class TestCountsAndDetails(unittest.TestCase):
    def test_owner_counts_are_per_owner_and_sorted(self) -> None:
        audit = audit_repository(SAMPLE, SAMPLE_PATHS)
        self.assertEqual(
            audit["owner_counts"],
            {"@default": 3, "@docs": 1, "@js-team": 1, "@web-team": 2},
        )
        self.assertEqual(list(audit["owner_counts"]), ["@default", "@docs", "@js-team", "@web-team"])

    def test_owner_file_counts_match_audit(self) -> None:
        self.assertEqual(
            owner_file_counts(SAMPLE, SAMPLE_PATHS),
            {"@default": 3, "@docs": 1, "@js-team": 1, "@web-team": 2},
        )

    def test_multi_owner_rule_counts_each_owner(self) -> None:
        counts = owner_file_counts("*.py @a @b\n", ["x.py", "y.py", "z.txt"])
        self.assertEqual(counts, {"@a": 2, "@b": 2})

    def test_duplicate_and_backslash_paths_collapse(self) -> None:
        audit = audit_repository("* @all\n", ["src/a.py", "src/a.py", "src\\a.py"])
        self.assertEqual(audit["total"], 1)
        self.assertEqual(audit["owned"], ["src/a.py"])

    def test_result_is_deterministic_regardless_of_input_order(self) -> None:
        forward = audit_repository(SAMPLE, SAMPLE_PATHS)
        backward = audit_repository(SAMPLE, list(reversed(SAMPLE_PATHS)))
        self.assertEqual(forward, backward)
        self.assertEqual(forward["owned"], sorted(forward["owned"]))

    def test_owners_by_path_covers_every_tracked_path(self) -> None:
        audit = audit_repository(SAMPLE, SAMPLE_PATHS)
        self.assertEqual(audit["owners_by_path"]["docs/guide.md"], ("@docs",))
        self.assertEqual(audit["owners_by_path"]["private/key.pem"], ())
        self.assertEqual(audit["rules"], 6)


class TestValidation(unittest.TestCase):
    def test_empty_path_rejected(self) -> None:
        for bad in ("", "   "):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    resolve_paths("* @a\n", [bad])

    def test_non_string_path_rejected(self) -> None:
        with self.assertRaises(ValueError):
            audit_repository("* @a\n", [3])

    def test_absolute_and_escaping_paths_rejected(self) -> None:
        for bad in ("/abs/file.txt", "../outside.txt"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    owner_file_counts("* @a\n", [bad])

    def test_non_string_content_rejected(self) -> None:
        with self.assertRaises(ValueError):
            audit_repository(None, ["a.txt"])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
