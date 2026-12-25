import unittest

from repo_ready.codeowners_audit_d25o3_072 import (
    audit_ownership,
    match_path,
    parse_rules,
    resolve_path,
)

# Line numbers (1-based):
# 1 comment, 2 src/app.py (dead: later rules win), 3 "*", 4 "*.md",
# 5 "/docs/", 6 "src/", 7 "src/*.md", 8 "/vendor/" (no owners)
FILE = """# header comment
src/app.py @early-owner
* @everyone
*.md @docs-writer
/docs/ @docs-team
src/ @src-team
src/*.md @md-owner
/vendor/
"""

PATHS = [
    "README.md",
    "docs/guide.md",
    "docs/api/x.md",
    "src/app.py",
    "src/lib/util.py",
    "src/main.md",
    "notes.txt",
    "vendor/x.c",
    "README.md",
]


class TestParseRules(unittest.TestCase):
    def test_comments_blanks_and_trailing_comments_are_handled(self) -> None:
        rules = parse_rules("# c\n\n  /a/b  @x  @y # trailing\n")
        self.assertEqual(len(rules), 1)
        self.assertEqual(rules[0].line, 3)
        self.assertEqual(rules[0].pattern, "/a/b")
        self.assertEqual(rules[0].owners, ("@x", "@y"))

    def test_pattern_without_owners_is_kept(self) -> None:
        rules = parse_rules("/vendor/\n")
        self.assertEqual(rules[0].owners, ())

    def test_non_string_content_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_rules(None)  # type: ignore[arg-type]


class TestMatchPath(unittest.TestCase):
    def test_anchored_pattern_matches_only_at_root(self) -> None:
        self.assertTrue(match_path("/build", "build/out.txt"))
        self.assertFalse(match_path("/build", "src/build/out.txt"))

    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertTrue(match_path("build", "src/build/out.txt"))
        self.assertTrue(match_path("*.md", "a/b/c.md"))
        self.assertFalse(match_path("*.md", "a/b/c.txt"))

    def test_interior_slash_anchors_pattern(self) -> None:
        self.assertTrue(match_path("doc/*.md", "doc/x.md"))
        self.assertFalse(match_path("doc/*.md", "other/doc/x.md"))

    def test_single_star_does_not_cross_directories(self) -> None:
        self.assertTrue(match_path("docs/*", "docs/a.md"))
        self.assertFalse(match_path("docs/*", "docs/a/b.md"))

    def test_trailing_slash_matches_directory_contents_only(self) -> None:
        self.assertTrue(match_path("docs/", "docs/a.md"))
        self.assertFalse(match_path("docs/", "docs"))

    def test_empty_or_non_string_arguments_rejected(self) -> None:
        with self.assertRaises(ValueError):
            match_path("", "a.py")
        with self.assertRaises(ValueError):
            match_path("*.py", "   ")
        with self.assertRaises(TypeError):
            match_path(1, "a.py")  # type: ignore[arg-type]


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        rules = parse_rules("* @a\n*.py @b\n/x.py @c\n")
        self.assertEqual(resolve_path(rules, "x.py"), ("@c",))
        self.assertEqual(resolve_path(rules, "y.py"), ("@b",))
        self.assertEqual(resolve_path(rules, "y.md"), ("@a",))

    def test_reversed_order_changes_winner(self) -> None:
        rules = parse_rules("*.py @b\n* @a\n")
        self.assertEqual(resolve_path(rules, "y.py"), ("@a",))

    def test_no_matching_rule_is_unowned(self) -> None:
        rules = parse_rules("/src/ @team\n")
        self.assertEqual(resolve_path(rules, "docs/readme.md"), ())

    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve_path(parse_rules("* @a\n"), "")


class TestAuditOwnership(unittest.TestCase):
    def setUp(self) -> None:
        self.result = audit_ownership(FILE, PATHS)

    def test_owners_per_path(self) -> None:
        owners = self.result["owners"]
        self.assertEqual(owners["README.md"], ["@docs-writer"])
        self.assertEqual(owners["docs/guide.md"], ["@docs-team"])
        self.assertEqual(owners["docs/api/x.md"], ["@docs-team"])
        self.assertEqual(owners["src/app.py"], ["@src-team"])
        self.assertEqual(owners["src/lib/util.py"], ["@src-team"])
        self.assertEqual(owners["src/main.md"], ["@md-owner"])
        self.assertEqual(owners["notes.txt"], ["@everyone"])
        self.assertEqual(owners["vendor/x.c"], [])

    def test_owned_and_unowned_partition_paths(self) -> None:
        self.assertEqual(self.result["unowned"], ["vendor/x.c"])
        self.assertEqual(
            self.result["owned"],
            [
                "README.md",
                "docs/api/x.md",
                "docs/guide.md",
                "notes.txt",
                "src/app.py",
                "src/lib/util.py",
                "src/main.md",
            ],
        )
        self.assertEqual(self.result["total"], 8)

    def test_per_owner_counts_are_sorted_and_exact(self) -> None:
        self.assertEqual(
            list(self.result["per_owner"].items()),
            [
                ("@docs-team", 2),
                ("@docs-writer", 1),
                ("@everyone", 1),
                ("@md-owner", 1),
                ("@src-team", 2),
            ],
        )

    def test_coverage_percent(self) -> None:
        self.assertEqual(self.result["coverage_percent"], 87.5)

    def test_shadowed_dead_rule_reported(self) -> None:
        self.assertEqual(
            self.result["issues"],
            [
                {
                    "line": 2,
                    "kind": "shadowed",
                    "message": "src/app.py: every matching path is overridden by line(s) 6",
                }
            ],
        )
        self.assertFalse(self.result["ok"])

    def test_invalid_owner_reported_and_skipped(self) -> None:
        result = audit_ownership("*.txt alice\n* @everyone\n", ["a.txt"])
        self.assertEqual(result["owners"], {"a.txt": ["@everyone"]})
        self.assertEqual(
            result["issues"],
            [
                {
                    "line": 1,
                    "kind": "invalid-owner",
                    "message": "*.txt: invalid owner(s) alice",
                }
            ],
        )
        self.assertFalse(result["ok"])

    def test_unowned_when_no_rules_match(self) -> None:
        result = audit_ownership("# only comments\n", ["a.py", "b.py"])
        self.assertEqual(result["unowned"], ["a.py", "b.py"])
        self.assertEqual(result["owned"], [])
        self.assertEqual(result["coverage_percent"], 0.0)
        self.assertEqual(result["per_owner"], {})
        self.assertFalse(result["ok"])

    def test_one_third_coverage_rounded(self) -> None:
        result = audit_ownership("/a.py @x\n", ["a.py", "b.py", "c.py"])
        self.assertEqual(result["coverage_percent"], 33.33)
        self.assertEqual(result["unowned"], ["b.py", "c.py"])

    def test_duplicate_paths_counted_once(self) -> None:
        result = audit_ownership("* @x\n", ["a.py", "a.py"])
        self.assertEqual(result["total"], 1)
        self.assertEqual(result["per_owner"], {"@x": 1})

    def test_empty_path_list_is_fully_covered(self) -> None:
        result = audit_ownership("* @x\n", [])
        self.assertEqual(
            result,
            {
                "owners": {},
                "owned": [],
                "unowned": [],
                "total": 0,
                "per_owner": {},
                "coverage_percent": 100.0,
                "issues": [],
                "ok": True,
            },
        )

    def test_clean_audit_is_ok(self) -> None:
        result = audit_ownership("* @x\n", ["a.py"])
        self.assertTrue(result["ok"])

    def test_malformed_inputs_rejected(self) -> None:
        with self.assertRaises(TypeError):
            audit_ownership(None, ["a.py"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            audit_ownership("* @x\n", [3])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            audit_ownership("* @x\n", ["  "])


if __name__ == "__main__":
    unittest.main()
