import unittest

from repo_ready.codeowners_audit_d27o10c_207 import audit_owners

PATHS = [
    "README.md",
    "app/main.py",
    "docs/guide.md",
    "docs/api/x.md",
    "vendor/lib.c",
    "src/gen.py",
    "src/a/gen.py",
]

CONTENT = """# owners
* @default
*.py @py-team
/docs/ @docs
/vendor/
src/**/gen.py @gen
*.py @late @bad-owner!
"""


class TestAuditOwners(unittest.TestCase):
    def test_precedence_and_counts_on_mixed_tree(self) -> None:
        result = audit_owners(CONTENT, PATHS)
        self.assertEqual(result["total"], 7)
        self.assertEqual(
            result["owned"],
            [
                "README.md",
                "app/main.py",
                "docs/api/x.md",
                "docs/guide.md",
                "src/a/gen.py",
                "src/gen.py",
            ],
        )
        self.assertEqual(result["unowned"], ["vendor/lib.c"])
        self.assertEqual(
            result["owner_counts"],
            {"@default": 1, "@docs": 2, "@gen": 2, "@py-team": 1},
        )
        self.assertEqual(result["coverage_percent"], 85.71)

    def test_invalid_owner_line_is_reported_and_ignored(self) -> None:
        result = audit_owners(CONTENT, PATHS)
        self.assertEqual(
            result["invalid_owners"],
            [{"line": 7, "message": "*.py: invalid owner(s) @bad-owner!"}],
        )
        self.assertEqual(result["dead_rules"], [])

    def test_dead_rule_is_detected(self) -> None:
        result = audit_owners("*.py @a\n*.py @b\n", ["x.py", "y.py"])
        self.assertEqual(result["dead_rules"], [1])
        self.assertEqual(result["owner_counts"], {"@b": 2})
        self.assertEqual(result["coverage_percent"], 100.0)

    def test_dead_rule_detected_alongside_unowned_paths(self) -> None:
        result = audit_owners("*.py @a\n*.py @b\n", ["x.py", "notes.txt"])
        self.assertEqual(result["dead_rules"], [1])
        self.assertEqual(result["unowned"], ["notes.txt"])

    def test_anchored_pattern_only_matches_at_root(self) -> None:
        result = audit_owners("/build @b\n", ["build/x.o", "src/build/x.o"])
        self.assertEqual(result["owned"], ["build/x.o"])
        self.assertEqual(result["unowned"], ["src/build/x.o"])
        self.assertEqual(result["coverage_percent"], 50.0)

    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        result = audit_owners("build @b\n", ["build/x.o", "src/build/x.o"])
        self.assertEqual(result["owned"], ["build/x.o", "src/build/x.o"])
        self.assertEqual(result["unowned"], [])
        self.assertEqual(result["owner_counts"], {"@b": 2})

    def test_unowned_when_no_rule_matches(self) -> None:
        result = audit_owners("*.py @a\n", ["a.txt"])
        self.assertEqual(result["owned"], [])
        self.assertEqual(result["unowned"], ["a.txt"])
        self.assertEqual(result["owner_counts"], {})
        self.assertEqual(result["coverage_percent"], 0.0)
        self.assertEqual(result["total"], 1)

    def test_rule_without_owners_leaves_paths_unowned(self) -> None:
        result = audit_owners("* @default\n/vendor/\n", ["vendor/a.c", "b.c"])
        self.assertEqual(result["unowned"], ["vendor/a.c"])
        self.assertEqual(result["owned"], ["b.c"])
        self.assertEqual(result["owner_counts"], {"@default": 1})

    def test_empty_path_list_is_fully_covered(self) -> None:
        result = audit_owners("* @default\n", [])
        self.assertEqual(
            result,
            {
                "total": 0,
                "owned": [],
                "unowned": [],
                "owner_counts": {},
                "coverage_percent": 100.0,
                "invalid_owners": [],
                "dead_rules": [],
            },
        )

    def test_empty_content_leaves_everything_unowned(self) -> None:
        result = audit_owners("", ["a.py"])
        self.assertEqual(result["unowned"], ["a.py"])
        self.assertEqual(result["coverage_percent"], 0.0)

    def test_duplicate_paths_are_counted_once(self) -> None:
        result = audit_owners("* @a\n", ["a.py", "a.py"])
        self.assertEqual(result["total"], 1)
        self.assertEqual(result["owner_counts"], {"@a": 1})

    def test_invalid_inputs_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            audit_owners(None, ["a.py"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            audit_owners("* @a\n", [b"a.py"])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            audit_owners("* @a\n", [""])
        with self.assertRaises(ValueError):
            audit_owners("* @a\n", ["   "])


class TestAuditOwnersEdgeCases(unittest.TestCase):
    def test_glob_and_directory_prefix_rules(self) -> None:
        content = "docs/* @d\nsrc/**/x @s\n"
        paths = ["docs/a.md", "docs/sub/b.md", "src/x", "src/a/b/x", "src/xy"]
        result = audit_owners(content, paths)
        self.assertEqual(result["owned"], ["docs/a.md", "src/a/b/x", "src/x"])
        self.assertEqual(result["unowned"], ["docs/sub/b.md", "src/xy"])
        self.assertEqual(result["owner_counts"], {"@d": 1, "@s": 2})
        self.assertEqual(result["coverage_percent"], 60.0)
        self.assertEqual(result["dead_rules"], [])

    def test_path_with_several_owners_counts_for_each(self) -> None:
        result = audit_owners("* @a @b\n", ["x", "y/z"])
        self.assertEqual(result["owner_counts"], {"@a": 2, "@b": 2})
        self.assertEqual(result["coverage_percent"], 100.0)

    def test_team_and_email_owners_are_valid(self) -> None:
        result = audit_owners("* @org/team dev@example.com\n", ["a"])
        self.assertEqual(result["invalid_owners"], [])
        self.assertEqual(
            result["owner_counts"], {"@org/team": 1, "dev@example.com": 1}
        )

    def test_coverage_percent_is_rounded_to_two_decimals(self) -> None:
        result = audit_owners("*.py @a\n", ["a.py", "b.txt", "c.txt"])
        self.assertEqual(result["coverage_percent"], 33.33)

    def test_result_is_independent_of_path_order(self) -> None:
        content = "* @a\n*.py @b\n"
        forward = audit_owners(content, ["x.py", "d/y.txt", "z.md"])
        reverse = audit_owners(content, ["z.md", "d/y.txt", "x.py"])
        self.assertEqual(forward, reverse)
        self.assertEqual(forward["owned"], ["d/y.txt", "x.py", "z.md"])

    def test_valid_call_after_rejected_call_still_works(self) -> None:
        with self.assertRaises(ValueError):
            audit_owners("* @a\n", ["a.py", ""])
        result = audit_owners("* @a\n", ["a.py"])
        self.assertEqual(result["owned"], ["a.py"])
        self.assertEqual(result["owner_counts"], {"@a": 1})


if __name__ == "__main__":
    unittest.main()
