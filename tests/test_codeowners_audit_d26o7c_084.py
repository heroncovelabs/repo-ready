import unittest

from repo_ready.codeowners_audit_d26o7c_084 import (
    audit_repo_codeowners,
    is_valid_owner,
    parse_codeowners,
    resolve_file_owners,
    resolve_owners,
)

CONTENT = """\
# comment
* @global
docs/ @docs-team
/src/ @src-team
*.py @py-owner
/src/legacy/
bad/ not-an-owner
"""

PATHS = [
    "README.md",
    "docs/guide.md",
    "src/app.py",
    "src/legacy/old.py",
    "src/util.txt",
    "bad/x.txt",
    "docs/guide.md",
    "lib/tool.py",
]


class TestCodeownersAudit(unittest.TestCase):
    def test_full_report_for_mixed_file(self) -> None:
        result = audit_repo_codeowners(CONTENT, PATHS)
        self.assertEqual(result["rule_count"], 6)
        self.assertEqual(result["total"], 7)
        self.assertEqual(
            result["owned"],
            ["README.md", "bad/x.txt", "docs/guide.md", "lib/tool.py", "src/app.py", "src/util.txt"],
        )
        self.assertEqual(result["unowned"], ["src/legacy/old.py"])
        self.assertEqual(
            result["owner_counts"],
            {"@docs-team": 1, "@global": 2, "@py-owner": 2, "@src-team": 1},
        )
        self.assertEqual(result["coverage_percent"], 85.71)
        self.assertEqual(
            result["issues"],
            [
                {
                    "line": 7,
                    "kind": "invalid-owner",
                    "message": "bad/: invalid owner(s) not-an-owner",
                }
            ],
        )
        self.assertFalse(result["ok"])

    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @a\n*.py @b\n/src/ @c\n")
        self.assertEqual(resolve_owners(rules, "src/app.py"), ("@c",))
        self.assertEqual(resolve_owners(rules, "lib/app.py"), ("@b",))
        self.assertEqual(resolve_owners(rules, "lib/app.txt"), ("@a",))

    def test_anchored_pattern_only_matches_at_root(self) -> None:
        rules = parse_codeowners("/src/ @root\n")
        self.assertEqual(resolve_owners(rules, "src/x.py"), ("@root",))
        self.assertEqual(resolve_owners(rules, "lib/src/x.py"), ())

    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        rules = parse_codeowners("src/ @any\n")
        self.assertEqual(resolve_owners(rules, "src/x.py"), ("@any",))
        self.assertEqual(resolve_owners(rules, "lib/src/x.py"), ("@any",))

    def test_star_in_directory_only_matches_direct_children(self) -> None:
        rules = parse_codeowners("docs/* @docs\n")
        self.assertEqual(resolve_owners(rules, "docs/a.md"), ("@docs",))
        self.assertEqual(resolve_owners(rules, "docs/sub/b.md"), ())

    def test_dead_rule_reported_as_shadowed(self) -> None:
        result = audit_repo_codeowners("docs/ @a\n*.md @b\n", ["docs/x.md"])
        self.assertEqual(result["owned"], ["docs/x.md"])
        self.assertEqual(result["owner_counts"], {"@b": 1})
        self.assertEqual(result["coverage_percent"], 100.0)
        self.assertEqual(
            result["issues"],
            [
                {
                    "line": 1,
                    "kind": "shadowed",
                    "message": "docs/: every matching path is overridden by line(s) 2",
                }
            ],
        )
        self.assertFalse(result["ok"])

    def test_unowned_when_no_rule_matches(self) -> None:
        result = audit_repo_codeowners("/src/ @a\n", ["other/file.txt", "src/a.py"])
        self.assertEqual(result["owned"], ["src/a.py"])
        self.assertEqual(result["unowned"], ["other/file.txt"])
        self.assertEqual(result["coverage_percent"], 50.0)
        self.assertFalse(result["ok"])

    def test_empty_rule_makes_paths_unowned(self) -> None:
        result = audit_repo_codeowners("* @a\n/vendor/\n", ["vendor/x.go"])
        self.assertEqual(result["unowned"], ["vendor/x.go"])
        self.assertEqual(result["owner_counts"], {})

    def test_invalid_owner_rule_is_skipped_when_resolving(self) -> None:
        result = audit_repo_codeowners("* @a\n*.py not-valid\n", ["x.py"])
        self.assertEqual(result["owned"], ["x.py"])
        self.assertEqual(result["owner_counts"], {"@a": 1})
        self.assertEqual(result["issues"][0]["kind"], "invalid-owner")
        self.assertEqual(result["issues"][0]["line"], 2)

    def test_invalid_only_rule_leaves_path_unowned(self) -> None:
        result = audit_repo_codeowners("* bogus\n", ["a.txt"])
        self.assertEqual(result["unowned"], ["a.txt"])
        self.assertEqual(result["coverage_percent"], 0.0)

    def test_fully_owned_tree_is_ok(self) -> None:
        result = audit_repo_codeowners("* @a\n", ["a.txt", "b/c.txt"])
        self.assertTrue(result["ok"])
        self.assertEqual(result["issues"], [])
        self.assertEqual(result["owner_counts"], {"@a": 2})

    def test_empty_inputs(self) -> None:
        result = audit_repo_codeowners("", [])
        self.assertEqual(
            result,
            {
                "rule_count": 0,
                "total": 0,
                "owned": [],
                "unowned": [],
                "owner_counts": {},
                "coverage_percent": 100.0,
                "issues": [],
                "ok": True,
            },
        )

    def test_duplicates_are_counted_once(self) -> None:
        result = audit_repo_codeowners("* @a\n", ["a.txt", "a.txt"])
        self.assertEqual(result["total"], 1)
        self.assertEqual(result["owner_counts"], {"@a": 1})

    def test_parse_codeowners_skips_comments_and_blanks(self) -> None:
        rules = parse_codeowners("# head\n\n*.py @a # trailing\n")
        self.assertEqual(len(rules), 1)
        self.assertEqual(rules[0].line, 3)
        self.assertEqual(rules[0].pattern, "*.py")
        self.assertEqual(rules[0].owners, ("@a",))

    def test_is_valid_owner_handles(self) -> None:
        self.assertTrue(is_valid_owner("@octo-cat"))
        self.assertTrue(is_valid_owner("@org/team-name"))
        self.assertTrue(is_valid_owner("dev@example.com"))
        self.assertFalse(is_valid_owner("octo"))
        self.assertFalse(is_valid_owner("@-bad"))

    def test_resolve_file_owners_per_path(self) -> None:
        mapping = resolve_file_owners(
            "* @a\n/src/ @b\n/src/gen/\n", ["src/x.py", "src/gen/y.py", "README.md", "src/x.py"]
        )
        self.assertEqual(
            mapping,
            {
                "README.md": ("@a",),
                "src/gen/y.py": (),
                "src/x.py": ("@b",),
            },
        )

    def test_resolve_file_owners_rejects_malformed_inputs(self) -> None:
        with self.assertRaises(TypeError):
            resolve_file_owners(None, ["a"])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            resolve_file_owners("* @a\n", [" "])

    def test_rejects_malformed_inputs(self) -> None:
        with self.assertRaises(TypeError):
            audit_repo_codeowners(None, ["a.txt"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            audit_repo_codeowners("* @a\n", [3])  # type: ignore[list-item]
        for blank in ("", "   "):
            with self.subTest(blank=blank):
                with self.assertRaises(ValueError):
                    audit_repo_codeowners("* @a\n", [blank])


if __name__ == "__main__":
    unittest.main()
