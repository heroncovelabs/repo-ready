import unittest

from repo_ready.codeowners_audit_d25o2_133 import (
    audit_ownership,
    coverage_percent,
    effective_owners,
    parse_rules,
    resolve_file_owners,
)

CONTENT = """\
# global owners
*       @acme/core
/docs/  @acme/docs   # docs team
*.md    writer@example.com
/src/app/**  @alice
"""


class TestEffectiveOwners(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        self.assertEqual(effective_owners(CONTENT, "src/app/main.py"), ("@alice",))
        self.assertEqual(effective_owners(CONTENT, "lib/x.py"), ("@acme/core",))

    def test_later_rule_overrides_earlier_for_same_path(self) -> None:
        content = "*.py @one\nmod/*.py @two\n"
        self.assertEqual(effective_owners(content, "mod/a.py"), ("@two",))
        self.assertEqual(effective_owners(content, "other/a.py"), ("@one",))

    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertEqual(effective_owners(CONTENT, "a/b/readme.md"), ("writer@example.com",))

    def test_anchored_directory_only_matches_at_root(self) -> None:
        self.assertEqual(effective_owners(CONTENT, "docs/index.html"), ("@acme/docs",))
        self.assertEqual(effective_owners(CONTENT, "pkg/docs/index.html"), ("@acme/core",))

    def test_path_with_no_matching_rule_is_unowned(self) -> None:
        content = "/src/ @team-a\n"
        self.assertEqual(effective_owners(content, "README"), ())

    def test_rule_without_owners_clears_ownership(self) -> None:
        content = "* @acme/core\n/vendor/\n"
        self.assertEqual(effective_owners(content, "vendor/lib.c"), ())
        self.assertEqual(effective_owners(content, "src/a.c"), ("@acme/core",))

    def test_invalid_owner_rule_is_skipped(self) -> None:
        content = "* @acme/core\n*.py @not valid!\n"
        self.assertEqual(effective_owners(content, "a.py"), ("@acme/core",))

    def test_empty_content_has_no_owners(self) -> None:
        self.assertEqual(effective_owners("", "a.py"), ())

    def test_rejects_bad_inputs(self) -> None:
        with self.assertRaises(TypeError):
            effective_owners(None, "a.py")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            effective_owners(CONTENT, None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            effective_owners(CONTENT, "   ")


class TestAuditOwnership(unittest.TestCase):
    def test_partitions_and_counts_per_owner(self) -> None:
        paths = ["src/app/main.py", "lib/x.py", "docs/index.html", "README.md", "a/b/readme.md"]
        result = audit_ownership(CONTENT, paths)
        self.assertEqual(result["total"], 5)
        self.assertEqual(result["unowned"], [])
        self.assertEqual(
            result["owned"],
            sorted(paths),
        )
        self.assertEqual(
            result["owner_counts"],
            {
                "@acme/core": 1,
                "@acme/docs": 1,
                "@alice": 1,
                "writer@example.com": 2,
            },
        )
        self.assertEqual(result["coverage_percent"], 100.0)
        self.assertTrue(result["ok"])

    def test_unowned_files_reduce_coverage(self) -> None:
        content = "/src/ @team-a\n"
        result = audit_ownership(content, ["src/a.py", "README", "docs/x"])
        self.assertEqual(result["owned"], ["src/a.py"])
        self.assertEqual(result["unowned"], ["README", "docs/x"])
        self.assertEqual(result["owner_counts"], {"@team-a": 1})
        self.assertEqual(result["coverage_percent"], 33.33)
        self.assertFalse(result["ok"])

    def test_duplicate_paths_counted_once(self) -> None:
        result = audit_ownership("* @a\n", ["x.py", "x.py", "y.py"])
        self.assertEqual(result["total"], 2)
        self.assertEqual(result["owner_counts"], {"@a": 2})

    def test_empty_file_list_is_full_coverage(self) -> None:
        result = audit_ownership("* @a\n", [])
        self.assertEqual(
            result,
            {
                "total": 0,
                "owned": [],
                "unowned": [],
                "owner_counts": {},
                "coverage_percent": 100.0,
                "issues": [],
                "ok": True,
            },
        )

    def test_invalid_owner_reported_with_line(self) -> None:
        content = "* @a\n\n# c\n*.py @bad!handle\n"
        result = audit_ownership(content, ["a.py"])
        self.assertEqual(len(result["issues"]), 1)
        issue = result["issues"][0]
        self.assertEqual(issue["line"], 4)
        self.assertEqual(issue["kind"], "invalid-owner")
        self.assertFalse(result["ok"])

    def test_shadowed_rule_reported(self) -> None:
        content = "*.py @old\n* @new\n"
        result = audit_ownership(content, ["a.py", "b.py"])
        self.assertEqual(
            result["issues"],
            [
                {
                    "line": 1,
                    "kind": "shadowed",
                    "message": "*.py: every matching path is overridden by line(s) 2",
                }
            ],
        )
        self.assertEqual(result["owner_counts"], {"@new": 2})

    def test_shadowed_rule_with_no_matching_paths_is_not_reported(self) -> None:
        content = "*.rs @rust\n* @new\n"
        result = audit_ownership(content, ["a.py"])
        self.assertEqual(result["issues"], [])

    def test_rejects_malformed_inputs(self) -> None:
        with self.assertRaises(TypeError):
            audit_ownership(None, ["a"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            audit_ownership("* @a\n", "a.py")
        with self.assertRaises(TypeError):
            audit_ownership("* @a\n", [1])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            audit_ownership("* @a\n", [""])


class TestParseRules(unittest.TestCase):
    def test_skips_comments_and_blank_lines_keeping_line_numbers(self) -> None:
        content = "# header\n\n*.py @a  # trailing\n  # indented comment\n/docs/ @b @c\n"
        rules = parse_rules(content)
        self.assertEqual(
            [(r.line, r.pattern, r.owners) for r in rules],
            [(3, "*.py", ("@a",)), (5, "/docs/", ("@b", "@c"))],
        )

    def test_escaped_hash_pattern_is_kept(self) -> None:
        rules = parse_rules("\\#notes @a\n")
        self.assertEqual(rules[0].pattern, "\\#notes")
        self.assertTrue(rules[0].matches("#notes"))

    def test_pattern_without_owners_has_empty_owner_tuple(self) -> None:
        rules = parse_rules("/vendor/\n")
        self.assertEqual(rules[0].owners, ())

    def test_empty_content_has_no_rules(self) -> None:
        self.assertEqual(parse_rules(""), ())

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_rules(None)  # type: ignore[arg-type]


class TestResolveFileOwners(unittest.TestCase):
    def test_maps_each_path_to_its_owners_sorted(self) -> None:
        result = resolve_file_owners(CONTENT, ["src/app/main.py", "lib/x.py", "README"])
        self.assertEqual(
            result,
            {
                "README": ("@acme/core",),
                "lib/x.py": ("@acme/core",),
                "src/app/main.py": ("@alice",),
            },
        )
        self.assertEqual(list(result), ["README", "lib/x.py", "src/app/main.py"])

    def test_unowned_path_maps_to_empty_tuple(self) -> None:
        result = resolve_file_owners("/src/ @team-a\n", ["src/a.py", "docs/b.md"])
        self.assertEqual(result, {"docs/b.md": (), "src/a.py": ("@team-a",)})

    def test_empty_file_list_gives_empty_mapping(self) -> None:
        self.assertEqual(resolve_file_owners(CONTENT, []), {})

    def test_rejects_malformed_inputs(self) -> None:
        with self.assertRaises(TypeError):
            resolve_file_owners(None, ["a"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            resolve_file_owners(CONTENT, "a.py")
        with self.assertRaises(ValueError):
            resolve_file_owners(CONTENT, [" "])


class TestCoveragePercent(unittest.TestCase):
    def test_rounds_to_two_places(self) -> None:
        from fractions import Fraction

        self.assertEqual(coverage_percent(Fraction(2, 3)), 66.67)
        self.assertEqual(coverage_percent(Fraction(1, 4)), 25.0)
        self.assertEqual(coverage_percent(Fraction(0)), 0.0)


if __name__ == "__main__":
    unittest.main()
