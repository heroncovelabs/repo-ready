import unittest

from repo_ready.codeowners_audit_d25o6b_172 import audit_coverage, resolve_effective_owners

# Line numbers: 1 comment, 2 "*", 3 "*.py", 4 "/src/", 5 "docs/",
# 6 "legacy/" (no owners), 7 invalid owner token.
CONTENT = (
    "# header\n"
    "* @default\n"
    "*.py @py\n"
    "/src/ @src\n"
    "docs/ @docs\n"
    "legacy/\n"
    "old.txt @bad-owner!!\n"
)
PATHS = [
    "README.md",
    "app.py",
    "src/main.py",
    "docs/guide.md",
    "legacy/x.txt",
    "old.txt",
    "src/app.py",
]


class TestCoverageAudit(unittest.TestCase):
    def test_full_report_for_mixed_repository(self) -> None:
        result = audit_coverage(CONTENT, PATHS)
        self.assertEqual(result["total"], 7)
        self.assertEqual(result["owned"], 6)
        self.assertEqual(result["unowned"], 1)
        self.assertEqual(result["unowned_files"], ["legacy/x.txt"])
        self.assertEqual(
            result["owner_counts"],
            {"@default": 2, "@docs": 1, "@py": 1, "@src": 2},
        )
        self.assertEqual(result["coverage_percent"], 85.71)
        self.assertEqual(
            result["issues"],
            [
                {
                    "line": 7,
                    "kind": "invalid-owner",
                    "message": "old.txt: invalid owner(s) @bad-owner!!",
                }
            ],
        )

    def test_owner_counts_are_sorted_and_deterministic(self) -> None:
        first = audit_coverage(CONTENT, PATHS)
        second = audit_coverage(CONTENT, list(reversed(PATHS)))
        self.assertEqual(first, second)
        self.assertEqual(list(first["owner_counts"]), ["@default", "@docs", "@py", "@src"])

    def test_multiple_owners_each_count_the_file(self) -> None:
        result = audit_coverage("*.py @a @b\n", ["x.py"])
        self.assertEqual(result["owner_counts"], {"@a": 1, "@b": 1})
        self.assertEqual(result["coverage_percent"], 100.0)

    def test_duplicate_paths_count_once(self) -> None:
        result = audit_coverage("*.py @a\n", ["x.py", "x.py"])
        self.assertEqual(result["total"], 1)
        self.assertEqual(result["owner_counts"], {"@a": 1})

    def test_empty_tracked_list_is_fully_covered(self) -> None:
        self.assertEqual(
            audit_coverage("* @a\n", []),
            {
                "total": 0,
                "owned": 0,
                "unowned": 0,
                "unowned_files": [],
                "owner_counts": {},
                "coverage_percent": 100.0,
                "issues": [],
            },
        )

    def test_no_rules_leaves_everything_unowned(self) -> None:
        result = audit_coverage("# only comments\n", ["a.py", "b/c.md"])
        self.assertEqual(result["unowned_files"], ["a.py", "b/c.md"])
        self.assertEqual(result["coverage_percent"], 0.0)
        self.assertEqual(result["owner_counts"], {})

    def test_coverage_is_rounded_to_two_decimals(self) -> None:
        result = audit_coverage("docs/ @d\n", ["docs/a", "x", "y"])
        self.assertEqual(result["owned"], 1)
        self.assertEqual(result["coverage_percent"], 33.33)

    def test_shadowed_rule_is_reported(self) -> None:
        result = audit_coverage("*.js @js\n*.js @other\n", ["a.js"])
        self.assertEqual(
            result["issues"],
            [
                {
                    "line": 1,
                    "kind": "shadowed",
                    "message": "*.js: every matching path is overridden by line(s) 2",
                }
            ],
        )
        self.assertEqual(result["owner_counts"], {"@other": 1})


class TestPrecedenceAndAnchoring(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        result = audit_coverage(
            "* @a\n*.md @b\n/README.md @c\n",
            ["README.md", "x.md", "x.py"],
        )
        self.assertEqual(result["owner_counts"], {"@a": 1, "@b": 1, "@c": 1})
        self.assertEqual(result["unowned"], 0)

    def test_anchored_pattern_only_matches_at_root(self) -> None:
        result = audit_coverage("/build/ @x\n", ["build/out.o", "src/build/out.o"])
        self.assertEqual(result["owner_counts"], {"@x": 1})
        self.assertEqual(result["unowned_files"], ["src/build/out.o"])

    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        result = audit_coverage("build/ @y\n", ["build/out.o", "src/build/out.o"])
        self.assertEqual(result["owner_counts"], {"@y": 2})
        self.assertEqual(result["unowned_files"], [])

    def test_empty_owner_rule_makes_matches_unowned(self) -> None:
        result = audit_coverage("* @a\nvendor/\n", ["vendor/lib.js", "app.js"])
        self.assertEqual(result["unowned_files"], ["vendor/lib.js"])
        self.assertEqual(result["owner_counts"], {"@a": 1})
        self.assertEqual(result["coverage_percent"], 50.0)


class TestEffectiveOwners(unittest.TestCase):
    def test_maps_each_path_to_its_winning_owners(self) -> None:
        result = resolve_effective_owners(CONTENT, ["legacy/x.txt", "src/app.py", "README.md"])
        self.assertEqual(
            result,
            {
                "README.md": ("@default",),
                "legacy/x.txt": (),
                "src/app.py": ("@src",),
            },
        )

    def test_empty_list_gives_empty_mapping(self) -> None:
        self.assertEqual(resolve_effective_owners("* @a\n", []), {})

    def test_invalid_path_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve_effective_owners("* @a\n", [""])


class TestInvalidInputs(unittest.TestCase):
    def test_non_string_content_rejected(self) -> None:
        with self.assertRaises(TypeError):
            audit_coverage(None, ["a.py"])  # type: ignore[arg-type]

    def test_non_string_path_rejected(self) -> None:
        with self.assertRaises(TypeError):
            audit_coverage("* @a\n", [3])  # type: ignore[list-item]

    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(ValueError):
            audit_coverage("* @a\n", ["a.py", ""])

    def test_blank_path_rejected(self) -> None:
        with self.assertRaises(ValueError):
            audit_coverage("* @a\n", ["   "])


if __name__ == "__main__":
    unittest.main()
