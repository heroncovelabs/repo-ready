import unittest

from repo_ready.codeowners_audit_d27o9b_097 import (
    audit_coverage,
    parse_rules,
    resolve_effective_owners,
)

BASE = (
    "# owners\n"
    "* @default\n"
    "*.js @js\n"
    "/web/ @web\n"
    "/vendor/\n"
    "*.md @docs bad_owner\n"
)

BASE_PATHS = [
    "web/app.js",
    "vendor/lib.c",
    "README.md",
    "lib/app.js",
    "src/main.c",
    "web/index.md",
    "lib/app.js",
]


class TestPrecedenceAndUnowned(unittest.TestCase):
    def test_base_summary_is_exact(self) -> None:
        result = audit_coverage(BASE, BASE_PATHS)
        self.assertEqual(result["total_files"], 6)
        self.assertEqual(result["owned_files"], 5)
        self.assertEqual(result["unowned_files"], 1)
        self.assertEqual(result["unowned_paths"], ["vendor/lib.c"])
        self.assertEqual(
            result["per_owner_counts"], {"@default": 2, "@js": 1, "@web": 2}
        )
        self.assertEqual(result["coverage_percent"], 83.33)

    def test_invalid_owner_reported_and_line_skipped(self) -> None:
        result = audit_coverage(BASE, BASE_PATHS)
        self.assertEqual(
            result["invalid_owners"], [{"line": 6, "owner": "bad_owner"}]
        )
        self.assertEqual(
            result["issues"], ["*.md: invalid owner(s) bad_owner"]
        )
        self.assertEqual(result["dead_rules"], [])

    def test_no_dead_rule_when_every_rule_wins_something(self) -> None:
        result = audit_coverage("* @a\n*.py @b\n", ["x.py", "y.txt"])
        self.assertEqual(result["dead_rules"], [])
        self.assertEqual(result["per_owner_counts"], {"@a": 1, "@b": 1})

    def test_empty_owner_rule_makes_matching_paths_unowned(self) -> None:
        result = audit_coverage("/vendor/\n", ["vendor/a", "b/c"])
        self.assertEqual(result["unowned_paths"], ["b/c", "vendor/a"])
        self.assertEqual(result["owned_files"], 0)
        self.assertEqual(result["coverage_percent"], 0.0)
        self.assertEqual(result["per_owner_counts"], {})


class TestDeadRules(unittest.TestCase):
    def test_fully_overridden_rule_is_dead(self) -> None:
        result = audit_coverage("*.py @a\n*.py @b\n", ["x.py"])
        self.assertEqual(result["dead_rules"], [1])
        self.assertEqual(result["per_owner_counts"], {"@b": 1})
        self.assertEqual(result["coverage_percent"], 100.0)
        self.assertEqual(
            result["issues"],
            ["*.py: every matching path is overridden by line(s) 2"],
        )

    def test_rule_matching_nothing_is_not_reported_dead(self) -> None:
        result = audit_coverage("*.py @a\n*.go @b\n", ["x.py"])
        self.assertEqual(result["dead_rules"], [])


class TestAnchoring(unittest.TestCase):
    def test_anchored_pattern_only_matches_root(self) -> None:
        result = audit_coverage("/x.md @a\n", ["x.md", "guide/x.md"])
        self.assertEqual(result["unowned_paths"], ["guide/x.md"])
        self.assertEqual(result["coverage_percent"], 50.0)

    def test_unanchored_pattern_matches_any_depth(self) -> None:
        result = audit_coverage("*.md @m\n", ["x.md", "guide/x.md"])
        self.assertEqual(result["unowned_paths"], [])
        self.assertEqual(result["per_owner_counts"], {"@m": 2})

    def test_single_star_directory_only_matches_direct_children(self) -> None:
        result = audit_coverage("/docs/* @d\n", ["docs/a.md", "docs/sub/b.md"])
        self.assertEqual(result["unowned_paths"], ["docs/sub/b.md"])
        self.assertEqual(result["per_owner_counts"], {"@d": 1})
        self.assertEqual(result["coverage_percent"], 50.0)


class TestEdgeCases(unittest.TestCase):
    def test_empty_tracked_list_is_fully_covered(self) -> None:
        result = audit_coverage("* @x\n", [])
        self.assertEqual(
            result,
            {
                "total_files": 0,
                "owned_files": 0,
                "unowned_files": 0,
                "unowned_paths": [],
                "per_owner_counts": {},
                "coverage_percent": 100.0,
                "dead_rules": [],
                "invalid_owners": [],
                "issues": [],
            },
        )

    def test_duplicate_paths_counted_once(self) -> None:
        result = audit_coverage("* @x\n", ["a.py", "a.py"])
        self.assertEqual(result["total_files"], 1)
        self.assertEqual(result["per_owner_counts"], {"@x": 1})

    def test_output_is_deterministic(self) -> None:
        first = audit_coverage(BASE, BASE_PATHS)
        second = audit_coverage(BASE, list(reversed(BASE_PATHS)))
        self.assertEqual(first, second)

    def test_non_string_content_rejected(self) -> None:
        with self.assertRaises(TypeError):
            audit_coverage(None, ["a.py"])  # type: ignore[arg-type]

    def test_single_string_as_paths_rejected(self) -> None:
        with self.assertRaises(TypeError):
            audit_coverage("* @x\n", "a.py")

    def test_non_string_path_rejected(self) -> None:
        with self.assertRaises(TypeError):
            audit_coverage("* @x\n", ["a.py", 3])  # type: ignore[list-item]

    def test_empty_or_blank_path_rejected(self) -> None:
        for bad in ("", "   "):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    audit_coverage("* @x\n", [bad])


class TestParseRules(unittest.TestCase):
    def test_comments_and_blank_lines_produce_no_rule(self) -> None:
        rules = parse_rules("# only a comment\n\n*.py @py  # note\n")
        self.assertEqual(rules, [{"line": 3, "pattern": "*.py", "owners": ["@py"]}])

    def test_rule_without_owners_has_empty_owner_list(self) -> None:
        rules = parse_rules("/vendor/\n")
        self.assertEqual(rules, [{"line": 1, "pattern": "/vendor/", "owners": []}])

    def test_empty_content_has_no_rules(self) -> None:
        self.assertEqual(parse_rules(""), [])

    def test_non_string_content_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_rules(None)  # type: ignore[arg-type]


class TestResolveEffectiveOwners(unittest.TestCase):
    def test_last_matching_rule_wins_per_path(self) -> None:
        result = resolve_effective_owners(
            BASE, ["web/app.js", "vendor/lib.c", "README.md", "src/main.c"]
        )
        self.assertEqual(
            result,
            {
                "README.md": ["@default"],
                "src/main.c": ["@default"],
                "vendor/lib.c": [],
                "web/app.js": ["@web"],
            },
        )

    def test_invalid_owner_line_is_skipped_when_resolving(self) -> None:
        result = resolve_effective_owners(BASE, ["web/index.md", "guide/index.md"])
        self.assertEqual(
            result, {"guide/index.md": ["@default"], "web/index.md": ["@web"]}
        )

    def test_unmatched_path_has_no_owners(self) -> None:
        result = resolve_effective_owners("*.py @py\n", ["main.go"])
        self.assertEqual(result, {"main.go": []})

    def test_empty_path_list_gives_empty_mapping(self) -> None:
        self.assertEqual(resolve_effective_owners("* @x\n", []), {})

    def test_duplicate_paths_appear_once(self) -> None:
        result = resolve_effective_owners("* @x\n", ["a.py", "a.py"])
        self.assertEqual(result, {"a.py": ["@x"]})

    def test_rejects_bad_input(self) -> None:
        with self.assertRaises(TypeError):
            resolve_effective_owners(None, ["a.py"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            resolve_effective_owners("* @x\n", "a.py")
        with self.assertRaises(ValueError):
            resolve_effective_owners("* @x\n", [""])


class TestOwnerCountsMultiOwner(unittest.TestCase):
    def test_file_counts_once_for_each_owner_of_winning_rule(self) -> None:
        result = audit_coverage("*.py @a @b\n", ["x.py", "y.py"])
        self.assertEqual(result["per_owner_counts"], {"@a": 2, "@b": 2})
        self.assertEqual(result["owned_files"], 2)


if __name__ == "__main__":
    unittest.main()
