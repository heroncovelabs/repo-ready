import unittest

from repo_ready.codeowners_audit_d25o6a_045 import audit_ownership


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins_and_earlier_rule_loses(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        result = audit_ownership(content, ["README.md", "lib/app.js", "web/app.js"])
        self.assertEqual(result["owner_counts"], {"@default": 1, "@js": 1, "@web": 1})
        self.assertEqual(result["unowned"], [])
        self.assertTrue(result["ok"])

    def test_later_broad_rule_overrides_earlier_specific_rule(self) -> None:
        content = "/web/ @web\n* @default\n"
        result = audit_ownership(content, ["web/app.js"])
        self.assertEqual(result["owner_counts"], {"@default": 1})
        self.assertEqual(result["shadowed_lines"], [1])

    def test_rule_without_owners_clears_ownership(self) -> None:
        content = "* @default\n/vendor/\n"
        result = audit_ownership(content, ["vendor/lib.c", "src/main.c"])
        self.assertEqual(result["unowned"], ["vendor/lib.c"])
        self.assertEqual(result["owner_counts"], {"@default": 1})
        self.assertEqual(result["coverage_percent"], 50.0)


class TestParsingAndWildcards(unittest.TestCase):
    def test_comments_and_blank_lines_are_ignored(self) -> None:
        content = "# header comment\n\n*.py @py  # trailing comment\n"
        result = audit_ownership(content, ["a.py", "b.txt"])
        self.assertEqual(result["owned"], ["a.py"])
        self.assertEqual(result["unowned"], ["b.txt"])
        self.assertEqual(result["shadowed_lines"], [])
        self.assertEqual(result["invalid_owner_lines"], [])

    def test_glob_wildcards_and_double_star(self) -> None:
        content = "docs/* @docs\n/logs/** @logs\n**/tmp @tmp\n"
        paths = ["docs/a.md", "docs/x/b.md", "logs/q/r.log", "app/tmp", "tmpx"]
        result = audit_ownership(content, paths)
        self.assertEqual(result["effective_owners"]["docs/a.md"], ["@docs"])
        self.assertEqual(result["effective_owners"]["docs/x/b.md"], [])
        self.assertEqual(result["effective_owners"]["logs/q/r.log"], ["@logs"])
        self.assertEqual(result["effective_owners"]["app/tmp"], ["@tmp"])
        self.assertEqual(result["effective_owners"]["tmpx"], [])

    def test_effective_owners_lists_every_path(self) -> None:
        result = audit_ownership("*.py @a @b\n", ["x.py", "y.md"])
        self.assertEqual(
            result["effective_owners"], {"x.py": ["@a", "@b"], "y.md": []}
        )
        self.assertEqual(result["owner_counts"], {"@a": 1, "@b": 1})


class TestAnchoring(unittest.TestCase):
    def test_unanchored_name_matches_any_depth(self) -> None:
        result = audit_ownership("docs/ @docs\n", ["a/docs/x.md", "docs/y.md"])
        self.assertEqual(result["owner_counts"], {"@docs": 2})

    def test_anchored_directory_matches_only_at_root(self) -> None:
        result = audit_ownership("/docs/ @docs\n", ["docs/a.md", "src/docs/b.md"])
        self.assertEqual(result["owned"], ["docs/a.md"])
        self.assertEqual(result["unowned"], ["src/docs/b.md"])
        self.assertEqual(result["coverage_percent"], 50.0)


class TestDeadRules(unittest.TestCase):
    def test_fully_overridden_rule_is_reported_as_shadowed(self) -> None:
        result = audit_ownership("*.py @py\n* @all\n", ["a.py", "b.py"])
        self.assertEqual(result["shadowed_lines"], [1])
        self.assertEqual(result["owner_counts"], {"@all": 2})
        self.assertFalse(result["ok"])

    def test_rule_with_no_matching_paths_is_not_shadowed(self) -> None:
        result = audit_ownership("*.go @go\n", ["a.py"])
        self.assertEqual(result["shadowed_lines"], [])
        self.assertEqual(result["unowned"], ["a.py"])

    def test_invalid_owner_line_reported_and_grants_nothing(self) -> None:
        result = audit_ownership("* nobody\n", ["a"])
        self.assertEqual(result["invalid_owner_lines"], [1])
        self.assertEqual(result["unowned"], ["a"])
        self.assertEqual(result["owner_counts"], {})
        self.assertEqual(result["coverage_percent"], 0.0)


class TestUnownedAndCounts(unittest.TestCase):
    def test_unowned_files_and_percentage(self) -> None:
        content = "*.py @py\n/vendor/\n"
        paths = ["a.py", "b.py", "vendor/c.py", "README.md", "./a.py"]
        result = audit_ownership(content, paths)
        self.assertEqual(result["total"], 4)
        self.assertEqual(result["owned"], ["a.py", "b.py"])
        self.assertEqual(result["unowned"], ["README.md", "vendor/c.py"])
        self.assertEqual(result["owner_counts"], {"@py": 2})
        self.assertEqual(result["coverage_percent"], 50.0)
        self.assertFalse(result["ok"])

    def test_rounded_percentage_is_exact_to_two_decimals(self) -> None:
        result = audit_ownership("/src/ @src\n", ["src/a", "src/b", "c"])
        self.assertEqual(result["coverage_percent"], 66.67)

    def test_counts_are_sorted_by_owner(self) -> None:
        result = audit_ownership("* @zeta @alpha\n", ["x", "y"])
        self.assertEqual(list(result["owner_counts"]), ["@alpha", "@zeta"])
        self.assertEqual(result["owner_counts"], {"@alpha": 2, "@zeta": 2})

    def test_duplicate_paths_counted_once(self) -> None:
        result = audit_ownership("* @a\n", ["f", "./f", "f"])
        self.assertEqual(result["total"], 1)
        self.assertEqual(result["owner_counts"], {"@a": 1})

    def test_empty_inputs_are_fully_covered(self) -> None:
        result = audit_ownership("", [])
        self.assertEqual(result["total"], 0)
        self.assertEqual(result["coverage_percent"], 100.0)
        self.assertEqual(result["owner_counts"], {})
        self.assertTrue(result["ok"])

    def test_full_coverage_is_ok(self) -> None:
        result = audit_ownership("* @all\n", ["a", "b/c"])
        self.assertEqual(result["coverage_percent"], 100.0)
        self.assertTrue(result["ok"])


class TestValidation(unittest.TestCase):
    def test_rejects_non_string_content(self) -> None:
        with self.assertRaises(TypeError):
            audit_ownership(None, [])  # type: ignore[arg-type]

    def test_rejects_non_string_path(self) -> None:
        with self.assertRaises(TypeError):
            audit_ownership("* @a\n", ["ok", 3])  # type: ignore[list-item]

    def test_rejects_path_outside_repository(self) -> None:
        with self.assertRaises(ValueError):
            audit_ownership("* @a\n", ["../escape"])


if __name__ == "__main__":
    unittest.main()
