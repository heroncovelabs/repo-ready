import unittest

from repo_ready.codeowners_audit_d27o10c_083 import (
    CodeownersRule,
    audit_coverage,
    effective_owners,
    parse_codeowners,
)


class TestParseComments(unittest.TestCase):
    def test_full_line_comment_is_skipped(self) -> None:
        rules = parse_codeowners("# only a comment\n")
        self.assertEqual(rules, ())

    def test_inline_comment_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules, (CodeownersRule(1, "*.js", ("@js-owner",)),))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_comment_directly_after_pattern_leaves_no_owner(self) -> None:
        rules = parse_codeowners("*.js #not an owner @x\n")
        self.assertEqual(rules, (CodeownersRule(1, "*.js", ()),))

    def test_inline_comment_owner_is_not_resolved(self) -> None:
        content = "*.js @js-owner #This is an inline comment.\n"
        self.assertEqual(effective_owners(content, "web/app.js"), ("@js-owner",))


class TestPatternForms(unittest.TestCase):
    def test_directory_prefix_owns_everything_beneath(self) -> None:
        content = "docs/ @docs\n"
        self.assertEqual(effective_owners(content, "docs/a/b.md"), ("@docs",))
        self.assertEqual(effective_owners(content, "docs.md"), ())

    def test_glob_wildcard_matches_extension(self) -> None:
        content = "*.py @py\n"
        self.assertEqual(effective_owners(content, "src/pkg/mod.py"), ("@py",))
        self.assertEqual(effective_owners(content, "src/pkg/mod.pyc"), ())


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(effective_owners(content, "README.md"), ("@default",))
        self.assertEqual(effective_owners(content, "lib/x.js"), ("@js",))
        self.assertEqual(effective_owners(content, "web/x.js"), ("@web",))

    def test_earlier_rule_does_not_override_later_rule(self) -> None:
        content = "/web/ @web\n*.js @js\n"
        self.assertEqual(effective_owners(content, "web/x.js"), ("@js",))

    def test_later_ownerless_rule_clears_ownership(self) -> None:
        content = "* @default\n/vendor/\n"
        self.assertEqual(effective_owners(content, "vendor/lib.c"), ())


class TestAnchoring(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        content = "build @build-team\n"
        self.assertEqual(effective_owners(content, "build"), ("@build-team",))
        self.assertEqual(effective_owners(content, "a/b/build"), ("@build-team",))

    def test_anchored_name_matches_only_at_root(self) -> None:
        content = "/build @build-team\n"
        self.assertEqual(effective_owners(content, "build"), ("@build-team",))
        self.assertEqual(effective_owners(content, "a/build"), ())

    def test_pattern_with_inner_slash_is_anchored(self) -> None:
        content = "docs/api @api\n"
        self.assertEqual(effective_owners(content, "docs/api/x.md"), ("@api",))
        self.assertEqual(effective_owners(content, "other/docs/api/x.md"), ())


class TestDeadRules(unittest.TestCase):
    def test_rule_fully_overridden_later_is_reported_shadowed(self) -> None:
        audit = audit_coverage("*.py @first\n*.py @second\n", ["a.py", "pkg/b.py"])
        self.assertEqual([i.line for i in audit.shadowed_rules], [1])
        self.assertEqual(audit.shadowed_rules[0].kind, "shadowed")
        self.assertFalse(audit.ok)

    def test_rule_winning_for_some_file_is_not_dead(self) -> None:
        audit = audit_coverage("* @default\n*.py @py\n", ["a.py", "README.md"])
        self.assertEqual(audit.shadowed_rules, ())

    def test_rule_matching_no_file_is_not_reported_as_shadowed(self) -> None:
        audit = audit_coverage("*.rs @rust\n", ["a.py"])
        self.assertEqual(audit.shadowed_rules, ())

    def test_invalid_owner_handle_is_reported(self) -> None:
        audit = audit_coverage("*.py @bad--name\n", ["a.py"])
        self.assertEqual([i.line for i in audit.invalid_owners], [1])
        self.assertEqual(audit.invalid_owners[0].kind, "invalid-owner")
        self.assertEqual(audit.owned, ())

    def test_invalid_rule_does_not_override_valid_rule(self) -> None:
        audit = audit_coverage("*.py @py\n*.py @bad--name\n", ["a.py"])
        self.assertEqual(audit.owners_by_path, {"a.py": ("@py",)})


class TestUnowned(unittest.TestCase):
    def test_files_without_matching_rule_are_unowned(self) -> None:
        audit = audit_coverage("/src/ @src\n", ["src/a.py", "README.md", "src/b.py"])
        self.assertEqual(audit.owned, ("src/a.py", "src/b.py"))
        self.assertEqual(audit.unowned, ("README.md",))
        self.assertFalse(audit.ok)

    def test_empty_codeowners_leaves_everything_unowned(self) -> None:
        audit = audit_coverage("", ["a.py", "b.py"])
        self.assertEqual(audit.unowned, ("a.py", "b.py"))
        self.assertEqual(audit.coverage_percent, 0.0)

    def test_fully_owned_repository_is_ok(self) -> None:
        audit = audit_coverage("* @all\n", ["a", "dir/b"])
        self.assertEqual(audit.unowned, ())
        self.assertTrue(audit.ok)


class TestOwnerCountsAndCoverage(unittest.TestCase):
    def test_per_owner_counts_are_sorted_and_deterministic(self) -> None:
        content = "* @zeta\n*.py @alpha @beta\n/docs/ @alpha\n"
        files = ["b.py", "a.py", "docs/x.md", "c.txt", "a.py"]
        first = audit_coverage(content, files)
        second = audit_coverage(content, list(reversed(files)))
        expected = (("@alpha", 3), ("@beta", 2), ("@zeta", 1))
        self.assertEqual(first.owner_counts, expected)
        self.assertEqual(second.owner_counts, expected)

    def test_owner_counts_exclude_unowned_files(self) -> None:
        audit = audit_coverage("/src/ @src\n", ["src/a.py", "README.md"])
        self.assertEqual(audit.owner_counts, (("@src", 1),))

    def test_coverage_percentage_is_rounded_to_two_decimals(self) -> None:
        audit = audit_coverage("/a/ @a\n", ["a/1", "b/1", "b/2"])
        self.assertEqual(audit.coverage_percent, 33.33)

    def test_full_coverage_is_one_hundred_percent(self) -> None:
        audit = audit_coverage("* @all\n", ["x", "y"])
        self.assertEqual(audit.coverage_percent, 100.0)

    def test_no_files_is_one_hundred_percent(self) -> None:
        audit = audit_coverage("* @all\n", [])
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertEqual(audit.owner_counts, ())

    def test_paths_are_normalized_and_deduplicated(self) -> None:
        audit = audit_coverage("* @all\n", ["a\\b.py", "a/b.py"])
        self.assertEqual(audit.owned, ("a/b.py",))
        self.assertEqual(audit.owner_counts, (("@all", 1),))


if __name__ == "__main__":
    unittest.main()
