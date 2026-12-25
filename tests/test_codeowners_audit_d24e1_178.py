import unittest

from repo_ready.codeowners_audit_d24e1_178 import DeadRule, InvalidOwner, audit_ownership


def owners_map(content: str, files: list[str]) -> dict[str, tuple[str, ...]]:
    return dict(audit_ownership(content, files).owners)


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        content = "* @everyone\n*.py @py\nsrc/ @src\n"
        self.assertEqual(
            owners_map(content, ["README.md", "tool.py", "src/app.py"]),
            {"README.md": ("@everyone",), "tool.py": ("@py",), "src/app.py": ("@src",)},
        )

    def test_earlier_rule_does_not_override_later_one(self) -> None:
        content = "src/ @src\n* @everyone\n"
        self.assertEqual(owners_map(content, ["src/app.py"]), {"src/app.py": ("@everyone",)})

    def test_comments_and_blank_lines_are_ignored(self) -> None:
        content = "# owners\n\n*.md @docs  # docs team\n"
        self.assertEqual(owners_map(content, ["a.md"]), {"a.md": ("@docs",)})


class TestAnchoring(unittest.TestCase):
    def test_unanchored_directory_matches_at_any_depth(self) -> None:
        self.assertEqual(
            owners_map("build/ @ci\n", ["build/x", "pkg/build/y", "other/z"]),
            {"build/x": ("@ci",), "pkg/build/y": ("@ci",), "other/z": ()},
        )

    def test_anchored_directory_matches_only_at_root(self) -> None:
        self.assertEqual(
            owners_map("/build/ @ci\n", ["build/x", "pkg/build/y"]),
            {"build/x": ("@ci",), "pkg/build/y": ()},
        )

    def test_glob_wildcards(self) -> None:
        content = "docs/* @docs\n**/test_?.py @qa\n"
        self.assertEqual(
            owners_map(content, ["docs/a.md", "docs/deep/b.md", "x/y/test_1.py", "test_12.py"]),
            {
                "docs/a.md": ("@docs",),
                "docs/deep/b.md": (),
                "x/y/test_1.py": ("@qa",),
                "test_12.py": (),
            },
        )


class TestDeadRules(unittest.TestCase):
    def test_shadowed_rule_is_reported_with_overriding_lines(self) -> None:
        audit = audit_ownership("*.py @py\n* @everyone\n", ["a.py", "b.md"])
        self.assertEqual(audit.dead_rules, (DeadRule(1, "*.py", "shadowed", (2,)),))

    def test_unmatched_rule_is_reported(self) -> None:
        audit = audit_ownership("*.go @go\n* @everyone\n", ["a.py"])
        self.assertEqual(audit.dead_rules, (DeadRule(1, "*.go", "unmatched"),))

    def test_partially_overridden_rule_is_live(self) -> None:
        audit = audit_ownership("* @everyone\n*.py @py\n", ["a.py", "b.md"])
        self.assertEqual(audit.dead_rules, ())


class TestInvalidOwners(unittest.TestCase):
    def test_invalid_handles_are_reported_and_rule_is_ignored(self) -> None:
        audit = audit_ownership("* @everyone\n*.py @ok not-a-handle @bad_name\n", ["a.py"])
        self.assertEqual(
            audit.invalid_owners,
            (InvalidOwner(2, "*.py", "not-a-handle"), InvalidOwner(2, "*.py", "@bad_name")),
        )
        self.assertEqual(dict(audit.owners), {"a.py": ("@everyone",)})
        self.assertEqual(audit.dead_rules, ())


class TestCoverage(unittest.TestCase):
    def test_unowned_files_and_coverage_percent(self) -> None:
        content = "src/ @src\n/src/generated/\n"
        audit = audit_ownership(
            content, ["src/a.py", "src/generated/b.py", "README.md", "./src/a.py"]
        )
        self.assertEqual(audit.unowned, ("README.md", "src/generated/b.py"))
        self.assertEqual(audit.coverage_percent, 33.33)

    def test_owner_counts_are_sorted_by_count_then_name(self) -> None:
        content = "* @b @a\n*.py @py @a\n"
        audit = audit_ownership(content, ["x.py", "y.py", "z.md"])
        self.assertEqual(audit.owner_file_counts, (("@a", 3), ("@py", 2), ("@b", 1)))

    def test_empty_file_list_is_fully_covered(self) -> None:
        audit = audit_ownership("* @everyone\n", [])
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertEqual(audit.owner_file_counts, ())


if __name__ == "__main__":
    unittest.main()
