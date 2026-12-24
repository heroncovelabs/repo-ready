import unittest

from repo_ready.codeowners_audit_d24a6_175 import DeadRule, InvalidOwner, audit_coverage


class TestEffectiveOwners(unittest.TestCase):
    def test_comments_and_blank_lines_are_ignored(self) -> None:
        report = audit_coverage("# owners\n\n*.py @py  # python files\n", ["a.py"])
        self.assertEqual(report.effective_owners, {"a.py": ("@py",)})

    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        report = audit_coverage(content, ["README.md", "lib/app.js", "web/app.js"])
        self.assertEqual(
            report.effective_owners,
            {"README.md": ("@default",), "lib/app.js": ("@js",), "web/app.js": ("@web",)},
        )

    def test_earlier_rule_wins_only_when_listed_later(self) -> None:
        report = audit_coverage("/web/ @web\n*.js @js\n", ["web/app.js"])
        self.assertEqual(report.effective_owners, {"web/app.js": ("@js",)})

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        report = audit_coverage("/build/ @ci\n", ["build/out.txt", "src/build/out.txt"])
        self.assertEqual(report.effective_owners["build/out.txt"], ("@ci",))
        self.assertEqual(report.effective_owners["src/build/out.txt"], ())

    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        report = audit_coverage("build/ @ci\n", ["build/out.txt", "src/build/out.txt"])
        self.assertEqual(report.effective_owners["build/out.txt"], ("@ci",))
        self.assertEqual(report.effective_owners["src/build/out.txt"], ("@ci",))

    def test_glob_wildcards(self) -> None:
        content = "docs/*.md @docs\n**/fixtures/** @qa\n"
        report = audit_coverage(content, ["docs/a.md", "docs/sub/b.md", "x/fixtures/y/z.json"])
        self.assertEqual(
            report.effective_owners,
            {"docs/a.md": ("@docs",), "docs/sub/b.md": (), "x/fixtures/y/z.json": ("@qa",)},
        )


class TestUnowned(unittest.TestCase):
    def test_unmatched_and_ownerless_files_are_unowned(self) -> None:
        content = "*.py @py\n/vendor/\n"
        report = audit_coverage(content, ["a.py", "vendor/lib.py", "README.md"])
        self.assertEqual(report.unowned, ("README.md", "vendor/lib.py"))
        self.assertEqual(report.coverage_percent, 33.33)

    def test_full_coverage_and_empty_file_list(self) -> None:
        self.assertEqual(audit_coverage("* @all\n", ["a", "b/c"]).coverage_percent, 100.0)
        self.assertEqual(audit_coverage("* @all\n", []).coverage_percent, 100.0)


class TestDeadRules(unittest.TestCase):
    def test_shadowed_rule_is_reported_with_overriding_lines(self) -> None:
        content = "*.py @old\nsrc/ @src\n/tests/ @qa\n"
        report = audit_coverage(content, ["src/a.py", "tests/test_a.py"])
        self.assertEqual(report.dead_rules, (DeadRule(1, "*.py", "shadowed", (2, 3)),))

    def test_rule_matching_no_file_is_reported_as_unmatched(self) -> None:
        report = audit_coverage("*.py @py\n*.go @go\n", ["a.py"])
        self.assertEqual(report.dead_rules, (DeadRule(2, "*.go", "unmatched"),))

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_coverage("* @all\n*.py @py\n", ["a.py", "README.md"])
        self.assertEqual(report.dead_rules, ())


class TestInvalidOwners(unittest.TestCase):
    def test_invalid_handles_are_reported_and_their_rule_ignored(self) -> None:
        content = "* @default\n*.py @ok bad-handle @-nope\n"
        report = audit_coverage(content, ["a.py"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(2, "*.py", "bad-handle"), InvalidOwner(2, "*.py", "@-nope")),
        )
        self.assertEqual(report.effective_owners, {"a.py": ("@default",)})

    def test_users_teams_and_emails_are_valid(self) -> None:
        report = audit_coverage("* @user @org/team dev@example.com\n", ["a"])
        self.assertEqual(report.invalid_owners, ())


class TestOwnerFileCounts(unittest.TestCase):
    def test_counts_are_ordered_by_count_then_owner(self) -> None:
        content = "* @zed\n*.py @py @alpha\n"
        report = audit_coverage(content, ["c.py", "a.py", "b.txt", "a.py"])
        self.assertEqual(
            list(report.owner_file_counts.items()), [("@alpha", 2), ("@py", 2), ("@zed", 1)]
        )
        self.assertEqual(list(report.effective_owners), ["a.py", "b.txt", "c.py"])


if __name__ == "__main__":
    unittest.main()
