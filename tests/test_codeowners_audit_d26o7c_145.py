import unittest

from repo_ready.codeowners_audit_d26o7c_145 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_ownership,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# leading comment\n\n*.py @py-team  # trailing comment\n   \n/docs/ @org/docs\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py-team",)),
                OwnerRule(5, "/docs/", ("@org/docs",)),
            ),
        )

    def test_escaped_hash_is_a_pattern(self) -> None:
        rules = parse_codeowners("\\#notes @alice\n")
        self.assertEqual(rules[0].pattern, "\\#notes")
        self.assertTrue(rules[0].matches("#notes"))

    def test_pattern_without_owners(self) -> None:
        self.assertEqual(parse_codeowners("vendor/\n")[0].owners, ())


class TestOwnerHandles(unittest.TestCase):
    def test_valid_handles(self) -> None:
        for handle in ("@alice", "@a-b", "@org/team-1", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)

    def test_invalid_handles(self) -> None:
        for handle in ("alice", "@-alice", "@a--b", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @everyone\n*.py @py\n/src/legacy/ @legacy\n"
        self.assertEqual(owners_of(content, "README.md"), ("@everyone",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@legacy",))

    def test_order_reversal_changes_winner(self) -> None:
        content = "/src/legacy/ @legacy\n*.py @py\n"
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@py",))

    def test_later_rule_without_owners_unassigns(self) -> None:
        content = "* @everyone\n/generated/\n"
        self.assertEqual(owners_of(content, "generated/out.txt"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        content = "* @everyone\n*.py not-a-handle\n"
        self.assertEqual(owners_of(content, "app.py"), ("@everyone",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        rule = OwnerRule(1, "build", ("@a",))
        self.assertTrue(rule.matches("build/out.o"))
        self.assertTrue(rule.matches("pkg/build/out.o"))
        self.assertTrue(rule.matches("pkg/build"))

    def test_leading_slash_anchors_to_root(self) -> None:
        rule = OwnerRule(1, "/build", ("@a",))
        self.assertTrue(rule.matches("build/out.o"))
        self.assertFalse(rule.matches("pkg/build/out.o"))

    def test_inner_slash_anchors_to_root(self) -> None:
        rule = OwnerRule(1, "docs/api", ("@a",))
        self.assertTrue(rule.matches("docs/api/index.md"))
        self.assertFalse(rule.matches("site/docs/api/index.md"))

    def test_unanchored_directory_prefix(self) -> None:
        rule = OwnerRule(1, "logs/", ("@a",))
        self.assertTrue(rule.matches("logs/a.txt"))
        self.assertTrue(rule.matches("app/logs/deep/a.txt"))
        self.assertFalse(rule.matches("logs"))

    def test_star_does_not_cross_directories(self) -> None:
        rule = OwnerRule(1, "docs/*", ("@a",))
        self.assertTrue(rule.matches("docs/intro.md"))
        self.assertFalse(rule.matches("docs/guide/intro.md"))

    def test_extension_glob_and_question_mark(self) -> None:
        self.assertTrue(OwnerRule(1, "*.js", ("@a",)).matches("web/src/app.js"))
        self.assertFalse(OwnerRule(1, "*.js", ("@a",)).matches("web/app.jsx"))
        self.assertTrue(OwnerRule(1, "v?.txt", ("@a",)).matches("v1.txt"))
        self.assertFalse(OwnerRule(1, "v?.txt", ("@a",)).matches("v10.txt"))

    def test_double_star(self) -> None:
        self.assertTrue(OwnerRule(1, "**/logs", ("@a",)).matches("a/b/logs/x"))
        self.assertTrue(OwnerRule(1, "/apps/**/test.py", ("@a",)).matches("apps/test.py"))
        self.assertTrue(OwnerRule(1, "/apps/**/test.py", ("@a",)).matches("apps/x/y/test.py"))
        self.assertTrue(OwnerRule(1, "/apps/**", ("@a",)).matches("apps/x/y.py"))
        self.assertFalse(OwnerRule(1, "/apps/**", ("@a",)).matches("other/apps/y.py"))

    def test_paths_are_normalized(self) -> None:
        self.assertTrue(OwnerRule(1, "/src/", ("@a",)).matches("./src/main.py"))


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# global fallback is intentionally missing\n"
        "*.py @py @alice\n"
        "/src/ @core\n"
        "*.md @docs\n"
        "/old/ @nobody-cares\n"
        "/src/ @platform\n"
        "*.toml bad_handle\n"
    )
    FILES = [
        "src/main.py",
        "src/util.py",
        "scripts/run.py",
        "README.md",
        "pyproject.toml",
        "LICENSE",
        "./src/main.py",
    ]

    def setUp(self) -> None:
        self.audit = audit_ownership(self.CONTENT, self.FILES)

    def test_effective_owners_per_path(self) -> None:
        self.assertEqual(
            self.audit.owners_by_path,
            {
                "LICENSE": (),
                "README.md": ("@docs",),
                "pyproject.toml": (),
                "scripts/run.py": ("@py", "@alice"),
                "src/main.py": ("@platform",),
                "src/util.py": ("@platform",),
            },
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(self.audit.unowned, ("LICENSE", "pyproject.toml"))

    def test_dead_rules(self) -> None:
        dead = {item.rule.line: item for item in self.audit.dead_rules}
        self.assertEqual(sorted(dead), [3, 5])
        self.assertEqual(dead[3], DeadRule(OwnerRule(3, "/src/", ("@core",)), (6,)))
        self.assertEqual(dead[5].shadowed_by, ())

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        self.assertNotIn(2, [item.rule.line for item in self.audit.dead_rules])

    def test_invalid_owner_handles(self) -> None:
        self.assertEqual(self.audit.invalid_owners, (InvalidOwner(7, "bad_handle"),))

    def test_owner_counts_are_sorted(self) -> None:
        self.assertEqual(
            list(self.audit.owner_file_counts.items()),
            [("@alice", 1), ("@docs", 1), ("@platform", 2), ("@py", 1)],
        )

    def test_coverage_percent(self) -> None:
        self.assertEqual(self.audit.coverage_percent, 66.67)

    def test_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(audit_ownership(self.CONTENT, reversed(self.FILES)), self.audit)

    def test_empty_file_list_is_fully_covered(self) -> None:
        audit = audit_ownership("* @a\n", [])
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertEqual(audit.owner_file_counts, {})
        self.assertEqual(audit.dead_rules, (DeadRule(OwnerRule(1, "*", ("@a",)), ()),))

    def test_no_rules_leaves_everything_unowned(self) -> None:
        audit = audit_ownership("# empty\n", ["a.txt", "b/c.txt"])
        self.assertEqual(audit.unowned, ("a.txt", "b/c.txt"))
        self.assertEqual(audit.coverage_percent, 0.0)


if __name__ == "__main__":
    unittest.main()
