import unittest

from repo_ready.codeowners_audit_d24a6_039 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        content = "# header\n\n*.py @py # trailing comment\n  # indented\n\\#notes @docs\n"
        self.assertEqual(
            parse_codeowners(content),
            (OwnerRule(3, "*.py", ("@py",)), OwnerRule(5, "\\#notes", ("@docs",))),
        )

    def test_escaped_hash_pattern_matches(self) -> None:
        self.assertEqual(owners_of("\\#notes @docs\n", "#notes"), ("@docs",))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @all\n*.py @py\n/src/ @src\n"
        self.assertEqual(owners_of(content, "src/app.py"), ("@src",))
        self.assertEqual(owners_of(content, "tools/run.py"), ("@py",))
        self.assertEqual(owners_of(content, "README.md"), ("@all",))

    def test_order_reversal_changes_owner(self) -> None:
        self.assertEqual(owners_of("/src/ @src\n* @all\n", "src/app.py"), ("@all",))

    def test_rule_without_owners_unowns_paths(self) -> None:
        self.assertEqual(owners_of("* @all\n/vendor/\n", "vendor/lib.js"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        self.assertEqual(owners_of("* @all\n*.py @bad_name\n", "a.py"), ("@all",))


class TestAnchoring(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertTrue(OwnerRule(1, "build/", ()).matches("pkg/build/out.o"))
        self.assertTrue(OwnerRule(1, "Makefile", ()).matches("pkg/Makefile"))
        self.assertFalse(OwnerRule(1, "build/", ()).anchored)

    def test_leading_slash_anchors_to_root(self) -> None:
        rule = OwnerRule(1, "/build/", ())
        self.assertTrue(rule.anchored)
        self.assertTrue(rule.matches("build/out.o"))
        self.assertFalse(rule.matches("pkg/build/out.o"))

    def test_inner_slash_anchors_to_root(self) -> None:
        rule = OwnerRule(1, "docs/api", ())
        self.assertTrue(rule.anchored)
        self.assertTrue(rule.matches("docs/api/index.md"))
        self.assertFalse(rule.matches("site/docs/api/index.md"))


class TestWildcards(unittest.TestCase):
    def test_star_does_not_cross_directories(self) -> None:
        rule = OwnerRule(1, "docs/*", ())
        self.assertTrue(rule.matches("docs/guide.md"))
        self.assertFalse(rule.matches("docs/api/index.md"))

    def test_extension_glob_matches_at_any_depth(self) -> None:
        rule = OwnerRule(1, "*.js", ())
        self.assertTrue(rule.matches("app.js"))
        self.assertTrue(rule.matches("web/static/app.js"))
        self.assertFalse(rule.matches("app.jsx"))

    def test_question_mark_and_double_star(self) -> None:
        self.assertTrue(OwnerRule(1, "v?.txt", ()).matches("v1.txt"))
        self.assertFalse(OwnerRule(1, "v?.txt", ()).matches("v10.txt"))
        self.assertTrue(OwnerRule(1, "**/logs", ()).matches("a/b/logs/x.log"))
        self.assertTrue(OwnerRule(1, "/data/**", ()).matches("data/a/b.csv"))
        self.assertFalse(OwnerRule(1, "/data/**", ()).matches("other/data/b.csv"))

    def test_directory_prefix_matches_only_contents(self) -> None:
        rule = OwnerRule(1, "/cache/", ())
        self.assertTrue(rule.matches("cache/a/b.bin"))
        self.assertFalse(rule.matches("cache"))


class TestOwnerHandles(unittest.TestCase):
    def test_valid_handles(self) -> None:
        for handle in ("@octocat", "@my-org/web_team", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)

    def test_invalid_handles(self) -> None:
        for handle in ("octocat", "@-lead", "@a--b", "@" + "x" * 40, "@org/", "a@b"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# global owners\n"
        "* @all\n"
        "/docs/ @docs\n"
        "*.md @writers\n"
        "/docs/ @docs-team\n"
        "/legacy/ @old\n"
        "/vendor/\n"
        "*.go @gophers bad_handle\n"
    )
    FILES = ["README.md", "src/main.py", "docs/guide.md", "vendor/lib.js", "main.go", "src/main.py"]

    def setUp(self) -> None:
        self.report = audit_codeowners(self.CONTENT, self.FILES)

    def test_owners_by_path_is_sorted_and_deduplicated(self) -> None:
        self.assertEqual(
            self.report.owners_by_path,
            {
                "README.md": ("@writers",),
                "docs/guide.md": ("@docs-team",),
                "main.go": ("@all",),
                "src/main.py": ("@all",),
                "vendor/lib.js": (),
            },
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("vendor/lib.js",))

    def test_dead_rules(self) -> None:
        self.assertEqual(
            self.report.dead_rules,
            (
                DeadRule(OwnerRule(3, "/docs/", ("@docs",)), "shadowed", (5,)),
                DeadRule(OwnerRule(6, "/legacy/", ("@old",)), "unmatched"),
            ),
        )

    def test_invalid_owner_handles(self) -> None:
        self.assertEqual(self.report.invalid_owners, (InvalidOwner(8, "bad_handle"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(
            list(self.report.owner_counts.items()),
            [("@all", 2), ("@docs-team", 1), ("@writers", 1)],
        )
        self.assertEqual(self.report.coverage_percent, 80.0)

    def test_result_is_independent_of_input_order(self) -> None:
        self.assertEqual(audit_codeowners(self.CONTENT, reversed(self.FILES)), self.report)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_codeowners("* @all\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_counts, {})

    def test_no_rules_leaves_everything_unowned(self) -> None:
        report = audit_codeowners("# nothing yet\n", ["a.py", "b.py"])
        self.assertEqual(report.unowned, ("a.py", "b.py"))
        self.assertEqual(report.coverage_percent, 0.0)


if __name__ == "__main__":
    unittest.main()
