import unittest

from repo_ready.codeowners_audit_m23_a03 import (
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
        content = "# header\n\n*.py @py  # trailing comment\n\\#notes @docs\n"
        self.assertEqual(
            parse_codeowners(content),
            (OwnerRule(3, "*.py", ("@py",)), OwnerRule(4, "\\#notes", ("@docs",))),
        )

    def test_escaped_hash_pattern_matches_literal_name(self) -> None:
        self.assertEqual(owners_of("\\#notes @docs\n", "#notes"), ("@docs",))

    def test_owner_handles(self) -> None:
        for token in ("@octocat", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(token), token)
        for token in ("octocat", "@-bad", "@org/", "@" + "a" * 40, "not-an-email@"):
            self.assertFalse(is_valid_owner(token), token)


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @all\n*.py @py\n/src/legacy/ @legacy\n"
        self.assertEqual(owners_of(content, "README.md"), ("@all",))
        self.assertEqual(owners_of(content, "src/app.py"), ("@py",))
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@legacy",))

    def test_earlier_specific_rule_is_overridden_by_later_general_rule(self) -> None:
        content = "/src/legacy/ @legacy\n* @all\n"
        self.assertEqual(owners_of(content, "src/legacy/old.py"), ("@all",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        content = "* @all\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        content = "* @all\n*.py not-a-handle\n"
        self.assertEqual(owners_of(content, "app.py"), ("@all",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("docs @docs\n", "docs/a.md"), ("@docs",))
        self.assertEqual(owners_of("docs @docs\n", "pkg/docs/a.md"), ("@docs",))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        self.assertEqual(owners_of("/docs @docs\n", "docs/a.md"), ("@docs",))
        self.assertEqual(owners_of("/docs @docs\n", "pkg/docs/a.md"), ())

    def test_inner_slash_anchors_pattern(self) -> None:
        self.assertEqual(owners_of("src/api/ @api\n", "src/api/v1.py"), ("@api",))
        self.assertEqual(owners_of("src/api/ @api\n", "lib/src/api/v1.py"), ())

    def test_trailing_slash_matches_directory_contents_only(self) -> None:
        self.assertEqual(owners_of("build/ @ci\n", "out/build/x.o"), ("@ci",))
        self.assertEqual(owners_of("build/ @ci\n", "build"), ())

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        content = "docs/* @docs\n"
        self.assertEqual(owners_of(content, "docs/intro.md"), ("@docs",))
        self.assertEqual(owners_of(content, "docs/guide/setup.md"), ())

    def test_extension_glob_and_question_mark(self) -> None:
        self.assertEqual(owners_of("*.js @web\n", "a/b/c.js"), ("@web",))
        self.assertEqual(owners_of("*.js @web\n", "a/b/c.jsx"), ())
        self.assertEqual(owners_of("v?.txt @v\n", "v1.txt"), ("@v",))
        self.assertEqual(owners_of("v?.txt @v\n", "v10.txt"), ())

    def test_double_star(self) -> None:
        self.assertEqual(owners_of("**/logs @ops\n", "a/b/logs/x.log"), ("@ops",))
        self.assertEqual(owners_of("/docs/** @docs\n", "docs/a/b.md"), ("@docs",))
        self.assertEqual(owners_of("a/**/z.txt @z\n", "a/z.txt"), ("@z",))
        self.assertEqual(owners_of("a/**/z.txt @z\n", "a/b/c/z.txt"), ("@z",))


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# owners\n"
        "*.md @docs\n"
        "/src/ @core\n"
        "/src/legacy/ @legacy\n"
        "*.py @org/py dev@example.com\n"
        "/tools/ bad-handle\n"
        "/ghost/ @nobody\n"
    )
    FILES = [
        "README.md",
        "src/app.py",
        "src/legacy/old.py",
        "src/util.c",
        "tools/run.sh",
        "Makefile",
        "src/app.py",
    ]

    def test_resolves_owners_and_unowned_files(self) -> None:
        report = audit_codeowners(self.CONTENT, self.FILES)
        self.assertEqual(
            report.owners,
            {
                "Makefile": (),
                "README.md": ("@docs",),
                "src/app.py": ("@org/py", "dev@example.com"),
                "src/legacy/old.py": ("@org/py", "dev@example.com"),
                "src/util.c": ("@core",),
                "tools/run.sh": (),
            },
        )
        self.assertEqual(report.unowned, ("Makefile", "tools/run.sh"))

    def test_dead_rules(self) -> None:
        report = audit_codeowners(self.CONTENT, self.FILES)
        self.assertEqual(
            report.dead_rules,
            (DeadRule(4, "/src/legacy/", (5,)), DeadRule(7, "/ghost/", ())),
        )
        self.assertTrue(report.dead_rules[0].shadowed)
        self.assertFalse(report.dead_rules[1].shadowed)

    def test_invalid_owner_handles(self) -> None:
        report = audit_codeowners(self.CONTENT, self.FILES)
        self.assertEqual(report.invalid_owners, (InvalidOwner(6, "/tools/", "bad-handle"),))

    def test_owner_counts_and_coverage(self) -> None:
        report = audit_codeowners(self.CONTENT, self.FILES)
        self.assertEqual(
            list(report.owner_file_counts.items()),
            [("@core", 1), ("@docs", 1), ("@org/py", 2), ("dev@example.com", 2)],
        )
        self.assertEqual(report.coverage_percent, 66.67)

    def test_result_is_independent_of_input_order(self) -> None:
        forward = audit_codeowners(self.CONTENT, self.FILES)
        backward = audit_codeowners(self.CONTENT, reversed(self.FILES))
        self.assertEqual(forward, backward)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_codeowners("* @all\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.dead_rules, (DeadRule(1, "*", ()),))

    def test_no_rules_leaves_everything_unowned(self) -> None:
        report = audit_codeowners("# nothing here\n", ["a.txt", "b/c.txt"])
        self.assertEqual(report.unowned, ("a.txt", "b/c.txt"))
        self.assertEqual(report.coverage_percent, 0.0)
        self.assertEqual(report.owner_file_counts, {})


if __name__ == "__main__":
    unittest.main()
