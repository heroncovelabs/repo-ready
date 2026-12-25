import unittest

from repo_ready.codeowners_audit_d25o6a_069 import (
    InvalidOwner,
    audit_codeowners,
    effective_rule,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_comments_and_blank_lines_are_ignored(self) -> None:
        rules = parse_codeowners(
            "# header\n\n*.py @py  # trailing comment\n  \n\\#notes.md @docs\n"
        )
        self.assertEqual([(r.line, r.pattern, r.owners) for r in rules], [
            (3, "*.py", ("@py",)),
            (5, "#notes.md", ("@docs",)),
        ])

    def test_pattern_without_owners(self) -> None:
        (rule,) = parse_codeowners("/vendor/\n")
        self.assertEqual(rule.owners, ())


class TestMatching(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @all\n*.js @js\n/src/ @src\n"
        self.assertEqual(owners_of(content, "README.md"), ("@all",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "src/app.js"), ("@src",))

    def test_precedence_follows_file_order_not_specificity(self) -> None:
        content = "/src/api/ @api\n/src/ @src\n"
        self.assertEqual(owners_of(content, "src/api/handler.py"), ("@src",))
        rule = effective_rule(parse_codeowners(content), "src/api/handler.py")
        self.assertEqual(rule.line, 2)

    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        content = "build/ @build\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@build",))
        self.assertEqual(owners_of(content, "pkg/build/out.o"), ("@build",))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        content = "/build/ @build\n"
        self.assertEqual(owners_of(content, "build/out.o"), ("@build",))
        self.assertEqual(owners_of(content, "pkg/build/out.o"), ())

    def test_inner_slash_anchors_pattern(self) -> None:
        content = "docs/api @docs\n"
        self.assertEqual(owners_of(content, "docs/api/index.md"), ("@docs",))
        self.assertEqual(owners_of(content, "site/docs/api/index.md"), ())

    def test_directory_prefix_without_trailing_slash_owns_descendants(self) -> None:
        self.assertEqual(owners_of("/apps @apps\n", "apps/web/main.go"), ("@apps",))
        self.assertEqual(owners_of("/apps @apps\n", "apps.txt"), ())

    def test_trailing_slash_matches_directories_only(self) -> None:
        self.assertEqual(owners_of("logs/ @ops\n", "logs"), ())
        self.assertEqual(owners_of("logs/ @ops\n", "logs/a.log"), ("@ops",))

    def test_single_star_does_not_cross_directories(self) -> None:
        content = "docs/* @docs\n"
        self.assertEqual(owners_of(content, "docs/intro.md"), ("@docs",))
        self.assertEqual(owners_of(content, "docs/guide/setup.md"), ())

    def test_double_star_and_question_mark(self) -> None:
        content = "/src/**/test_?.py @qa\n**/fixtures @qa-data\n"
        self.assertEqual(owners_of(content, "src/test_a.py"), ("@qa",))
        self.assertEqual(owners_of(content, "src/x/y/test_b.py"), ("@qa",))
        self.assertEqual(owners_of(content, "src/test_ab.py"), ())
        self.assertEqual(owners_of(content, "a/b/fixtures/data.json"), ("@qa-data",))

    def test_empty_owner_list_unowns_matching_paths(self) -> None:
        content = "* @all\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_skipped(self) -> None:
        content = "* @all\n*.md @docs not-a-handle\n"
        self.assertEqual(owners_of(content, "README.md"), ("@all",))


class TestOwnerHandles(unittest.TestCase):
    def test_valid_and_invalid_handles(self) -> None:
        for handle in ("@octocat", "@my-org/core_team", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("octocat", "@-bad", "@org/", "@a--b", "user@localhost"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# *.py is shadowed by /src/ and /old/ matches nothing\n"
        "*.py @py\n"
        "/src/ @core @py\n"
        "/tests/ @qa\n"
        "/old/ @legacy\n"
        "/docs/ @docs bad handle\n"
    )
    FILES = ["src/b.py", "src/a.py", "tests/test_a.py", "README.md", "docs/x.md", "src/a.py"]

    def setUp(self) -> None:
        self.report = audit_codeowners(parse_codeowners(self.CONTENT), self.FILES)

    def test_owners_by_file_is_sorted_and_deduplicated(self) -> None:
        self.assertEqual(self.report.owners_by_file, {
            "README.md": (),
            "docs/x.md": (),
            "src/a.py": ("@core", "@py"),
            "src/b.py": ("@core", "@py"),
            "tests/test_a.py": ("@qa",),
        })

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("README.md", "docs/x.md"))

    def test_dead_rules(self) -> None:
        dead = [(d.rule.line, d.reason) for d in self.report.dead_rules]
        self.assertEqual(dead, [(2, "shadowed"), (5, "unmatched")])

    def test_invalid_owners(self) -> None:
        self.assertEqual(self.report.invalid_owners, (
            InvalidOwner(6, "bad"),
            InvalidOwner(6, "handle"),
        ))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(list(self.report.owner_file_counts.items()), [
            ("@core", 2), ("@py", 2), ("@qa", 1),
        ])
        self.assertEqual(self.report.coverage_percent, 60.0)

    def test_result_is_independent_of_input_order(self) -> None:
        reversed_report = audit_codeowners(parse_codeowners(self.CONTENT), reversed(self.FILES))
        self.assertEqual(reversed_report, self.report)

    def test_coverage_rounding_and_empty_input(self) -> None:
        rules = parse_codeowners("/a/ @a\n")
        self.assertEqual(audit_codeowners(rules, ["a/1", "b/1", "c/1"]).coverage_percent, 33.33)
        empty = audit_codeowners(rules, [])
        self.assertEqual(empty.coverage_percent, 100.0)
        self.assertEqual(empty.unowned, ())


if __name__ == "__main__":
    unittest.main()
