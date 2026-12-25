import unittest

from repo_ready.codeowners_audit_d25o6a_097 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_ownership,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


def owners_of(text: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(text), path)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# header\n\n*.py @py  # trailing\ndocs/ @org/docs dev@example.com\n/empty\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py",)),
                OwnerRule(4, "docs/", ("@org/docs", "dev@example.com")),
                OwnerRule(5, "/empty", ()),
            ),
        )

    def test_escaped_hash_is_a_pattern(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "#notes"), ("@me",))

    def test_owner_validation(self) -> None:
        for owner in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(owner), owner)
        for owner in ("alice", "@-bad", "@org/", "@a--b"):
            self.assertFalse(is_valid_owner(owner), owner)


class TestMatching(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        text = "* @all\n*.js @js\n/src/legacy/ @legacy\n"
        self.assertEqual(owners_of(text, "README.md"), ("@all",))
        self.assertEqual(owners_of(text, "src/app.js"), ("@js",))
        self.assertEqual(owners_of(text, "src/legacy/old.js"), ("@legacy",))

    def test_order_reversed_changes_winner(self) -> None:
        text = "/src/legacy/ @legacy\n*.js @js\n* @all\n"
        self.assertEqual(owners_of(text, "src/legacy/old.js"), ("@all",))

    def test_unanchored_name_matches_at_any_depth(self) -> None:
        text = "build/ @build\n"
        self.assertEqual(owners_of(text, "build/out.o"), ("@build",))
        self.assertEqual(owners_of(text, "pkg/build/out.o"), ("@build",))
        self.assertEqual(owners_of(text, "build"), ())

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        self.assertEqual(owners_of("/build/ @build\n", "build/out.o"), ("@build",))
        self.assertEqual(owners_of("/build/ @build\n", "x/build/out.o"), ())
        self.assertEqual(owners_of("pkg/build @build\n", "pkg/build/out.o"), ("@build",))
        self.assertEqual(owners_of("pkg/build @build\n", "x/pkg/build/out.o"), ())

    def test_directory_without_trailing_slash_owns_descendants(self) -> None:
        self.assertEqual(owners_of("/docs @docs\n", "docs/a/b.md"), ("@docs",))

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        text = "docs/* @docs\n"
        self.assertEqual(owners_of(text, "docs/a.md"), ("@docs",))
        self.assertEqual(owners_of(text, "docs/sub/a.md"), ())

    def test_double_star_spans_directories(self) -> None:
        text = "src/**/test_*.py @qa\n"
        self.assertEqual(owners_of(text, "src/test_a.py"), ("@qa",))
        self.assertEqual(owners_of(text, "src/x/y/test_a.py"), ("@qa",))
        self.assertEqual(owners_of(text, "lib/test_a.py"), ())

    def test_question_mark_matches_one_character(self) -> None:
        text = "v?.txt @v\n"
        self.assertEqual(owners_of(text, "v1.txt"), ("@v",))
        self.assertEqual(owners_of(text, "v10.txt"), ())

    def test_rule_without_owners_unowns_paths(self) -> None:
        self.assertEqual(owners_of("* @all\n/generated/\n", "generated/x.py"), ())

    def test_invalid_owner_line_is_ignored(self) -> None:
        self.assertEqual(owners_of("* @all\n*.py not-a-handle\n", "a.py"), ("@all",))


class TestAudit(unittest.TestCase):
    TEXT = (
        "* @all\n"
        "/docs/ @docs\n"
        "*.md @writers\n"
        "/vendor/ @vendor\n"
        "*.rs @rust\n"
        "/tmp/\n"
        "*.go bogus\n"
    )
    FILES = ["src/main.py", "docs/guide.md", "README.md", "tmp/scratch.txt", "src/main.py"]

    def setUp(self) -> None:
        self.rules = parse_codeowners(self.TEXT)
        self.report = audit_ownership(self.rules, self.FILES)

    def test_owners_by_file_is_sorted_and_deduplicated(self) -> None:
        self.assertEqual(
            self.report.owners_by_file,
            {
                "README.md": ("@writers",),
                "docs/guide.md": ("@writers",),
                "src/main.py": ("@all",),
                "tmp/scratch.txt": (),
            },
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("tmp/scratch.txt",))

    def test_dead_rules(self) -> None:
        self.assertEqual(
            self.report.dead_rules,
            (
                DeadRule(self.rules[1], "shadowed"),
                DeadRule(self.rules[3], "unmatched"),
                DeadRule(self.rules[4], "unmatched"),
            ),
        )

    def test_invalid_owners(self) -> None:
        self.assertEqual(self.report.invalid_owners, (InvalidOwner(7, "bogus"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(self.report.owner_file_counts, {"@all": 1, "@writers": 2})
        self.assertEqual(list(self.report.owner_file_counts), ["@all", "@writers"])
        self.assertEqual(self.report.coverage_percent, 75.0)

    def test_result_is_independent_of_input_order(self) -> None:
        reversed_report = audit_ownership(self.rules, list(reversed(self.FILES)))
        self.assertEqual(reversed_report, self.report)

    def test_coverage_rounds_and_handles_empty_input(self) -> None:
        report = audit_ownership(parse_codeowners("*.py @py\n"), ["a.py", "b.txt", "c.txt"])
        self.assertEqual(report.coverage_percent, 33.33)
        self.assertEqual(audit_ownership(self.rules, []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
