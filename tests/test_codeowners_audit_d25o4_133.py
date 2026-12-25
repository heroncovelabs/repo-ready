import unittest

from repo_ready.codeowners_audit_d25o4_133 import (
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
            "# header comment\n\n*.py @py  # trailing comment\n"
            "docs/ @org/docs dev@example.com\n\\#notes @me\n/empty\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py",)),
                OwnerRule(4, "docs/", ("@org/docs", "dev@example.com")),
                OwnerRule(5, "\\#notes", ("@me",)),
                OwnerRule(6, "/empty", ()),
            ),
        )

    def test_escaped_hash_matches_literal_file(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "#notes"), ("@me",))

    def test_owner_handle_validation(self) -> None:
        for handle in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@org/", "@a--b", "dev@localhost"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        text = "* @all\n*.py @py\nsrc/ @src\n"
        self.assertEqual(owners_of(text, "README.md"), ("@all",))
        self.assertEqual(owners_of(text, "tool.py"), ("@py",))
        self.assertEqual(owners_of(text, "src/app.py"), ("@src",))

    def test_order_reversal_changes_owner(self) -> None:
        self.assertEqual(owners_of("src/ @src\n*.py @py\n", "src/app.py"), ("@py",))

    def test_empty_owner_rule_unowns_paths(self) -> None:
        self.assertEqual(owners_of("* @all\n/vendor/\n", "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        self.assertEqual(owners_of("* @all\n*.py not-a-handle\n", "a.py"), ("@all",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        text = "build @b\n"
        self.assertEqual(owners_of(text, "build/out.o"), ("@b",))
        self.assertEqual(owners_of(text, "pkg/build/out.o"), ("@b",))
        self.assertEqual(owners_of(text, "rebuild/out.o"), ())

    def test_leading_slash_anchors_to_root(self) -> None:
        text = "/build @b\n"
        self.assertEqual(owners_of(text, "build/out.o"), ("@b",))
        self.assertEqual(owners_of(text, "pkg/build/out.o"), ())

    def test_inner_slash_anchors_to_root(self) -> None:
        text = "docs/api @d\n"
        self.assertEqual(owners_of(text, "docs/api/index.md"), ("@d",))
        self.assertEqual(owners_of(text, "site/docs/api/index.md"), ())

    def test_trailing_slash_matches_directories_only(self) -> None:
        text = "logs/ @l\n"
        self.assertEqual(owners_of(text, "logs/a.txt"), ("@l",))
        self.assertEqual(owners_of(text, "app/logs/a.txt"), ("@l",))
        self.assertEqual(owners_of(text, "logs"), ())

    def test_single_star_does_not_cross_directories(self) -> None:
        text = "docs/* @d\n"
        self.assertEqual(owners_of(text, "docs/a.md"), ("@d",))
        self.assertEqual(owners_of(text, "docs/sub/a.md"), ())

    def test_double_star_spans_directories(self) -> None:
        text = "src/**/test_*.py @qa\n**/fixtures @fx\n"
        self.assertEqual(owners_of(text, "src/test_a.py"), ("@qa",))
        self.assertEqual(owners_of(text, "src/x/y/test_a.py"), ("@qa",))
        self.assertEqual(owners_of(text, "a/b/fixtures/data.json"), ("@fx",))

    def test_question_mark_matches_one_character(self) -> None:
        self.assertEqual(owners_of("v?.txt @v\n", "v1.txt"), ("@v",))
        self.assertEqual(owners_of("v?.txt @v\n", "v10.txt"), ())


class TestAudit(unittest.TestCase):
    TEXT = (
        "# owners\n"
        "*.md @docs\n"
        "src/legacy/ @old\n"
        "src/ @core @org/platform\n"
        "*.go @gophers\n"
        "/tools/ bad-handle\n"
    )
    FILES = [
        "README.md",
        "./src/app.py",
        "src/legacy/x.py",
        "src/util.py",
        "scripts/run.sh",
        "tools/gen.py",
        "README.md",
    ]

    def setUp(self) -> None:
        self.audit = audit_ownership(parse_codeowners(self.TEXT), self.FILES)

    def test_owners_by_file_is_sorted_and_normalized(self) -> None:
        self.assertEqual(
            self.audit.owners_by_file,
            {
                "README.md": ("@docs",),
                "scripts/run.sh": (),
                "src/app.py": ("@core", "@org/platform"),
                "src/legacy/x.py": ("@core", "@org/platform"),
                "src/util.py": ("@core", "@org/platform"),
                "tools/gen.py": (),
            },
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(self.audit.unowned, ("scripts/run.sh", "tools/gen.py"))

    def test_dead_rules(self) -> None:
        rules = parse_codeowners(self.TEXT)
        self.assertEqual(
            self.audit.dead_rules,
            (
                DeadRule(rules[1], "shadowed", (4,)),
                DeadRule(rules[3], "unmatched"),
            ),
        )

    def test_invalid_owner_handles(self) -> None:
        self.assertEqual(self.audit.invalid_owners, (InvalidOwner(6, "bad-handle"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(
            list(self.audit.owner_counts.items()),
            [("@core", 3), ("@docs", 1), ("@org/platform", 3)],
        )
        self.assertEqual(self.audit.coverage_percent, 66.67)

    def test_result_is_independent_of_file_order(self) -> None:
        reordered = audit_ownership(parse_codeowners(self.TEXT), reversed(self.FILES))
        self.assertEqual(reordered, self.audit)

    def test_empty_inputs(self) -> None:
        audit = audit_ownership((), [])
        self.assertEqual(audit.unowned, ())
        self.assertEqual(audit.owner_counts, {})
        self.assertEqual(audit.coverage_percent, 100.0)

    def test_no_rules_leaves_everything_unowned(self) -> None:
        audit = audit_ownership((), ["a.py", "b/c.py"])
        self.assertEqual(audit.unowned, ("a.py", "b/c.py"))
        self.assertEqual(audit.coverage_percent, 0.0)


if __name__ == "__main__":
    unittest.main()
