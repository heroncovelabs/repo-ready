import unittest

from repo_ready.codeowners_audit_d26o7b_069 import (
    DeadRule,
    InvalidOwner,
    OwnerRule,
    audit_coverage,
    effective_owners,
    is_valid_owner,
    parse_codeowners,
)


class TestParse(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        content = "# header\n\n*.py @py-team  # trailing comment\n\\#notes @doc\n"
        self.assertEqual(
            parse_codeowners(content),
            (
                OwnerRule(3, "*.py", ("@py-team",)),
                OwnerRule(4, "\\#notes", ("@doc",)),
            ),
        )

    def test_escaped_hash_pattern_matches_literal_file(self) -> None:
        rules = parse_codeowners("\\#notes @doc\n")
        self.assertEqual(effective_owners(rules, "#notes"), ("@doc",))


class TestPrecedenceWithInvalidOwners(unittest.TestCase):
    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        rules = parse_codeowners("* @all\n*.js not-a-handle\n")
        self.assertEqual(effective_owners(rules, "app.js"), ("@all",))


class TestMatching(unittest.TestCase):
    def owners(self, content: str, path: str) -> tuple[str, ...]:
        return effective_owners(parse_codeowners(content), path)

    def test_last_match_wins(self) -> None:
        content = "* @all\n*.js @js\n/web/ @web\n"
        self.assertEqual(self.owners(content, "README.md"), ("@all",))
        self.assertEqual(self.owners(content, "lib/app.js"), ("@js",))
        self.assertEqual(self.owners(content, "web/app.js"), ("@web",))

    def test_earlier_rule_does_not_override_later_one(self) -> None:
        content = "/web/ @web\n*.js @js\n"
        self.assertEqual(self.owners(content, "web/app.js"), ("@js",))

    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        content = "docs/ @docs\nbuild @ops\n"
        self.assertEqual(self.owners(content, "docs/a.md"), ("@docs",))
        self.assertEqual(self.owners(content, "pkg/docs/a.md"), ("@docs",))
        self.assertEqual(self.owners(content, "src/build/out.o"), ("@ops",))

    def test_anchored_pattern_matches_only_at_root(self) -> None:
        content = "/docs/ @docs\nsrc/build @ops\n"
        self.assertEqual(self.owners(content, "docs/a.md"), ("@docs",))
        self.assertEqual(self.owners(content, "pkg/docs/a.md"), ())
        self.assertEqual(self.owners(content, "src/build/out.o"), ("@ops",))
        self.assertEqual(self.owners(content, "pkg/src/build/out.o"), ())

    def test_trailing_slash_matches_directories_only(self) -> None:
        content = "logs/ @ops\n"
        self.assertEqual(self.owners(content, "logs/today.txt"), ("@ops",))
        self.assertEqual(self.owners(content, "logs"), ())

    def test_single_star_segment_matches_direct_children_only(self) -> None:
        content = "docs/* @docs\n"
        self.assertEqual(self.owners(content, "docs/a.md"), ("@docs",))
        self.assertEqual(self.owners(content, "docs/deep/a.md"), ())

    def test_double_star_spans_directories(self) -> None:
        content = "**/fixtures/*.json @qa\nassets/** @design\n"
        self.assertEqual(self.owners(content, "fixtures/a.json"), ("@qa",))
        self.assertEqual(self.owners(content, "a/b/fixtures/c.json"), ("@qa",))
        self.assertEqual(self.owners(content, "assets/img/logo.svg"), ("@design",))

    def test_question_mark_matches_one_character(self) -> None:
        content = "v?.txt @rel\n"
        self.assertEqual(self.owners(content, "v1.txt"), ("@rel",))
        self.assertEqual(self.owners(content, "v10.txt"), ())

    def test_rule_without_owners_unowns_matches(self) -> None:
        content = "* @all\n/vendor/\n"
        self.assertEqual(self.owners(content, "vendor/lib.c"), ())


class TestOwnerHandles(unittest.TestCase):
    def test_valid_handles(self) -> None:
        for token in ("@alice", "@a-b", "@org/team.name", "dev@example.com"):
            self.assertTrue(is_valid_owner(token), token)

    def test_invalid_handles(self) -> None:
        for token in ("alice", "@-alice", "@a--b", "@org/", "@" + "a" * 40, "x@y"):
            self.assertFalse(is_valid_owner(token), token)


class TestAudit(unittest.TestCase):
    CONTENT = (
        "# ownership\n"
        "*.md @docs\n"
        "/src/ @core\n"
        "/src/api/ @api @core\n"
        "/src/api/ @api\n"
        "/legacy/ @old\n"
        "/tools/ bad-handle\n"
    )
    FILES = [
        "README.md",
        "src/main.py",
        "src/api/routes.py",
        "src/api/schema.py",
        "tools/run.sh",
        "Makefile",
        "src/main.py",
    ]

    def setUp(self) -> None:
        self.report = audit_coverage(self.CONTENT, self.FILES)

    def test_effective_owners_per_file(self) -> None:
        self.assertEqual(
            self.report.owners,
            {
                "Makefile": (),
                "README.md": ("@docs",),
                "src/api/routes.py": ("@api",),
                "src/api/schema.py": ("@api",),
                "src/main.py": ("@core",),
                "tools/run.sh": (),
            },
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(self.report.unowned, ("Makefile", "tools/run.sh"))

    def test_dead_rules(self) -> None:
        rules = parse_codeowners(self.CONTENT)
        self.assertEqual(
            self.report.dead_rules,
            (
                DeadRule(rules[2], "shadowed", (5,)),
                DeadRule(rules[4], "unmatched"),
            ),
        )

    def test_invalid_owner_handles(self) -> None:
        self.assertEqual(self.report.invalid_owners, (InvalidOwner(7, "bad-handle"),))

    def test_owner_counts_are_sorted_deterministically(self) -> None:
        self.assertEqual(
            self.report.owner_counts,
            (("@api", 2), ("@core", 1), ("@docs", 1)),
        )
        again = audit_coverage(self.CONTENT, reversed(self.FILES))
        self.assertEqual(again, self.report)

    def test_coverage_percentage(self) -> None:
        self.assertEqual(self.report.total, 6)
        self.assertEqual(self.report.owned, 4)
        self.assertEqual(self.report.coverage_percent, 66.67)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_coverage("* @all\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.dead_rules[0].reason, "unmatched")


if __name__ == "__main__":
    unittest.main()
