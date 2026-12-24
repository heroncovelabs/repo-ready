import unittest

from repo_ready.codeowners_audit_d24a6_075 import (
    CodeownersRule,
    InvalidOwner,
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)

FILES = [
    "README.md",
    "src/app.py",
    "src/util.js",
    "docs/index.md",
    "docs/api/ref.md",
    "web/docs/guide.md",
    "build/out.bin",
]


class ParseTests(unittest.TestCase):
    def test_comments_and_blank_lines_are_ignored(self) -> None:
        rules = parse_codeowners(
            "# header comment\n\n*.py @py-team # trailing comment\n\\#notes @alice\n"
        )
        self.assertEqual(
            rules,
            [
                CodeownersRule(3, "*.py", ("@py-team",)),
                CodeownersRule(4, "#notes", ("@alice",)),
            ],
        )

    def test_rule_without_owners(self) -> None:
        self.assertEqual(parse_codeowners("build/\n"), [CodeownersRule(1, "build/", ())])

    def test_owner_validation(self) -> None:
        for owner in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(owner), owner)
        for owner in ("alice", "@-bad", "@org/", "@a" + "b" * 40):
            self.assertFalse(is_valid_owner(owner), owner)


class MatchingTests(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @default\n*.py @py\n")
        self.assertEqual(resolve_owners(rules, "src/app.py"), ("@py",))
        self.assertEqual(resolve_owners(rules, "README.md"), ("@default",))
        reversed_rules = parse_codeowners("*.py @py\n* @default\n")
        self.assertEqual(resolve_owners(reversed_rules, "src/app.py"), ("@default",))

    def test_anchored_vs_unanchored(self) -> None:
        anchored = parse_codeowners("/docs/ @docs\n")
        self.assertEqual(resolve_owners(anchored, "docs/api/ref.md"), ("@docs",))
        self.assertEqual(resolve_owners(anchored, "web/docs/guide.md"), ())
        unanchored = parse_codeowners("docs/ @docs\n")
        self.assertEqual(resolve_owners(unanchored, "web/docs/guide.md"), ("@docs",))
        nested = parse_codeowners("src/app.py @a\n")
        self.assertEqual(resolve_owners(nested, "lib/src/app.py"), ())

    def test_glob_wildcards(self) -> None:
        rules = parse_codeowners("docs/* @shallow\n")
        self.assertEqual(resolve_owners(rules, "docs/index.md"), ("@shallow",))
        self.assertEqual(resolve_owners(rules, "docs/api/ref.md"), ())
        deep = parse_codeowners("docs/** @deep\n**/ref.md @ref\nsrc/?pp.py @q\n")
        self.assertEqual(resolve_owners(deep, "docs/index.md"), ("@deep",))
        self.assertEqual(resolve_owners(deep, "docs/api/ref.md"), ("@ref",))
        self.assertEqual(resolve_owners(deep, "src/app.py"), ("@q",))

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        rules = parse_codeowners("* @default\n*.py not-a-handle\n")
        self.assertEqual(resolve_owners(rules, "src/app.py"), ("@default",))


class AuditTests(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        report = audit_codeowners("*.md @docs\nsrc/ @dev\nbuild/\n", FILES)
        self.assertEqual(report.unowned, ("build/out.bin",))
        self.assertEqual(report.total_files, 7)
        self.assertEqual(report.owned_files, 6)
        self.assertEqual(report.coverage_percent, 85.71)
        self.assertEqual(report.owner_file_counts, {"@dev": 2, "@docs": 4})

    def test_dead_rules(self) -> None:
        report = audit_codeowners("*.py @py\n* @all\n/missing/ @x\n", FILES)
        dead = {d.rule.line: (d.reason, d.shadowed_by) for d in report.dead_rules}
        self.assertEqual(dead, {1: ("shadowed", (2,)), 3: ("unmatched", ())})
        self.assertEqual(report.unowned, ())
        self.assertEqual(report.coverage_percent, 100.0)

    def test_invalid_owner_handles(self) -> None:
        report = audit_codeowners("* @ok bad-owner\nsrc/ @org/\n", FILES)
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(1, "bad-owner"), InvalidOwner(2, "@org/")),
        )
        self.assertEqual(report.coverage_percent, 0.0)

    def test_deterministic_output(self) -> None:
        text = "* @z @a\nsrc/ @m\n"
        first = audit_codeowners(text, FILES)
        second = audit_codeowners(text, list(reversed(FILES)) + ["./src/app.py"])
        self.assertEqual(first, second)
        self.assertEqual(list(first.owner_file_counts), ["@a", "@m", "@z"])
        self.assertEqual(list(first.owners_by_file), sorted(FILES))

    def test_empty_file_list(self) -> None:
        report = audit_codeowners("* @a\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_file_counts, {})


if __name__ == "__main__":
    unittest.main()
