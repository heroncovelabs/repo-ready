import unittest

from repo_ready.codeowners_audit_d25o4_045 import (
    InvalidOwner,
    OwnerRule,
    audit_ownership,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


class ParseTests(unittest.TestCase):
    def test_skips_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners(
            "# header comment\n\n*.py @py-team  # trailing comment\n\\#notes @docs\n"
        )
        self.assertEqual(
            rules,
            (
                OwnerRule(3, "*.py", ("@py-team",)),
                OwnerRule(4, "\\#notes", ("@docs",)),
            ),
        )
        self.assertTrue(rules[1].matches("#notes"))

    def test_owner_handle_validation(self) -> None:
        for handle in ("@alice", "@org/team-a", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)
        for handle in ("alice", "@-bad", "@a--b", "@org/", "@" + "a" * 40):
            self.assertFalse(is_valid_owner(handle), handle)


class MatchTests(unittest.TestCase):
    def match(self, pattern: str, path: str) -> bool:
        return OwnerRule(1, pattern, ("@o",)).matches(path)

    def test_unanchored_pattern_matches_at_any_depth(self) -> None:
        self.assertFalse(OwnerRule(1, "build/", ()).anchored)
        self.assertTrue(self.match("build/", "build/out.txt"))
        self.assertTrue(self.match("build/", "src/build/out.txt"))
        self.assertTrue(self.match("*.md", "docs/deep/readme.md"))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        self.assertTrue(OwnerRule(1, "/build/", ()).anchored)
        self.assertTrue(OwnerRule(1, "src/app", ()).anchored)
        self.assertTrue(self.match("/build/", "build/out.txt"))
        self.assertFalse(self.match("/build/", "src/build/out.txt"))
        self.assertTrue(self.match("src/app", "src/app/main.py"))
        self.assertFalse(self.match("src/app", "lib/src/app/main.py"))

    def test_directory_prefix_and_trailing_slash(self) -> None:
        self.assertTrue(self.match("docs", "docs/a/b.md"))
        self.assertTrue(self.match("docs", "docs"))
        self.assertFalse(self.match("docs/", "docs"))
        self.assertFalse(self.match("docs", "docsite/a.md"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(self.match("docs/*", "docs/a.md"))
        self.assertFalse(self.match("docs/*", "docs/sub/a.md"))
        self.assertTrue(self.match("src/**/test_*.py", "src/test_a.py"))
        self.assertTrue(self.match("src/**/test_*.py", "src/x/y/test_a.py"))
        self.assertTrue(self.match("/logs/**", "logs/a/b.log"))
        self.assertTrue(self.match("file?.txt", "file1.txt"))
        self.assertFalse(self.match("file?.txt", "file10.txt"))
        self.assertFalse(self.match("a*b", "a/b"))


class PrecedenceTests(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        rules = parse_codeowners("* @default\n*.js @js\n/web/ @web\n")
        self.assertEqual(resolve_owners(rules, "README"), ("@default",))
        self.assertEqual(resolve_owners(rules, "lib/a.js"), ("@js",))
        self.assertEqual(resolve_owners(rules, "web/a.js"), ("@web",))

    def test_order_reversal_changes_owner(self) -> None:
        rules = parse_codeowners("/web/ @web\n*.js @js\n")
        self.assertEqual(resolve_owners(rules, "web/a.js"), ("@js",))
        self.assertEqual(resolve_owners(rules, "web/a.css"), ("@web",))

    def test_ownerless_rule_clears_ownership(self) -> None:
        rules = parse_codeowners("* @default\n/vendor/\n")
        self.assertEqual(resolve_owners(rules, "vendor/lib.c"), ())

    def test_rule_with_invalid_owner_is_ignored(self) -> None:
        rules = parse_codeowners("* @default\n*.py @py not-a-handle\n")
        self.assertEqual(resolve_owners(rules, "a.py"), ("@default",))


class AuditTests(unittest.TestCase):
    CODEOWNERS = (
        "# owners\n"
        "/src/ @core\n"
        "/src/api/ @api\n"
        "*.md @docs @core\n"
        "/src/api/ @api-v2\n"
        "/legacy/ @old\n"
        "/tools/ @tools bogus\n"
    )
    FILES = [
        "src/main.py",
        "src/api/routes.py",
        "README.md",
        "docs/guide.md",
        "scripts/run.sh",
        "tools/lint.py",
        "src/main.py",
    ]

    def setUp(self) -> None:
        self.audit = audit_ownership(self.CODEOWNERS, self.FILES)

    def test_effective_owners_per_file(self) -> None:
        self.assertEqual(
            self.audit.owners_by_file,
            {
                "README.md": ("@docs", "@core"),
                "docs/guide.md": ("@docs", "@core"),
                "scripts/run.sh": (),
                "src/api/routes.py": ("@api-v2",),
                "src/main.py": ("@core",),
                "tools/lint.py": (),
            },
        )

    def test_unowned_files(self) -> None:
        self.assertEqual(self.audit.unowned, ("scripts/run.sh", "tools/lint.py"))

    def test_dead_rules(self) -> None:
        dead = [(d.rule.line, d.reason, d.shadowed_by) for d in self.audit.dead_rules]
        self.assertEqual(dead, [(3, "shadowed", (5,)), (6, "unmatched", ())])

    def test_invalid_owner_handles(self) -> None:
        self.assertEqual(self.audit.invalid_owners, (InvalidOwner(7, "bogus"),))

    def test_owner_counts_and_coverage(self) -> None:
        self.assertEqual(
            self.audit.owner_file_counts,
            {"@api-v2": 1, "@core": 3, "@docs": 2},
        )
        self.assertEqual(list(self.audit.owner_file_counts), ["@api-v2", "@core", "@docs"])
        self.assertEqual(self.audit.coverage_percent, 66.67)

    def test_result_is_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(audit_ownership(self.CODEOWNERS, reversed(self.FILES)), self.audit)

    def test_empty_file_list_is_fully_covered(self) -> None:
        audit = audit_ownership("* @a\n", [])
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertEqual(audit.owner_file_counts, {})


if __name__ == "__main__":
    unittest.main()
