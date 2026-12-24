import unittest

from repo_ready.codeowners_audit_m23_a03 import (
    CodeownersRule,
    DeadRule,
    FileOwnership,
    InvalidOwner,
    audit_coverage,
    match_path,
    parse_codeowners,
    resolve_files,
)


class TestParseAndMatch(unittest.TestCase):
    def test_parses_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners("# top\n\n*.py @py  # note\n/docs/ @org/docs\n")
        self.assertEqual(
            rules,
            (
                CodeownersRule(3, "*.py", ("@py",)),
                CodeownersRule(4, "/docs/", ("@org/docs",)),
            ),
        )

    def test_anchored_and_unanchored_patterns(self) -> None:
        self.assertTrue(match_path("apps/", "apps/a.py"))
        self.assertTrue(match_path("apps/", "x/apps/a.py"))
        self.assertTrue(match_path("/apps/", "apps/a.py"))
        self.assertFalse(match_path("/apps/", "x/apps/a.py"))
        self.assertFalse(match_path("build/logs", "x/build/logs/a"))

    def test_glob_wildcards(self) -> None:
        self.assertTrue(match_path("*.js", "a/b.js"))
        self.assertTrue(match_path("docs/*", "docs/a.md"))
        self.assertFalse(match_path("docs/*", "docs/a/b.md"))
        self.assertTrue(match_path("a/**/b", "a/x/y/b"))
        self.assertFalse(match_path("/v?", "v10"))

    def test_match_path_rejects_bad_paths(self) -> None:
        for path in ("", ".", "/abs", "../x"):
            with self.assertRaises(ValueError, msg=path):
                match_path("*", path)


class TestResolve(unittest.TestCase):
    def test_last_match_wins_in_sorted_deduplicated_order(self) -> None:
        rules = parse_codeowners("* @all\n*.py @py\n/src/ @src\n")
        self.assertEqual(
            resolve_files(rules, ["src/a.py", "b.py", "a.txt", "./b.py"]),
            (
                FileOwnership("a.txt", ("@all",), 1),
                FileOwnership("b.py", ("@py",), 2),
                FileOwnership("src/a.py", ("@src",), 3),
            ),
        )

    def test_reversed_order_changes_the_winner(self) -> None:
        rules = parse_codeowners("/src/ @src\n* @all\n")
        self.assertEqual(resolve_files(rules, ["src/a"])[0].owners, ("@all",))

    def test_unmatched_and_ownerless_files(self) -> None:
        rules = parse_codeowners("*.py @py\n/vendor/\n")
        self.assertEqual(
            resolve_files(rules, ["vendor/a.py", "z"]),
            (FileOwnership("vendor/a.py", (), 2), FileOwnership("z", (), None)),
        )

    def test_rejects_single_string_and_bad_paths(self) -> None:
        with self.assertRaises(TypeError):
            resolve_files((), "a.py")
        for path in ("", "/abs", "../x"):
            with self.assertRaises(ValueError, msg=path):
                audit_coverage("* @a\n", [path])


class TestAudit(unittest.TestCase):
    def test_dead_rules_list_every_overriding_line(self) -> None:
        content = "* @all\n*.md @docs\n/a/ @a\n/b/ @b\n"
        audit = audit_coverage(content, ["a/x.md", "b/y.md", "c"])
        self.assertEqual(audit.dead_rules, (DeadRule(2, "*.md", (3, 4)),))

    def test_partially_overridden_and_unmatched_rules_are_not_dead(self) -> None:
        content = "*.py @py\n/gen/ @gen\n*.rs @rs\n"
        audit = audit_coverage(content, ["a.py", "gen/b.py"])
        self.assertEqual(audit.dead_rules, ())

    def test_invalid_owners_are_reported_and_line_is_skipped(self) -> None:
        audit = audit_coverage("* @ok\n*.md bad @docs @org/\n", ["a.md"])
        self.assertEqual(
            audit.invalid_owners, (InvalidOwner(2, "bad"), InvalidOwner(2, "@org/"))
        )
        self.assertEqual(audit.files, (FileOwnership("a.md", ("@ok",), 1),))
        self.assertEqual(audit.dead_rules, ())

    def test_owner_counts_unowned_and_percentage(self) -> None:
        content = "*.py @zed @amy @amy\n*.md @amy\n"
        audit = audit_coverage(content, ["b.py", "a.md", "z.txt"])
        self.assertEqual(audit.owner_counts, (("@amy", 2), ("@zed", 1)))
        self.assertEqual(audit.unowned, ("z.txt",))
        self.assertEqual(audit.coverage_percent, 66.67)

    def test_result_does_not_depend_on_file_order(self) -> None:
        content = "*.py @py\n"
        self.assertEqual(
            audit_coverage(content, ["b", "a.py"]),
            audit_coverage(content, iter(["a.py", "b"])),
        )

    def test_empty_file_list_is_fully_covered(self) -> None:
        audit = audit_coverage("* @a\n", [])
        self.assertEqual(audit.coverage_percent, 100.0)
        self.assertEqual(audit.owner_counts, ())
        self.assertEqual(audit.dead_rules, ())

    def test_empty_codeowners_covers_nothing(self) -> None:
        audit = audit_coverage("", ["a"])
        self.assertEqual(audit.coverage_percent, 0.0)
        self.assertEqual(audit.unowned, ("a",))


if __name__ == "__main__":
    unittest.main()
