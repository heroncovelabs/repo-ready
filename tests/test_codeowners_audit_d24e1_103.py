import unittest

from repo_ready.codeowners_audit_d24e1_103 import (
    CodeownersRule,
    InvalidOwner,
    OwnerCoverage,
    audit_coverage,
    match_path,
    parse_codeowners,
    resolve_file_owners,
)


class TestParse(unittest.TestCase):
    def test_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners("# top\n\n*.py @py  # trailing\ndocs/ @org/docs\n")
        self.assertEqual(
            rules,
            (
                CodeownersRule(3, "*.py", ("@py",)),
                CodeownersRule(4, "docs/", ("@org/docs",)),
            ),
        )


class TestMatch(unittest.TestCase):
    def test_anchored_and_unanchored(self) -> None:
        self.assertTrue(match_path("docs/", "src/docs/a.md"))
        self.assertFalse(match_path("/docs/", "src/docs/a.md"))
        self.assertTrue(match_path("/docs/", "docs/a.md"))
        self.assertTrue(match_path("*.js", "a/b.js"))
        self.assertFalse(match_path("/*.js", "a/b.js"))

    def test_globs_and_directory_prefixes(self) -> None:
        self.assertTrue(match_path("docs/*", "docs/a.md"))
        self.assertFalse(match_path("docs/*", "docs/a/b.md"))
        self.assertTrue(match_path("src/**/x.py", "src/a/b/x.py"))
        self.assertFalse(match_path("/doc", "docs/a.md"))

    def test_rejects_path_outside_repository(self) -> None:
        for path in ("../a", "/etc/passwd"):
            with self.assertRaises(ValueError):
                match_path("*", path)


class TestResolve(unittest.TestCase):
    def test_last_match_wins_in_path_order(self) -> None:
        rules = parse_codeowners("* @all\n*.py @py\n/vendor/\n")
        owners = resolve_file_owners(rules, ["vendor/a.py", "b.py", "./b.py", "a.txt"])
        self.assertEqual(
            list(owners.items()),
            [("a.txt", ("@all",)), ("b.py", ("@py",)), ("vendor/a.py", ())],
        )

    def test_later_general_rule_overrides_earlier_specific_one(self) -> None:
        rules = parse_codeowners("*.py @py\n* @all\n")
        self.assertEqual(resolve_file_owners(rules, ["a.py"]), {"a.py": ("@all",)})

    def test_single_string_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_file_owners((), "a.py")


class TestAudit(unittest.TestCase):
    def test_unowned_files_counts_and_percentage(self) -> None:
        report = audit_coverage("/src/ @b @a\n*.md @a\n", ["src/x", "r.md", "z"])
        self.assertEqual(report.unowned, ("z",))
        self.assertEqual(
            report.owner_coverage,
            (OwnerCoverage("@a", 2, 66.67), OwnerCoverage("@b", 1, 33.33)),
        )
        self.assertEqual(report.coverage_percentage, 66.67)
        self.assertEqual(
            report.effective_owners,
            (("r.md", ("@a",)), ("src/x", ("@b", "@a")), ("z", ())),
        )

    def test_repeated_owner_counts_a_file_once(self) -> None:
        report = audit_coverage("* @a @a\n", ["f"])
        self.assertEqual(report.owner_coverage, (OwnerCoverage("@a", 1, 100.0),))

    def test_dead_rules(self) -> None:
        report = audit_coverage("*.py @py\n/none/ @n\n* @all\n", ["a.py"])
        self.assertEqual(report.shadowed_rules, (CodeownersRule(1, "*.py", ("@py",)),))

    def test_invalid_owners_do_not_grant_ownership(self) -> None:
        report = audit_coverage("*.md @ok bad @org/\n", ["a.md"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(1, "bad"), InvalidOwner(1, "@org/")),
        )
        self.assertEqual(report.unowned, ("a.md",))
        self.assertEqual(report.owner_coverage, ())
        self.assertEqual(report.coverage_percentage, 0.0)

    def test_empty_file_list(self) -> None:
        report = audit_coverage("* @a\n", [])
        self.assertEqual(report.coverage_percentage, 100.0)
        self.assertEqual(report.effective_owners, ())
        self.assertEqual(report.owner_coverage, ())

    def test_result_is_independent_of_input_order(self) -> None:
        content = "a @x\nb @y\n"
        self.assertEqual(
            audit_coverage(content, ["b", "a", "c"]),
            audit_coverage(content, iter(["c", "a", "b", "a"])),
        )

    def test_rejects_bad_file_lists(self) -> None:
        with self.assertRaises(TypeError):
            audit_coverage("* @a\n", "a.py")
        with self.assertRaises(ValueError):
            audit_coverage("* @a\n", ["../x"])


if __name__ == "__main__":
    unittest.main()
