import unittest

from repo_ready.codeowners_audit_m23_b03 import (
    CodeownersRule,
    InvalidOwner,
    audit_coverage,
    parse_codeowners,
    path_matches,
    resolve_file_owners,
)


class TestParseAndMatch(unittest.TestCase):
    def test_parses_rules_and_skips_comments(self) -> None:
        self.assertEqual(
            parse_codeowners("# head\n\n*.py @py # tail\n/docs/ @org/docs\n"),
            (
                CodeownersRule(3, "*.py", ("@py",)),
                CodeownersRule(4, "/docs/", ("@org/docs",)),
            ),
        )

    def test_anchored_vs_unanchored(self) -> None:
        self.assertTrue(path_matches("build/", "src/build/a.o"))
        self.assertFalse(path_matches("/build/", "src/build/a.o"))
        self.assertTrue(path_matches("/build/", "build/a.o"))
        self.assertTrue(path_matches("*.md", "a/b/c.md"))
        self.assertFalse(path_matches("/*.md", "a/c.md"))

    def test_directory_prefix_and_wildcards(self) -> None:
        self.assertFalse(path_matches("docs/", "docs"))
        self.assertTrue(path_matches("docs/*", "docs/a.md"))
        self.assertFalse(path_matches("docs/*", "docs/sub/a.md"))
        self.assertTrue(path_matches("docs/**", "docs/sub/a.md"))
        self.assertTrue(path_matches("**/logs", "a/b/logs/x.txt"))
        self.assertTrue(path_matches("file?.txt", "file1.txt"))
        self.assertFalse(path_matches("file?.txt", "file12.txt"))


class TestResolve(unittest.TestCase):
    def test_last_match_wins_in_both_orders(self) -> None:
        paths = ["web/app.js"]
        self.assertEqual(
            resolve_file_owners("* @all\n/web/ @web\n", paths), {"web/app.js": ("@web",)}
        )
        self.assertEqual(
            resolve_file_owners("/web/ @web\n* @all\n", paths), {"web/app.js": ("@all",)}
        )

    def test_paths_are_sorted_normalized_and_deduplicated(self) -> None:
        result = resolve_file_owners("*.py @py\n", ["z.py", "./a.txt", "a.txt"])
        self.assertEqual(list(result.items()), [("a.txt", ()), ("z.py", ("@py",))])

    def test_rejects_bad_paths(self) -> None:
        for bad in ("/etc/passwd", "../x"):
            with self.assertRaises(ValueError):
                resolve_file_owners("* @a\n", [bad])
            with self.assertRaises(ValueError):
                path_matches("*", bad)
        with self.assertRaises(TypeError):
            audit_coverage("* @a\n", "a.py")


class TestAudit(unittest.TestCase):
    def test_counts_coverage_and_unowned(self) -> None:
        report = audit_coverage(
            "*.py @zed @amy @amy\n/docs/ @amy\n", ["x.py", "docs/a.md", "Makefile"]
        )
        self.assertEqual(report.unowned, ("Makefile",))
        self.assertEqual(report.owner_counts, (("@amy", 2), ("@zed", 1)))
        self.assertEqual(report.coverage_percent, 66.67)
        self.assertEqual(
            report.file_owners,
            (
                ("Makefile", ()),
                ("docs/a.md", ("@amy",)),
                ("x.py", ("@zed", "@amy", "@amy")),
            ),
        )

    def test_ownerless_rule_leaves_files_unowned(self) -> None:
        report = audit_coverage("* @a\n/vendor/\n", ["vendor/x.c", "y.c"])
        self.assertEqual(report.unowned, ("vendor/x.c",))
        self.assertEqual(report.coverage_percent, 50.0)

    def test_dead_rules(self) -> None:
        report = audit_coverage("/src/ @src\n*.go @go\n* @all\n", ["src/a.py"])
        self.assertEqual(report.shadowed, (CodeownersRule(1, "/src/", ("@src",)),))

    def test_partially_overridden_rule_is_not_dead(self) -> None:
        report = audit_coverage("* @all\n*.py @py\n", ["a.py", "b.txt"])
        self.assertEqual(report.shadowed, ())

    def test_invalid_owners(self) -> None:
        report = audit_coverage("* @all\n*.md docs @-bad\n", ["a.md"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(2, "*.md", "docs"), InvalidOwner(2, "*.md", "@-bad")),
        )
        self.assertEqual(report.file_owners, (("a.md", ("@all",)),))

    def test_empty_inputs(self) -> None:
        self.assertEqual(audit_coverage("", []).coverage_percent, 100.0)
        report = audit_coverage("", ["a"])
        self.assertEqual(report.coverage_percent, 0.0)
        self.assertEqual(report.owner_counts, ())

    def test_result_is_independent_of_input_order(self) -> None:
        content = "*.py @b @a\n"
        self.assertEqual(
            audit_coverage(content, ["b.py", "a.py"]),
            audit_coverage(content, iter(["a.py", "b.py"])),
        )


if __name__ == "__main__":
    unittest.main()
