import unittest

from repo_ready.codeowners import CodeownersRule
from repo_ready.codeowners_audit_d25o1_101 import (
    InvalidOwner,
    audit_coverage,
    resolve_file_owners,
)


class TestParsingAndPrecedence(unittest.TestCase):
    def test_comments_and_last_match_wins(self) -> None:
        content = "# header\n\n* @all\n*.py @py  # inline\n/src/ @src\n"
        self.assertEqual(
            resolve_file_owners(content, ["src/a.py", "b.py", "c.md"]),
            {"b.py": ("@py",), "c.md": ("@all",), "src/a.py": ("@src",)},
        )

    def test_reversed_order_changes_the_winner(self) -> None:
        self.assertEqual(
            resolve_file_owners("/src/ @src\n*.py @py\n", ["src/a.py"]),
            {"src/a.py": ("@py",)},
        )

    def test_anchored_and_unanchored_patterns(self) -> None:
        files = ["docs/a.md", "src/docs/b.md"]
        self.assertEqual(
            audit_coverage("/docs/ @d\n", files).unowned, ("src/docs/b.md",)
        )
        self.assertEqual(audit_coverage("docs/ @d\n", files).unowned, ())

    def test_directory_prefix_and_glob_wildcards(self) -> None:
        content = "build/logs @logs\ndocs/* @docs\n**/gen/** @gen\n"
        files = [
            "build/logs/x/y.log",
            "docs/a.md",
            "docs/deep/b.md",
            "a/gen/c/d.py",
        ]
        self.assertEqual(
            resolve_file_owners(content, files),
            {
                "a/gen/c/d.py": ("@gen",),
                "build/logs/x/y.log": ("@logs",),
                "docs/a.md": ("@docs",),
                "docs/deep/b.md": (),
            },
        )


class TestDetection(unittest.TestCase):
    def test_unowned_includes_unmatched_and_ownerless_rules(self) -> None:
        report = audit_coverage(
            "*.py @py\n/vendor/\n", ["z.txt", "vendor/v.py", "a.py"]
        )
        self.assertEqual(report.unowned, ("vendor/v.py", "z.txt"))

    def test_dead_rules_are_listed_in_file_order(self) -> None:
        content = "*.py @one\n/src/ @two\n* @all\n"
        report = audit_coverage(content, ["src/a.py"])
        self.assertEqual(
            report.shadowed_rules,
            (
                CodeownersRule(1, "*.py", ("@one",)),
                CodeownersRule(2, "/src/", ("@two",)),
            ),
        )

    def test_partly_overridden_or_unmatched_rule_is_not_dead(self) -> None:
        content = "*.go @go\n*.py @py\n/src/ @src\n"
        report = audit_coverage(content, ["a.py", "src/b.py"])
        self.assertEqual(report.shadowed_rules, ())

    def test_invalid_owners_are_reported_and_line_is_skipped(self) -> None:
        report = audit_coverage("* @ok\n*.md bad @docs @org/\n", ["a.md"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(2, "bad"), InvalidOwner(2, "@org/")),
        )
        self.assertEqual(report.owners_by_path, (("a.md", ("@ok",)),))
        self.assertEqual(report.shadowed_rules, ())


class TestCountsAndCoverage(unittest.TestCase):
    def test_counts_are_sorted_by_owner(self) -> None:
        content = "* @zed @amy\n*.py @amy @amy\n/none/\n"
        report = audit_coverage(content, ["a.py", "b.md", "none/c"])
        self.assertEqual(report.owner_file_counts, (("@amy", 2), ("@zed", 1)))
        self.assertEqual(report.coverage_percent, 66.67)

    def test_input_order_and_duplicates_do_not_matter(self) -> None:
        content = "/a @a\n"
        first = audit_coverage(content, ["b", "a", "./a"])
        self.assertEqual(first, audit_coverage(content, ["a", "b"]))
        self.assertEqual(first.coverage_percent, 50.0)

    def test_empty_file_list_is_fully_covered(self) -> None:
        report = audit_coverage("* @a\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_file_counts, ())
        self.assertEqual(report.shadowed_rules, ())

    def test_empty_codeowners_covers_nothing(self) -> None:
        report = audit_coverage("", ["a"])
        self.assertEqual(report.unowned, ("a",))
        self.assertEqual(report.coverage_percent, 0.0)


class TestErrors(unittest.TestCase):
    def test_rejects_single_string_file_list(self) -> None:
        with self.assertRaises(TypeError):
            audit_coverage("* @a\n", "a.py")

    def test_rejects_paths_outside_repository(self) -> None:
        for path in ("../x", "/etc/passwd"):
            with self.assertRaises(ValueError):
                resolve_file_owners("* @a\n", [path])


if __name__ == "__main__":
    unittest.main()
