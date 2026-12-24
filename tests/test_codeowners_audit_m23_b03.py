import unittest

from repo_ready.codeowners_audit_m23_b03 import (
    CodeownersRule,
    InvalidOwner,
    audit_coverage,
    parse_codeowners,
    resolve_file_owners,
)


def owners_of(content: str, *paths: str) -> dict[str, tuple[str, ...]]:
    return dict(resolve_file_owners(parse_codeowners(content), paths))


class TestParseAndPrecedence(unittest.TestCase):
    def test_parses_comments_and_rules(self) -> None:
        self.assertEqual(
            parse_codeowners("# head\n\n*.py @py # tail\n"),
            (CodeownersRule(3, "*.py", ("@py",)),),
        )

    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(
            owners_of(content, "web/a.js", "lib/a.js", "README.md"),
            {"README.md": ("@default",), "lib/a.js": ("@js",), "web/a.js": ("@web",)},
        )

    def test_order_reversal_changes_winner(self) -> None:
        self.assertEqual(
            owners_of("/web/ @web\n* @default\n", "web/a.js"),
            {"web/a.js": ("@default",)},
        )


class TestAnchoring(unittest.TestCase):
    def test_anchored_and_unanchored_directories(self) -> None:
        paths = ("build/a", "src/build/a")
        self.assertEqual(
            owners_of("/build/ @a\n", *paths),
            {"build/a": ("@a",), "src/build/a": ()},
        )
        self.assertEqual(
            owners_of("build/ @a\n", *paths),
            {"build/a": ("@a",), "src/build/a": ("@a",)},
        )

    def test_globs(self) -> None:
        self.assertEqual(
            owners_of("/*.md @root\n", "a.md", "docs/a.md"),
            {"a.md": ("@root",), "docs/a.md": ()},
        )
        self.assertEqual(
            owners_of("docs/* @d\n", "docs/a", "docs/x/a", "src/docs/a"),
            {"docs/a": ("@d",), "docs/x/a": (), "src/docs/a": ()},
        )


class TestAudit(unittest.TestCase):
    def test_counts_coverage_and_unowned(self) -> None:
        report = audit_coverage(
            "*.py @py @org/core\n/docs/ @org/core\n",
            ["z.txt", "docs/a.md", "./b.py", "b.py"],
        )
        self.assertEqual(
            report.file_owners,
            (
                ("b.py", ("@py", "@org/core")),
                ("docs/a.md", ("@org/core",)),
                ("z.txt", ()),
            ),
        )
        self.assertEqual(report.owner_counts, (("@org/core", 2), ("@py", 1)))
        self.assertEqual(report.unowned, ("z.txt",))
        self.assertEqual((report.owned_files, report.total_files), (2, 3))
        self.assertEqual(report.coverage_percent, 66.67)

    def test_repeated_owner_counts_file_once(self) -> None:
        report = audit_coverage("* @a @a\n", ["x"])
        self.assertEqual(report.owner_counts, (("@a", 1),))

    def test_input_order_does_not_matter(self) -> None:
        content = "* @a\n*.py @b\n"
        self.assertEqual(
            audit_coverage(content, ["b.py", "a"]),
            audit_coverage(content, ["a", "b.py"]),
        )

    def test_shadowed_and_unmatched_rules(self) -> None:
        report = audit_coverage("*.py @a\n*.rs @b\n* @c\n", ["x.py"])
        self.assertEqual(report.shadowed_rules, (CodeownersRule(1, "*.py", ("@a",)),))
        self.assertEqual(report.unmatched_rules, (CodeownersRule(2, "*.rs", ("@b",)),))

    def test_invalid_owner_line_is_reported_and_ignored(self) -> None:
        report = audit_coverage("* @ok\n*.py nobody @-bad\n", ["x.py"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(2, "nobody"), InvalidOwner(2, "@-bad")),
        )
        self.assertEqual(report.file_owners, (("x.py", ("@ok",)),))
        self.assertEqual(report.shadowed_rules, ())
        self.assertEqual(report.unmatched_rules, ())

    def test_ownerless_rule_leaves_files_unowned(self) -> None:
        report = audit_coverage("* @a\n/vendor/\n", ["vendor/x"])
        self.assertEqual(report.unowned, ("vendor/x",))
        self.assertEqual(report.coverage_percent, 0.0)
        self.assertEqual(report.owner_counts, ())

    def test_empty_file_list(self) -> None:
        report = audit_coverage("* @a\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.total_files, 0)

    def test_rejects_bad_paths(self) -> None:
        for path in ("/etc/passwd", "../x", "", "."):
            with self.subTest(path=path), self.assertRaises(ValueError):
                audit_coverage("* @a\n", [path])

    def test_rejects_single_string(self) -> None:
        with self.assertRaises(TypeError):
            audit_coverage("* @a\n", "a.py")


if __name__ == "__main__":
    unittest.main()
