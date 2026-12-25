import unittest

from repo_ready.codeowners import CodeownersRule
from repo_ready.codeowners_audit_d25o5_033 import (
    InvalidOwner,
    audit_coverage,
    parse_codeowners,
    resolve_file_owners,
)


def owners_of(content: str, *files: str) -> dict[str, tuple[str, ...]]:
    return dict(resolve_file_owners(content, files))


class TestParseAndMatch(unittest.TestCase):
    def test_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners("# head\n\n*.py @py # tail\n")
        self.assertEqual(rules, (CodeownersRule(3, "*.py", ("@py",)),))

    def test_last_match_wins(self) -> None:
        files = ("a.md", "a.js", "web/a.js")
        self.assertEqual(
            owners_of("* @all\n*.js @js\n/web/ @web\n", *files),
            {"a.js": ("@js",), "a.md": ("@all",), "web/a.js": ("@web",)},
        )
        self.assertEqual(
            owners_of("/web/ @web\n*.js @js\n", "web/a.js"), {"web/a.js": ("@js",)}
        )

    def test_anchored_and_unanchored_patterns(self) -> None:
        files = ("docs/a", "src/docs/a")
        self.assertEqual(
            owners_of("/docs/ @d\n", *files), {"docs/a": ("@d",), "src/docs/a": ()}
        )
        self.assertEqual(
            owners_of("docs/ @d\n", *files), {"docs/a": ("@d",), "src/docs/a": ("@d",)}
        )

    def test_single_star_stays_in_one_directory(self) -> None:
        self.assertEqual(
            owners_of("docs/* @d\n", "docs/a", "docs/sub/b"),
            {"docs/a": ("@d",), "docs/sub/b": ()},
        )

    def test_paths_are_normalized_sorted_and_deduplicated(self) -> None:
        self.assertEqual(
            resolve_file_owners("* @a\n", ["b", "./a", "a"]),
            (("a", ("@a",)), ("b", ("@a",))),
        )


class TestAudit(unittest.TestCase):
    def test_unowned_counts_and_percentage(self) -> None:
        report = audit_coverage(
            "*.py @zed @amy @amy\n*.md @amy\n/a.md\n", ["x.py", "a.md", "b.md"]
        )
        self.assertEqual(report.unowned, ("a.md",))
        self.assertEqual(report.owner_counts, (("@amy", 2), ("@zed", 1)))
        self.assertEqual(report.coverage_percent, 66.67)

    def test_dead_rules(self) -> None:
        report = audit_coverage("*.py @a\n/none @b\n* @c\n", ["x.py"])
        self.assertEqual(report.dead_rules, (CodeownersRule(1, "*.py", ("@a",)),))

    def test_invalid_owners_are_reported_and_line_ignored(self) -> None:
        report = audit_coverage("* @ok\n*.py nobody @-bad\n", ["x.py"])
        self.assertEqual(
            report.invalid_owners,
            (InvalidOwner(2, "nobody"), InvalidOwner(2, "@-bad")),
        )
        self.assertEqual(report.file_owners, (("x.py", ("@ok",)),))
        self.assertEqual(report.dead_rules, ())

    def test_empty_file_list(self) -> None:
        report = audit_coverage("* @a\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_counts, ())
        self.assertEqual(report.unowned, ())

    def test_empty_codeowners(self) -> None:
        report = audit_coverage("", iter(["b", "a"]))
        self.assertEqual(report.unowned, ("a", "b"))
        self.assertEqual(report.coverage_percent, 0.0)

    def test_bad_file_lists(self) -> None:
        with self.assertRaises(TypeError):
            audit_coverage("* @a\n", "a.py")
        for path in ("/etc/passwd", "../x"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                audit_coverage("* @a\n", [path])


if __name__ == "__main__":
    unittest.main()
