import unittest

from repo_ready.codeowners_audit_m23_c03 import (
    CodeownersRule,
    audit_coverage,
    parse_codeowners,
    resolve_file_owners,
)


def owners_of(content: str, *paths: str) -> dict[str, tuple[str, ...]]:
    return dict(resolve_file_owners(parse_codeowners(content), paths))


class TestParsing(unittest.TestCase):
    def test_comments_and_blank_lines(self) -> None:
        rules = parse_codeowners("# head\n\n*.py @py  # trailing\ndocs/ @docs\n")
        self.assertEqual(
            rules,
            (CodeownersRule(3, "*.py", ("@py",)), CodeownersRule(4, "docs/", ("@docs",))),
        )


class TestMatching(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        self.assertEqual(
            owners_of("* @all\n*.py @py\n/src/ @src\n", "a.md", "a.py", "src/a.py"),
            {"a.md": ("@all",), "a.py": ("@py",), "src/a.py": ("@src",)},
        )
        self.assertEqual(owners_of("/src/ @src\n*.py @py\n", "src/a.py"), {"src/a.py": ("@py",)})

    def test_anchored_vs_unanchored(self) -> None:
        paths = ("build/a", "lib/build/a")
        self.assertEqual(
            owners_of("/build/ @b\n", *paths), {"build/a": ("@b",), "lib/build/a": ()}
        )
        self.assertEqual(
            owners_of("build/ @b\n", *paths), {"build/a": ("@b",), "lib/build/a": ("@b",)}
        )

    def test_globs(self) -> None:
        self.assertEqual(
            owners_of("docs/* @d\n", "docs/a", "docs/x/b"), {"docs/a": ("@d",), "docs/x/b": ()}
        )
        self.assertEqual(
            owners_of("**/logs @l\n", "logs/a", "x/y/logs/b"),
            {"logs/a": ("@l",), "x/y/logs/b": ("@l",)},
        )


class TestAudit(unittest.TestCase):
    def test_unowned_counts_and_percentage(self) -> None:
        result = audit_coverage(
            "*.py @zed @amy @amy\n/docs/ @amy\n/docs/private\n",
            ["b.py", "a.txt", "docs/x", "docs/private", "./b.py"],
        )
        self.assertEqual(result.unowned, ("a.txt", "docs/private"))
        self.assertEqual(result.owner_counts, (("@amy", 2), ("@zed", 1)))
        self.assertEqual(result.coverage_percent, 50.0)
        self.assertEqual(
            [path for path, _ in result.file_owners],
            ["a.txt", "b.py", "docs/private", "docs/x"],
        )

    def test_percentage_is_rounded(self) -> None:
        result = audit_coverage("*.py @a\n", ["a.py", "b.py", "c"])
        self.assertEqual(result.coverage_percent, 66.67)

    def test_order_of_input_does_not_matter(self) -> None:
        content = "* @b @a\n"
        self.assertEqual(audit_coverage(content, ["y", "x"]), audit_coverage(content, ["x", "y"]))

    def test_dead_rule(self) -> None:
        result = audit_coverage("/src/a.py @a\n*.py @py\n", ["src/a.py"])
        self.assertEqual([(i.line, i.kind) for i in result.issues], [(1, "shadowed")])

    def test_invalid_owner_is_reported_and_skipped(self) -> None:
        result = audit_coverage("* @ok\n*.py not-a-handle\n", ["a.py"])
        self.assertEqual([(i.line, i.kind) for i in result.issues], [(2, "invalid-owner")])
        self.assertEqual(result.owner_counts, (("@ok", 1),))

    def test_empty_file_list(self) -> None:
        result = audit_coverage("* @a\n", [])
        self.assertEqual(result.coverage_percent, 100.0)
        self.assertEqual(result.owner_counts, ())

    def test_bad_paths(self) -> None:
        with self.assertRaises(TypeError):
            audit_coverage("* @a\n", "a.py")
        for path in ("/abs", "../out"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                audit_coverage("* @a\n", [path])


if __name__ == "__main__":
    unittest.main()
