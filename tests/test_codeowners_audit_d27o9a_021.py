import unittest

from repo_ready.codeowners_audit_d27o9a_021 import (
    audit,
    parse_codeowners,
    resolve_owners,
)

TEXT = """# comment
*       @a
/docs/  @docs # inline
*.py    @py
/src/*.py @src
"""


class TestCodeowners(unittest.TestCase):
    def test_comments_skipped(self) -> None:
        self.assertEqual(len(parse_codeowners(TEXT)), 4)

    def test_precedence_last_wins(self) -> None:
        r = parse_codeowners(TEXT)
        self.assertEqual(resolve_owners(r, "README.md"), ("@a",))
        self.assertEqual(resolve_owners(r, "docs/x.py"), ("@py",))
        self.assertEqual(resolve_owners(r, "docs/x.md"), ("@docs",))

    def test_anchored_vs_unanchored(self) -> None:
        r = parse_codeowners(TEXT)
        self.assertEqual(resolve_owners(r, "src/m.py"), ("@src",))
        self.assertEqual(resolve_owners(r, "src/sub/m.py"), ("@py",))
        self.assertEqual(resolve_owners(r, "x/docs/a.md"), ("@a",))

    def test_trailing_star_direct_children_only(self) -> None:
        r = parse_codeowners("docs/* @d\n")
        self.assertEqual(resolve_owners(r, "docs/a.md"), ("@d",))
        self.assertEqual(resolve_owners(r, "docs/sub/a.md"), ())

    def test_dead_and_unowned(self) -> None:
        rep = audit("*.md @a\n*.md @b\n/x/ @c\n*.py\n", ["a.md", "b.py", "c.txt"])
        self.assertEqual(rep.dead_rules, [1])
        self.assertEqual(rep.unused_rules, [3])
        self.assertEqual(rep.unowned, ["b.py", "c.txt"])
        self.assertEqual(rep.owner_counts, {"@b": 1})
        self.assertEqual(rep.coverage_percent, 33.33)

    def test_invalid_owner(self) -> None:
        rep = audit("* @ok bad @org/team a@b.io\n", ["f"])
        self.assertEqual(rep.invalid_owners, [(1, "bad")])

    def test_empty(self) -> None:
        self.assertEqual(audit("", []).coverage_percent, 100.0)


if __name__ == "__main__":
    unittest.main()
