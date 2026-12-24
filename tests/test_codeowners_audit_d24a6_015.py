import unittest

from repo_ready.codeowners_audit_d24a6_015 import (
    audit_codeowners,
    parse_codeowners,
    resolve_owners,
)


class TestCodeownersAudit(unittest.TestCase):
    def test_comments_and_precedence(self) -> None:
        rules = parse_codeowners("# c\n* @a\n\n/docs/ @b  # trailing\n*.md @c\n")
        self.assertEqual(len(rules), 3)
        self.assertEqual(resolve_owners(rules, "x.py"), ("@a",))
        self.assertEqual(resolve_owners(rules, "docs/x.py"), ("@b",))
        self.assertEqual(resolve_owners(rules, "docs/x.md"), ("@c",))

    def test_anchored_vs_unanchored(self) -> None:
        rules = parse_codeowners("/a.txt @r\nb.txt @u\nsrc/c.txt @s\n")
        self.assertEqual(resolve_owners(rules, "a.txt"), ("@r",))
        self.assertEqual(resolve_owners(rules, "x/a.txt"), ())
        self.assertEqual(resolve_owners(rules, "x/y/b.txt"), ("@u",))
        self.assertEqual(resolve_owners(rules, "x/src/c.txt"), ())
        self.assertEqual(resolve_owners(rules, "src/c.txt"), ("@s",))

    def test_globs(self) -> None:
        rules = parse_codeowners("docs/* @d\n**/k/** @k\n")
        self.assertEqual(resolve_owners(rules, "docs/a"), ("@d",))
        self.assertEqual(resolve_owners(rules, "docs/a/b"), ())
        self.assertEqual(resolve_owners(rules, "p/q/k/z/w"), ("@k",))

    def test_dead_unowned_invalid_counts(self) -> None:
        text = "/src/ @a\n/src/ @b\n/lib/ not-valid\n*.md @a @b\n"
        res = audit_codeowners(text, ["src/x.py", "lib/y.py", "README.md", "z.txt"])
        self.assertEqual(res["dead_rules"], [1])
        self.assertEqual(res["unowned"], ["lib/y.py", "z.txt"])
        self.assertEqual(res["invalid_owners"], [{"line": 3, "owner": "not-valid"}])
        self.assertEqual(res["owner_counts"], {"@a": 1, "@b": 2})
        self.assertEqual(res["coverage_percent"], 50.0)

    def test_empty(self) -> None:
        self.assertEqual(audit_codeowners("", [])["coverage_percent"], 100.0)


if __name__ == "__main__":
    unittest.main()
