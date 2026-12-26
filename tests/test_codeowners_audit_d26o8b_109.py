import unittest

from repo_ready.codeowners_audit_d26o8b_109 import (
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


class TestCodeownersAudit(unittest.TestCase):
    def test_comments_and_precedence(self) -> None:
        rules = parse_codeowners("# c\n\n* @a\n*.py @b # tail\n")
        self.assertEqual(len(rules), 2)
        self.assertEqual(resolve_owners(rules, "x/y.py"), ("@b",))
        self.assertEqual(resolve_owners(rules, "x/y.md"), ("@a",))
        rules = parse_codeowners("*.py @b\n* @a\n")
        self.assertEqual(resolve_owners(rules, "y.py"), ("@a",))

    def test_anchored_vs_unanchored(self) -> None:
        rules = parse_codeowners("/docs/ @d\nREADME.md @r\nsrc/*.c @c\n")
        self.assertEqual(resolve_owners(rules, "docs/a/b.md"), ("@d",))
        self.assertEqual(resolve_owners(rules, "x/docs/a.md"), ())
        self.assertEqual(resolve_owners(rules, "a/b/README.md"), ("@r",))
        self.assertEqual(resolve_owners(rules, "src/a.c"), ("@c",))
        self.assertEqual(resolve_owners(rules, "x/src/a.c"), ())
        self.assertEqual(resolve_owners(rules, "src/n/a.c"), ())

    def test_globstar(self) -> None:
        rules = parse_codeowners("a/**/z.txt @g\nb/** @h\n")
        self.assertEqual(resolve_owners(rules, "a/z.txt"), ("@g",))
        self.assertEqual(resolve_owners(rules, "a/x/y/z.txt"), ("@g",))
        self.assertEqual(resolve_owners(rules, "b/x/y"), ("@h",))

    def test_dead_rules_and_unowned(self) -> None:
        text = "*.py @a\n/src/ @b\n/src/*.py @c\n/nothing/ @d\nbad @@x\n"
        rep = audit_codeowners(text, ["src/a.py", "top.py", "README.md"])
        self.assertEqual(rep.unowned, ("README.md",))
        self.assertEqual([r.line for r in rep.dead_rules], [2, 4])
        self.assertEqual(rep.invalid_owners, ((5, "@@x"),))
        self.assertEqual(rep.owner_counts, {"@a": 1, "@c": 1})
        self.assertEqual(rep.coverage_percent, 66.67)

    def test_empty_and_owner_validation(self) -> None:
        rep = audit_codeowners("* @a\n", [])
        self.assertEqual(rep.coverage_percent, 0.0)
        self.assertTrue(is_valid_owner("@org/team"))
        self.assertTrue(is_valid_owner("a@b.com"))
        self.assertFalse(is_valid_owner("user"))
        self.assertFalse(is_valid_owner("@" + "a" * 40))

    def test_no_owner_unsets(self) -> None:
        rules = parse_codeowners("* @a\n/x/\n")
        self.assertEqual(resolve_owners(rules, "x/f"), ())


if __name__ == "__main__":
    unittest.main()
