import unittest

from repo_ready.codeowners_audit_d26o7c_121 import (
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


class TestCodeownersAudit(unittest.TestCase):
    def test_precedence_last_wins(self) -> None:
        rules = parse_codeowners("* @a  # c\n# x\n/docs/ @b\n*.md @c\n")
        self.assertEqual(len(rules), 3)
        self.assertEqual(resolve_owners(rules, "src/x.py"), ("@a",))
        self.assertEqual(resolve_owners(rules, "docs/x.py"), ("@b",))
        self.assertEqual(resolve_owners(rules, "docs/x.md"), ("@c",))

    def test_anchored_vs_unanchored(self) -> None:
        rules = parse_codeowners("/build.js @a\nlint.js @b\ndocs/* @c\n")
        self.assertEqual(resolve_owners(rules, "build.js"), ("@a",))
        self.assertEqual(resolve_owners(rules, "x/build.js"), ())
        self.assertEqual(resolve_owners(rules, "x/y/lint.js"), ("@b",))
        self.assertEqual(resolve_owners(rules, "docs/a.txt"), ("@c",))
        self.assertEqual(resolve_owners(rules, "docs/a/b.txt"), ())
        self.assertEqual(resolve_owners(rules, "x/docs/a.txt"), ())

    def test_dead_and_unowned_and_coverage(self) -> None:
        text = "*.py @a\nsrc/ @b\nsrc/*.py @c\n*.py @d\nbad @@x\n"
        rep = audit_codeowners(text, ["src/a.py", "README", "src/b.txt"])
        self.assertEqual(rep.unowned, ["README"])
        self.assertEqual([r.line for r in rep.dead_rules], [1, 3])
        self.assertEqual(rep.invalid_owners, [(5, "@@x")])
        self.assertEqual(rep.owner_counts, {"@b": 1, "@d": 1})
        self.assertEqual(rep.coverage_percent, 66.67)

    def test_empty_and_owner_validation(self) -> None:
        self.assertEqual(audit_codeowners("", []).coverage_percent, 0.0)
        self.assertTrue(is_valid_owner("@org/team"))
        self.assertTrue(is_valid_owner("a@b.com"))
        self.assertFalse(is_valid_owner("nope"))


if __name__ == "__main__":
    unittest.main()
