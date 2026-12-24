import unittest

from repo_ready.codeowners_audit_m23_d03 import (
    audit_codeowners,
    parse_codeowners,
    resolve_owners,
)


class TestCodeownersAudit(unittest.TestCase):
    def test_last_match_wins_and_comments(self) -> None:
        rules = parse_codeowners("# c\n* @a\n\n/src/ @b # trailing\n")
        self.assertEqual(len(rules), 2)
        self.assertEqual(resolve_owners(rules, "src/x.py"), ("@b",))
        self.assertEqual(resolve_owners(rules, "x.py"), ("@a",))

    def test_anchored_vs_unanchored(self) -> None:
        rules = parse_codeowners("*.md @doc\n/docs/*.txt @t\nbuild/ @c\n")
        self.assertEqual(resolve_owners(rules, "a/b/r.md"), ("@doc",))
        self.assertEqual(resolve_owners(rules, "docs/a.txt"), ("@t",))
        self.assertEqual(resolve_owners(rules, "x/docs/a.txt"), ())
        self.assertEqual(resolve_owners(rules, "x/build/o/y"), ("@c",))

    def test_star_only_direct_children(self) -> None:
        rules = parse_codeowners("docs/* @d\n")
        self.assertEqual(resolve_owners(rules, "docs/a"), ("@d",))
        self.assertEqual(resolve_owners(rules, "docs/s/a"), ())

    def test_dead_rule_and_unowned(self) -> None:
        text = "src/ @a\nsrc/ @b\n* @c\nsrc/x.py @bad!\n"
        report = audit_codeowners(text, ["src/x.py", "README"])
        self.assertEqual([r.line for r in report.shadowed], [1, 2])
        self.assertEqual(report.invalid_owners, ((4, "@bad!"),))
        self.assertEqual(report.owner_counts, {"@c": 2})

    def test_unowned_coverage(self) -> None:
        report = audit_codeowners("src/ @a\n", ["src/a", "src/b", "x", "y"])
        self.assertEqual(report.unowned, ("x", "y"))
        self.assertEqual(report.coverage_percent, 50.0)
        self.assertEqual(report.owner_counts, {"@a": 2})

    def test_override_shadows(self) -> None:
        report = audit_codeowners("src/a @a\n* @b\n", ["src/a"])
        self.assertEqual([r.line for r in report.shadowed], [1])


if __name__ == "__main__":
    unittest.main()
