import unittest

from repo_ready.changelog_builder_d25o3_183 import (
    build_release,
    next_version,
    parse_commit,
    render_changelog,
)


class TestParse(unittest.TestCase):
    def test_scoped(self) -> None:
        c = parse_commit("feat(api): add endpoint")
        self.assertEqual((c.type, c.scope, c.subject, c.breaking), ("feat", "api", "add endpoint", False))

    def test_bang(self) -> None:
        c = parse_commit("fix!: drop old flag")
        self.assertTrue(c.breaking)
        self.assertIsNone(c.scope)

    def test_breaking_footer(self) -> None:
        c = parse_commit("feat: x\n\nbody text\n\nBREAKING CHANGE: config renamed\nacross files")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_notes, ("config renamed across files",))
        self.assertEqual(c.body, "body text")

    def test_non_conventional(self) -> None:
        c = parse_commit("Update readme")
        self.assertIsNone(c.type)
        self.assertEqual(c.subject, "Update readme")
        self.assertFalse(c.breaking)


class TestVersion(unittest.TestCase):
    def test_stable(self) -> None:
        self.assertEqual(next_version("1.2.3", [parse_commit("fix: a")]), "1.2.4")
        both = [parse_commit("fix: a"), parse_commit("feat: b")]
        self.assertEqual(next_version("1.2.3", both), "1.3.0")
        self.assertEqual(next_version("1.2.3", [parse_commit("feat!: b")]), "2.0.0")

    def test_zero_major(self) -> None:
        self.assertEqual(next_version("0.4.0", [parse_commit("feat: a")]), "0.4.1")
        self.assertEqual(next_version("0.4.0", [parse_commit("fix: a")]), "0.4.1")
        brk = [parse_commit("chore: a\n\nBREAKING CHANGE: x")]
        self.assertEqual(next_version("0.4.1", brk), "0.5.0")

    def test_no_release(self) -> None:
        self.assertEqual(next_version("1.0.0", [parse_commit("docs: a"), parse_commit("misc")]), "1.0.0")

    def test_invalid(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.0", [])


class TestRender(unittest.TestCase):
    def test_order_and_determinism(self) -> None:
        msgs = ["chore: tidy", "fix(b): z", "feat(a): y", "oops", "feat!: big\n\nBREAKING CHANGE: gone"]
        v, md = build_release("1.0.0", msgs, "2026-01-01")
        self.assertEqual(v, "2.0.0")
        self.assertEqual(md, build_release("1.0.0", list(reversed(msgs)), "2026-01-01")[1])
        self.assertLess(md.index("Breaking"), md.index("Features"))
        self.assertLess(md.index("Features"), md.index("Bug Fixes"))
        self.assertLess(md.index("Bug Fixes"), md.index("Other Changes"))
        self.assertIn("- **a:** y", md)
        self.assertIn("- gone", md)
        self.assertTrue(md.startswith("## 2.0.0 (2026-01-01)\n"))

    def test_empty(self) -> None:
        self.assertEqual(render_changelog("1.0.0", []), "## 1.0.0\n")


if __name__ == "__main__":
    unittest.main()
