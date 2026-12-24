import unittest

from repo_ready.changelog_builder_m23_d02 import (
    next_version,
    parse_commit,
    render_changelog,
)


class TestChangelogBuilder(unittest.TestCase):
    def test_scoped(self) -> None:
        c = parse_commit("feat(api): add x")
        self.assertEqual((c.type, c.scope, c.breaking, c.subject), ("feat", "api", False, "add x"))

    def test_bang_and_footer(self) -> None:
        self.assertTrue(parse_commit("fix!: drop").breaking)
        c = parse_commit("feat: a\n\nBREAKING CHANGE: gone")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_note, "gone")

    def test_non_conventional(self) -> None:
        c = parse_commit("random message")
        self.assertIsNone(c.type)
        self.assertEqual(next_version("1.2.3", ["random message"]), "1.2.3")

    def test_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b\n\nBREAKING-CHANGE: x"]), "2.0.0")

    def test_zero_major(self) -> None:
        self.assertEqual(next_version("0.4.1", ["feat!: x"]), "0.5.0")
        self.assertEqual(next_version("0.4.1", ["feat: x"]), "0.4.2")
        self.assertEqual(next_version("v0.4.1", ["fix: x"]), "0.4.2")

    def test_invalid_version(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", [])

    def test_render(self) -> None:
        out = render_changelog("1.0.0", ["fix: z", "feat(a): y", "chore: c", "x!: b", "plain"])
        self.assertEqual(out, render_changelog("1.0.0", ["plain", "x!: b", "chore: c", "feat(a): y", "fix: z"]))
        self.assertTrue(out.startswith("## 2.0.0"))
        order = [out.index(h) for h in ("Breaking Changes", "Features", "Fixes", "Other Changes")]
        self.assertEqual(order, sorted(order))
        self.assertIn("- **a:** y", out)


if __name__ == "__main__":
    unittest.main()
