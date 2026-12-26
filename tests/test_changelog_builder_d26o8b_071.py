import unittest

from repo_ready.changelog_builder_d26o8b_071 import (
    next_version,
    parse_commit,
    render_changelog,
)


class TestChangelogBuilder(unittest.TestCase):
    def test_scoped(self) -> None:
        c = parse_commit("feat(api): add x")
        self.assertEqual((c.type, c.scope, c.breaking, c.subject), ("feat", "api", False, "add x"))

    def test_bang(self) -> None:
        self.assertTrue(parse_commit("fix!: drop y").breaking)

    def test_footer(self) -> None:
        c = parse_commit("feat: a\n\nBREAKING CHANGE: gone")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_note, "gone")

    def test_non_conventional(self) -> None:
        c = parse_commit("random words")
        self.assertIsNone(c.type)
        self.assertFalse(c.breaking)

    def test_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["feat: a"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: a"]), "2.0.0")

    def test_zero_major(self) -> None:
        self.assertEqual(next_version("0.4.1", ["feat: a"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["fix: a"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["chore: a\n\nBREAKING CHANGE: x"]), "0.5.0")

    def test_invalid_version(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", [])

    def test_render(self) -> None:
        out = render_changelog(
            "1.0.0",
            ["chore: z", "fix: b", "feat(ui): a", "feat!: big", "junk"],
        )
        self.assertLess(out.index("Breaking"), out.index("Features"))
        self.assertLess(out.index("Features"), out.index("Fixes"))
        self.assertLess(out.index("Fixes"), out.index("Other Changes"))
        self.assertIn("- **ui:** a", out)
        self.assertEqual(out, render_changelog("1.0.0", ["junk", "feat!: big", "feat(ui): a", "fix: b", "chore: z"]))


if __name__ == "__main__":
    unittest.main()
