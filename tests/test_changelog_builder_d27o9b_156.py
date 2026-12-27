import unittest

from repo_ready.changelog_builder_d27o9b_156 import (
    next_version,
    parse_commit,
    render_changelog,
)


class TestChangelogBuilder(unittest.TestCase):
    def test_scoped(self) -> None:
        c = parse_commit("feat(api): add thing")
        self.assertEqual((c.type, c.scope, c.subject, c.breaking), ("feat", "api", "add thing", False))

    def test_bang(self) -> None:
        self.assertTrue(parse_commit("fix!: drop x").breaking)

    def test_footer(self) -> None:
        c = parse_commit("feat: x\n\nBREAKING CHANGE: gone")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_note, "gone")

    def test_non_conventional(self) -> None:
        c = parse_commit("Updated stuff")
        self.assertFalse(c.conventional)
        self.assertFalse(c.breaking)
        self.assertEqual(next_version("1.2.3", ["Updated stuff"]), "1.2.3")

    def test_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: b"]), "2.0.0")

    def test_zero_major(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat!: b"]), "0.3.0")
        self.assertEqual(next_version("0.2.3", ["feat: b"]), "0.2.4")
        self.assertEqual(next_version("0.2.3", ["fix: b"]), "0.2.4")

    def test_invalid_base(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", [])

    def test_render(self) -> None:
        out = render_changelog(
            "1.0.0",
            ["chore: z", "fix(a): f", "feat: g", "feat: h\n\nBREAKING CHANGE: big", "wip"],
        )
        self.assertEqual(
            out,
            "## 2.0.0\n\n### Breaking Changes\n- big\n\n### Features\n- g\n\n"
            "### Fixes\n- **a:** f\n\n### Other Changes\n- wip\n- z\n",
        )


if __name__ == "__main__":
    unittest.main()
