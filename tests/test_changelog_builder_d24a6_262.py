import unittest

from repo_ready.changelog_builder_d24a6_262 import (
    next_version,
    parse_commit,
    render_release_notes,
)


class TestChangelogBuilder(unittest.TestCase):
    def test_scoped(self) -> None:
        c = parse_commit("feat(api): add endpoint")
        self.assertEqual((c.type, c.scope, c.subject), ("feat", "api", "add endpoint"))
        self.assertFalse(c.breaking)

    def test_bang_and_footer(self) -> None:
        self.assertTrue(parse_commit("fix!: drop x").breaking)
        c = parse_commit("fix: y\n\nbody\n\nBREAKING CHANGE: removed z")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_note, "removed z")

    def test_non_conventional(self) -> None:
        c = parse_commit("Update stuff")
        self.assertFalse(c.conventional)
        self.assertEqual(next_version("1.2.3", ["Update stuff"]), "1.2.3")

    def test_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: b"]), "2.0.0")

    def test_zero_major(self) -> None:
        self.assertEqual(next_version("0.4.1", ["feat: b"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["fix: b"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["fix: b\n\nBREAKING CHANGE: x"]), "0.5.0")

    def test_invalid_version(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", [])

    def test_render_order(self) -> None:
        out = render_release_notes(
            "1.0.0",
            ["chore: tidy", "fix(ui): bug", "feat: new", "feat!: big", "misc"],
        )
        order = [out.index(h) for h in
                 ("### Breaking Changes", "### Features", "### Fixes", "### Other Changes")]
        self.assertEqual(order, sorted(order))
        self.assertIn("- **ui:** bug", out)
        self.assertEqual(out, render_release_notes(
            "1.0.0", ["misc", "feat!: big", "feat: new", "fix(ui): bug", "chore: tidy"]))


if __name__ == "__main__":
    unittest.main()
