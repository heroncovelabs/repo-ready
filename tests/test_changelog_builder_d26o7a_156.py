import unittest

from repo_ready.changelog_builder_d26o7a_156 import (
    next_version,
    parse_commit,
    render_changelog,
)


class TestChangelogBuilder(unittest.TestCase):
    def test_scoped(self) -> None:
        c = parse_commit("feat(api): add x")
        self.assertEqual((c.type, c.scope, c.subject, c.breaking), ("feat", "api", "add x", False))

    def test_bang_and_footer(self) -> None:
        self.assertTrue(parse_commit("fix!: drop y").breaking)
        c = parse_commit("fix: z\n\nBREAKING CHANGE: api gone")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_note, "api gone")

    def test_non_conventional(self) -> None:
        c = parse_commit("random words")
        self.assertFalse(c.conventional)
        self.assertEqual(next_version("1.2.3", ["random words"]), "1.2.3")

    def test_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["feat: a", "fix: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: x"]), "2.0.0")

    def test_zero_major(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat!: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")

    def test_invalid_version(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", [])

    def test_render_order_and_determinism(self) -> None:
        msgs = ["chore: c", "fix: b", "feat(ui): a", "feat!: big", "misc"]
        out = render_changelog("1.0.0", msgs)
        self.assertEqual(out, render_changelog("1.0.0", list(reversed(msgs))))
        pos = [out.index(f"### {s}") for s in
               ("Breaking Changes", "Features", "Fixes", "Other Changes")]
        self.assertEqual(pos, sorted(pos))
        self.assertIn("- **ui:** a", out)


if __name__ == "__main__":
    unittest.main()
