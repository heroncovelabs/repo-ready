import unittest

from repo_ready.changelog_builder_d26o7b_183 import (
    next_version,
    parse_commit,
    render_changelog,
)


class TestChangelogBuilder(unittest.TestCase):
    def test_scoped(self) -> None:
        c = parse_commit("feat(api): add endpoint")
        self.assertEqual((c.type, c.scope, c.subject, c.breaking), ("feat", "api", "add endpoint", False))

    def test_bang(self) -> None:
        self.assertTrue(parse_commit("fix!: drop x").breaking)

    def test_breaking_footer(self) -> None:
        c = parse_commit("feat: x\n\nBREAKING CHANGE: removed y")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_note, "removed y")

    def test_non_conventional(self) -> None:
        c = parse_commit("just some words")
        self.assertIsNone(c.type)
        self.assertFalse(c.breaking)
        self.assertEqual(next_version("1.2.3", [c]), "1.2.3")

    def test_bumps_stable(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: b"]), "2.0.0")

    def test_bumps_zero_x(self) -> None:
        self.assertEqual(next_version("0.4.0", ["feat: b"]), "0.4.1")
        self.assertEqual(next_version("0.4.0", ["fix: b"]), "0.4.1")
        self.assertEqual(next_version("0.4.0", ["fix: b\n\nBREAKING CHANGE: z"]), "0.5.0")

    def test_invalid_version(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", [])

    def test_render_order_and_determinism(self) -> None:
        msgs = ["chore: tidy", "fix(core): bug", "feat: new", "feat!: gone", "odd message"]
        out = render_changelog("1.0.0", msgs)
        self.assertEqual(out, render_changelog("1.0.0", list(reversed(msgs))))
        idx = [out.index(f"### {t}") for t in ("Breaking Changes", "Features", "Fixes", "Other Changes")]
        self.assertEqual(idx, sorted(idx))
        self.assertIn("- **core:** bug", out)


if __name__ == "__main__":
    unittest.main()
