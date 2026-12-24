import unittest

from repo_ready.changelog_builder_d24e1_074 import (
    next_version,
    parse_commit,
    render_changelog,
)


class TestParse(unittest.TestCase):
    def test_scoped(self) -> None:
        c = parse_commit("feat(api): add endpoint")
        self.assertEqual((c.type, c.scope, c.subject, c.breaking), ("feat", "api", "add endpoint", False))

    def test_bang(self) -> None:
        self.assertTrue(parse_commit("fix!: drop x").breaking)

    def test_footer(self) -> None:
        c = parse_commit("feat: x\n\nBREAKING CHANGE: removed y")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_note, "removed y")

    def test_non_conventional(self) -> None:
        c = parse_commit("Update readme")
        self.assertFalse(c.conventional)
        self.assertFalse(c.breaking)


class TestVersion(unittest.TestCase):
    def test_stable(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: b"]), "2.0.0")

    def test_zero_major(self) -> None:
        self.assertEqual(next_version("0.4.1", ["feat: a"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["feat: a\n\nBREAKING CHANGE: z"]), "0.5.0")

    def test_no_release(self) -> None:
        self.assertEqual(next_version("1.0.0", ["chore: a", "random"]), "1.0.0")

    def test_invalid(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.0", [])


class TestRender(unittest.TestCase):
    def test_order_and_determinism(self) -> None:
        msgs = ["chore: tidy", "fix(core): bug", "feat: shiny", "feat!: gone\n\nBREAKING CHANGE: api removed"]
        out = render_changelog("2.0.0", msgs)
        self.assertEqual(out, render_changelog("2.0.0", list(reversed(msgs))))
        pos = [out.index(h) for h in ("Breaking", "Features", "Fixes", "Other")]
        self.assertEqual(pos, sorted(pos))
        self.assertIn("- **core:** bug", out)
        self.assertIn("- api removed", out)


if __name__ == "__main__":
    unittest.main()
