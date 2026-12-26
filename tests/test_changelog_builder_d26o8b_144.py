import unittest

from repo_ready.changelog_builder_d26o8b_144 import (
    next_version,
    parse_commit,
    render_changelog,
)


class TestParse(unittest.TestCase):
    def test_scoped(self) -> None:
        c = parse_commit("feat(api): add endpoint")
        self.assertEqual((c.type, c.scope, c.subject), ("feat", "api", "add endpoint"))
        self.assertFalse(c.breaking)

    def test_bang(self) -> None:
        c = parse_commit("fix!: drop old behaviour")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_notes, ("drop old behaviour",))

    def test_breaking_footer(self) -> None:
        c = parse_commit("feat: x\n\nbody\n\nBREAKING CHANGE: config renamed\nacross files")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_notes, ("config renamed across files",))

    def test_non_conventional(self) -> None:
        c = parse_commit("Update readme")
        self.assertFalse(c.conventional)
        self.assertEqual(c.type, "other")
        self.assertFalse(c.breaking)


class TestVersion(unittest.TestCase):
    def test_post_one(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: b"]), "2.0.0")
        self.assertEqual(next_version("1.2.3", ["chore: b", "random"]), "1.2.3")

    def test_zero_x(self) -> None:
        self.assertEqual(next_version("0.4.0", ["feat: a"]), "0.4.1")
        self.assertEqual(next_version("0.4.0", ["fix: a"]), "0.4.1")
        self.assertEqual(next_version("0.4.1", ["fix: a\n\nBREAKING CHANGE: x"]), "0.5.0")

    def test_invalid(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", [])


class TestRender(unittest.TestCase):
    def test_order_and_determinism(self) -> None:
        msgs = ["chore: tidy", "fix(ui): bug", "feat: shiny", "feat(core)!: gone", "wip"]
        out = render_changelog("2.0.0", msgs, "2026-01-01")
        self.assertEqual(out, render_changelog("2.0.0", list(reversed(msgs)), "2026-01-01"))
        idx = [out.index(h) for h in ("Breaking Changes", "Features", "Fixes", "Other Changes")]
        self.assertEqual(idx, sorted(idx))
        self.assertIn("## 2.0.0 (2026-01-01)", out)
        self.assertIn("- **ui:** bug", out)


if __name__ == "__main__":
    unittest.main()
