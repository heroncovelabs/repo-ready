import unittest

from repo_ready.changelog_builder_d24e1_126 import (
    next_version,
    parse_commit,
    render_changelog,
)


class TestParse(unittest.TestCase):
    def test_scoped(self) -> None:
        c = parse_commit("feat(api): add endpoint")
        self.assertEqual((c.type, c.scope, c.subject, c.breaking), ("feat", "api", "add endpoint", False))

    def test_bang(self) -> None:
        self.assertTrue(parse_commit("fix!: drop old").breaking)

    def test_footer(self) -> None:
        c = parse_commit("feat: x\n\nbody\n\nBREAKING CHANGE: removed y")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_note, "removed y")

    def test_non_conventional(self) -> None:
        c = parse_commit("Update readme")
        self.assertIsNone(c.type)
        self.assertFalse(c.conventional)
        self.assertFalse(c.breaking)


class TestVersion(unittest.TestCase):
    def test_post_1(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: b"]), "2.0.0")

    def test_zero_x(self) -> None:
        self.assertEqual(next_version("0.4.1", ["feat: a"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["fix: a"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["fix: a\n\nBREAKING CHANGE: z"]), "0.5.0")

    def test_no_bump(self) -> None:
        self.assertEqual(next_version("1.0.0", ["chore: x", "random"]), "1.0.0")

    def test_invalid(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.0", [])


class TestRender(unittest.TestCase):
    def test_order_and_determinism(self) -> None:
        commits = ["chore: tidy", "fix(core): bug", "feat: shiny", "feat!: gone", "wip stuff"]
        out = render_changelog("1.0.0", commits, "2026-01-01")
        self.assertEqual(out, render_changelog("1.0.0", list(commits), "2026-01-01"))
        idx = [out.index(h) for h in ("Breaking Changes", "Features", "Fixes", "Other Changes")]
        self.assertEqual(idx, sorted(idx))
        self.assertIn("- **core:** bug", out)
        self.assertTrue(out.startswith("## 1.0.0 (2026-01-01)"))


if __name__ == "__main__":
    unittest.main()
