import unittest

from repo_ready.changelog_builder_d25o6b_156 import (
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
        self.assertTrue(parse_commit("fix!: drop old flag").breaking)

    def test_footer(self) -> None:
        c = parse_commit("feat: x\n\nbody\n\nBREAKING CHANGE: removed y")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_note, "removed y")

    def test_non_conventional(self) -> None:
        c = parse_commit("Update readme")
        self.assertFalse(c.conventional)
        self.assertEqual(c.subject, "Update readme")


class TestVersion(unittest.TestCase):
    def test_post_1(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: b"]), "2.0.0")
        self.assertEqual(next_version("1.2.3", ["chore: z", "wip"]), "1.2.3")

    def test_pre_1(self) -> None:
        self.assertEqual(next_version("0.4.0", ["feat!: b"]), "0.5.0")
        self.assertEqual(next_version("0.4.0", ["feat: b"]), "0.4.1")
        self.assertEqual(next_version("0.4.0", ["fix: b"]), "0.4.1")
        self.assertEqual(next_version("0.4.0", ["feat: b\n\nBREAKING CHANGE: x"]), "0.5.0")

    def test_invalid(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", [])


class TestRender(unittest.TestCase):
    def test_order_and_determinism(self) -> None:
        msgs = ["chore: tidy", "fix(core): bug", "feat: new", "oops", "feat(x)!: gone"]
        out = render_changelog("2.0.0", msgs)
        idx = [out.index(h) for h in ("Breaking Changes", "Features", "Fixes", "Other Changes")]
        self.assertEqual(idx, sorted(idx))
        self.assertIn("- **core:** bug", out)
        self.assertEqual(out, render_changelog("2.0.0", list(reversed(msgs))))

    def test_build_release(self) -> None:
        v, notes = build_release("0.1.0", ["feat: a"], "2026-01-01")
        self.assertEqual(v, "0.1.1")
        self.assertTrue(notes.startswith("## 0.1.1 (2026-01-01)"))


if __name__ == "__main__":
    unittest.main()
