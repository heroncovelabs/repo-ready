import unittest

from repo_ready.changelog_builder_d25o4_032 import (
    build_release,
    next_version,
    parse_commit,
    parse_version,
    render_changelog,
)


class TestParse(unittest.TestCase):
    def test_scoped(self) -> None:
        c = parse_commit("feat(api): add endpoint")
        self.assertEqual((c.type, c.scope, c.subject), ("feat", "api", "add endpoint"))
        self.assertFalse(c.breaking)

    def test_bang(self) -> None:
        self.assertTrue(parse_commit("fix!: drop old flag").breaking)

    def test_breaking_footer(self) -> None:
        c = parse_commit("feat: new thing\n\nbody\n\nBREAKING CHANGE: removed x\n  and y")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_notes, ("removed x and y",))

    def test_non_conventional(self) -> None:
        c = parse_commit("Update readme")
        self.assertIsNone(c.type)
        self.assertEqual(c.subject, "Update readme")
        self.assertFalse(c.breaking)

    def test_invalid_version(self) -> None:
        with self.assertRaises(ValueError):
            parse_version("1.2")


class TestVersion(unittest.TestCase):
    def test_post_1_0(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: b"]), "2.0.0")

    def test_zero_major(self) -> None:
        self.assertEqual(next_version("0.4.1", ["feat: b"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["fix: b"]), "0.4.2")
        self.assertEqual(
            next_version("0.4.1", ["chore: x\n\nBREAKING CHANGE: y"]), "0.5.0"
        )

    def test_no_release(self) -> None:
        self.assertEqual(next_version("1.0.0", ["chore: x", "random"]), "1.0.0")


class TestRender(unittest.TestCase):
    def test_order_and_determinism(self) -> None:
        msgs = ["chore: tidy", "fix(core): bug", "feat(ui): shiny", "feat!: gone", "misc"]
        a = render_changelog("2.0.0", msgs)
        b = render_changelog("2.0.0", list(reversed(msgs)))
        self.assertEqual(a, b)
        idx = [a.index(h) for h in ("Breaking", "Features", "Bug Fixes", "Other")]
        self.assertEqual(idx, sorted(idx))
        self.assertIn("- **ui:** shiny", a)

    def test_build_release(self) -> None:
        v, notes = build_release("0.1.0", ["feat: x"], date="2024-01-01")
        self.assertEqual(v, "0.1.1")
        self.assertTrue(notes.startswith("## 0.1.1 (2024-01-01)\n"))


if __name__ == "__main__":
    unittest.main()
