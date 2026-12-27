import unittest

from repo_ready.changelog_builder_d27n2_070 import (
    next_version,
    parse_commit,
    parse_version,
    render_changelog,
)


class TestParse(unittest.TestCase):
    def test_scoped_and_bang(self) -> None:
        c = parse_commit("feat(api)!: drop v1")
        self.assertEqual((c.type, c.scope, c.breaking, c.subject), ("feat", "api", True, "drop v1"))

    def test_breaking_footer(self) -> None:
        c = parse_commit("fix: x\n\nbody\n\nBREAKING CHANGE: config renamed")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_notes, ("config renamed",))

    def test_non_conventional(self) -> None:
        c = parse_commit("Update stuff")
        self.assertFalse(c.conventional)
        self.assertFalse(c.breaking)
        self.assertEqual(c.subject, "Update stuff")

    def test_bad_version(self) -> None:
        with self.assertRaises(ValueError):
            parse_version("1.2")


class TestNextVersion(unittest.TestCase):
    def test_stable(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: b"]), "2.0.0")
        self.assertEqual(next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: x"]), "2.0.0")

    def test_pre_one(self) -> None:
        self.assertEqual(next_version("0.4.1", ["feat: b"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["feat(x)!: b"]), "0.5.0")
        self.assertEqual(next_version("0.4.1", ["fix: b"]), "0.4.2")

    def test_no_bump(self) -> None:
        self.assertEqual(next_version("1.0.0", ["docs: a", "random message"]), "1.0.0")


class TestRender(unittest.TestCase):
    def test_order_and_determinism(self) -> None:
        commits = ["chore: z", "fix(b): two", "Random", "feat(a): one", "feat!: gone\n\nBREAKING CHANGE: it is gone"]
        out = render_changelog("2.0.0", commits, date="2026-01-01")
        self.assertEqual(out, render_changelog("2.0.0", list(reversed(commits)), date="2026-01-01"))
        self.assertEqual(
            out,
            "## 2.0.0 - 2026-01-01\n\n### Breaking Changes\n\n- it is gone\n\n"
            "### Features\n\n- **a:** one\n- gone\n\n### Fixes\n\n- **b:** two\n\n"
            "### Other Changes\n\n- Random\n- chore: z\n",
        )


if __name__ == "__main__":
    unittest.main()
