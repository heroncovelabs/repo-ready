import unittest

from repo_ready.changelog_builder_d27n2_021 import (
    next_version,
    parse_commit,
    render_changelog,
)


class TestParse(unittest.TestCase):
    def test_scoped_and_bang(self) -> None:
        c = parse_commit("feat(api)!: drop v1")
        self.assertEqual((c.type, c.scope, c.breaking, c.subject), ("feat", "api", True, "drop v1"))

    def test_plain(self) -> None:
        c = parse_commit("fix: handle nil")
        self.assertEqual((c.type, c.scope, c.breaking), ("fix", None, False))

    def test_breaking_footer(self) -> None:
        c = parse_commit("feat: x\n\nbody\n\nBREAKING CHANGE: config renamed")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_notes, ("config renamed",))
        self.assertTrue(parse_commit("fix: x\n\nBREAKING-CHANGE: y").breaking)

    def test_non_conventional(self) -> None:
        for msg in ("Update readme", "feat:missing space", "feat(): x", "wip"):
            c = parse_commit(msg)
            self.assertFalse(c.conventional)
            self.assertFalse(c.breaking)

    def test_body_mention_is_not_footer(self) -> None:
        self.assertFalse(parse_commit("fix: x\n\nthis is not a BREAKING CHANGE: really").breaking)

    def test_errors(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  ")
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_stable(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b", "fix!: c"]), "2.0.0")
        self.assertEqual(next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: z"]), "2.0.0")

    def test_zero_major(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")

    def test_no_release(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "random"]), "1.2.3")
        self.assertEqual(next_version("v1.2.3", []), "1.2.3")

    def test_invalid_base(self) -> None:
        for bad in ("1.2", "1.2.3-rc.1", "01.2.3", ""):
            with self.assertRaises(ValueError):
                next_version(bad, [])


class TestRender(unittest.TestCase):
    def test_order_and_determinism(self) -> None:
        commits = [
            "chore: tidy",
            "fix(b): zed",
            "feat(a): new",
            "Random message",
            "feat!: gone\n\nBREAKING CHANGE: removed old api",
            "fix: alpha",
        ]
        expected = (
            "## 2.0.0\n\n"
            "### Breaking Changes\n\n- removed old api\n\n"
            "### Features\n\n- **a:** new\n\n"
            "### Fixes\n\n- **b:** zed\n- alpha\n\n"
            "### Other Changes\n\n- Random message\n- tidy\n"
        )
        # sorted lexicographically: "- **b:**" sorts before "- alpha"
        self.assertEqual(render_changelog("2.0.0", commits), expected)
        self.assertEqual(render_changelog("2.0.0", commits[::-1]), expected)

    def test_empty_sections_omitted(self) -> None:
        self.assertEqual(render_changelog("0.1.1", ["fix: a"]), "## 0.1.1\n\n### Fixes\n\n- a\n")


if __name__ == "__main__":
    unittest.main()
