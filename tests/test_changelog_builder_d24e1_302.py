import unittest

from repo_ready.changelog_builder_d24e1_302 import (
    ConventionalCommit,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_feat(self) -> None:
        c = parse_commit("feat: add export")
        self.assertIsInstance(c, ConventionalCommit)
        self.assertEqual(c.type, "feat")
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "add export")
        self.assertFalse(c.breaking)
        self.assertIsNone(c.breaking_description)

    def test_scope_is_parsed(self) -> None:
        c = parse_commit("fix(parser): handle empty input")
        self.assertEqual(c.type, "fix")
        self.assertEqual(c.scope, "parser")
        self.assertEqual(c.subject, "handle empty input")

    def test_bang_marks_breaking(self) -> None:
        c = parse_commit("feat(api)!: drop v1 endpoints")
        self.assertTrue(c.breaking)
        self.assertEqual(c.scope, "api")
        self.assertIsNone(c.breaking_description)

    def test_breaking_change_footer(self) -> None:
        msg = "fix: change default\n\nBody text.\n\nBREAKING CHANGE: default is now off"
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "default is now off")
        self.assertEqual(c.subject, "change default")
        self.assertIn("Body text.", c.body)

    def test_breaking_hyphen_footer(self) -> None:
        c = parse_commit("chore: x\n\nBREAKING-CHANGE: removed y")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "removed y")

    def test_non_conventional_returns_none(self) -> None:
        self.assertIsNone(parse_commit("Update README"))
        self.assertIsNone(parse_commit("feat add thing"))
        self.assertIsNone(parse_commit("feat:"))
        self.assertIsNone(parse_commit("feat(): empty scope"))
        self.assertIsNone(parse_commit(""))
        self.assertIsNone(parse_commit("\n\nfeat: body only"))

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]

    def test_crlf_and_trailing_whitespace(self) -> None:
        c = parse_commit("feat(ui): Button  \r\n\r\nBREAKING CHANGE: gone\r\n")
        self.assertEqual(c.scope, "ui")
        self.assertEqual(c.subject, "Button")
        self.assertEqual(c.breaking_description, "gone")
        self.assertIsNone(parse_commit("feat(ui):Button"))
        self.assertTrue(c.breaking)


class TestParseVersion(unittest.TestCase):
    def test_valid(self) -> None:
        self.assertEqual(parse_version("1.2.3"), (1, 2, 3))
        self.assertEqual(parse_version("v0.0.1"), (0, 0, 1))

    def test_invalid(self) -> None:
        for bad in ["1.2", "1.2.3-rc1", "01.2.3", "a.b.c", "", "1.2.3.4"]:
            with self.subTest(version=bad):
                with self.assertRaises(ValueError):
                    parse_version(bad)


class TestNextVersion(unittest.TestCase):
    def test_patch_from_fix(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")

    def test_minor_from_feat_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat(x): b"]), "1.3.0")

    def test_major_from_breaking_bang(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat!: drop"]), "2.0.0")

    def test_major_from_breaking_footer(self) -> None:
        self.assertEqual(
            next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: b", "feat: c"]),
            "2.0.0",
        )

    def test_no_releasable_commits_keeps_base(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: readme", "Random msg"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_non_conventional_breaking_text_does_not_bump(self) -> None:
        self.assertEqual(next_version("1.2.3", ["BREAKING CHANGE: nothing"]), "1.2.3")

    def test_v_prefix_base_is_normalised(self) -> None:
        self.assertEqual(next_version("v1.0.0", ["fix: a"]), "1.0.1")

    def test_pre_1_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: drop"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0")

    def test_pre_1_feat_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: a", "fix: b"]), "0.5.0")

    def test_pre_1_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix(core): a"]), "0.4.3")

    def test_invalid_base_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    def test_grouping_and_order(self) -> None:
        messages = [
            "chore: tidy",
            "fix(parser): trim",
            "feat: add x",
            "feat!: remove y",
            "Misc change",
            "fix: crash",
        ]
        expected = (
            "## 2.0.0\n\n"
            "### Breaking Changes\n"
            "- remove y\n\n"
            "### Features\n"
            "- add x\n\n"
            "### Bug Fixes\n"
            "- **parser:** trim\n"
            "- crash\n\n"
            "### Other Changes\n"
            "- tidy\n"
            "- Misc change\n"
        )
        self.assertEqual(render_release_notes(messages, "2.0.0"), expected)

    def test_breaking_footer_goes_to_breaking_section(self) -> None:
        out = render_release_notes(["fix: a\n\nBREAKING CHANGE: b"])
        self.assertEqual(out, "### Breaking Changes\n- a\n")

    def test_empty_sections_omitted_and_no_version(self) -> None:
        self.assertEqual(render_release_notes(["fix: a"]), "### Bug Fixes\n- a\n")

    def test_empty_input(self) -> None:
        self.assertEqual(render_release_notes([]), "")
        self.assertEqual(render_release_notes([], "1.0.0"), "## 1.0.0\n")

    def test_blank_messages_skipped(self) -> None:
        self.assertEqual(render_release_notes(["", "   "]), "")

    def test_deterministic(self) -> None:
        msgs = ["feat: b", "feat: a", "fix: c"]
        self.assertEqual(render_release_notes(msgs, "1.0.0"), render_release_notes(list(msgs), "1.0.0"))

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            render_release_notes([None])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
