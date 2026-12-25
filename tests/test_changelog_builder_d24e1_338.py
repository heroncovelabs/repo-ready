import unittest

from repo_ready.changelog_builder_d24e1_338 import (
    ConventionalCommit,
    next_version,
    parse_base_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_fix(self) -> None:
        c = parse_commit("fix: handle empty input")
        self.assertEqual(c.type, "fix")
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "handle empty input")
        self.assertFalse(c.breaking)
        self.assertIsNone(c.breaking_description)
        self.assertEqual(c.body, "")
        self.assertEqual(c.footers, ())

    def test_scoped_commit_and_type_lowercased(self) -> None:
        c = parse_commit("Feat(api): add endpoint")
        self.assertIsInstance(c, ConventionalCommit)
        self.assertEqual(c.type, "feat")
        self.assertEqual(c.scope, "api")
        self.assertEqual(c.subject, "add endpoint")

    def test_empty_scope_is_none(self) -> None:
        self.assertIsNone(parse_commit("chore(): tidy").scope)

    def test_bang_marks_breaking(self) -> None:
        c = parse_commit("feat(core)!: drop python 3.8")
        self.assertTrue(c.breaking)
        self.assertEqual(c.scope, "core")
        self.assertIsNone(c.breaking_description)

    def test_breaking_change_footer(self) -> None:
        msg = "feat: new parser\n\nSome body text.\n\nBREAKING CHANGE: old flag removed"
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "old flag removed")
        self.assertEqual(c.body, "Some body text.")
        self.assertEqual(c.footers, (("BREAKING CHANGE", "old flag removed"),))

    def test_breaking_hyphen_footer_and_multiline_footer(self) -> None:
        msg = "fix: x\n\nBREAKING-CHANGE: first line\ncontinued\nRefs: #12"
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "first line")
        self.assertEqual(c.footers, (("BREAKING-CHANGE", "first line\ncontinued"), ("Refs", "#12")))

    def test_footer_without_body(self) -> None:
        c = parse_commit("fix: x\n\nRefs: #7")
        self.assertEqual(c.body, "")
        self.assertEqual(c.footers, (("Refs", "#7"),))

    def test_non_conventional_returns_none(self) -> None:
        self.assertIsNone(parse_commit("Update README"))
        self.assertIsNone(parse_commit("feat:missing space"))
        self.assertIsNone(parse_commit("feat: "))
        self.assertIsNone(parse_commit(""))
        self.assertIsNone(parse_commit("\n\n"))

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class TestParseBaseVersion(unittest.TestCase):
    def test_valid(self) -> None:
        self.assertEqual(parse_base_version("1.2.3"), (1, 2, 3))
        self.assertEqual(parse_base_version("v0.4.0"), (0, 4, 0))

    def test_invalid(self) -> None:
        for bad in ("1.2", "1.2.3-rc1", "a.b.c", "01.2.3", ""):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_base_version(bad)
        with self.assertRaises(TypeError):
            parse_base_version(None)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_patch_minor_major(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b", "fix!: c"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat: b\n\nBREAKING CHANGE: gone"]), "2.0.0")

    def test_scoped_commits_bump(self) -> None:
        self.assertEqual(next_version("2.0.0", ["feat(ui): button"]), "2.1.0")
        self.assertEqual(next_version("2.0.0", ["fix(ui): focus"]), "2.0.1")

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", []), "1.2.3")
        self.assertEqual(next_version("1.2.3", ["docs: x", "chore: y"]), "1.2.3")

    def test_non_conventional_commits_do_not_bump(self) -> None:
        self.assertEqual(next_version("1.2.3", ["Random message"]), "1.2.3")

    def test_zero_x_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.0", ["feat!: x"]), "0.5.0")
        self.assertEqual(next_version("0.4.0", ["fix: x\n\nBREAKING CHANGE: y"]), "0.5.0")

    def test_zero_x_feature_and_fix_bump_patch(self) -> None:
        self.assertEqual(next_version("0.4.0", ["feat: x"]), "0.4.1")
        self.assertEqual(next_version("0.4.0", ["fix: x"]), "0.4.1")
        self.assertEqual(next_version("0.4.0", ["feat: x", "feat: y", "fix: z"]), "0.4.1")

    def test_zero_x_breaking_wins_over_features(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: a", "fix!: b"]), "0.5.0")

    def test_v_prefix_accepted_output_plain(self) -> None:
        self.assertEqual(next_version("v1.0.0", ["fix: a"]), "1.0.1")

    def test_invalid_base_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.0", ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    def test_grouping_order(self) -> None:
        msgs = [
            "chore: bump deps",
            "fix: fix one",
            "feat(api): add x",
            "feat!: remove y",
            "Misc change",
            "fix(core): fix two",
        ]
        out = render_release_notes(msgs, version="2.0.0")
        expected = (
            "## 2.0.0\n\n"
            "### Breaking changes\n"
            "- remove y\n\n"
            "### Features\n"
            "- **api:** add x\n\n"
            "### Fixes\n"
            "- fix one\n"
            "- **core:** fix two\n\n"
            "### Other changes\n"
            "- chore: bump deps\n"
            "- Misc change\n"
        )
        self.assertEqual(out, expected)

    def test_deterministic(self) -> None:
        msgs = ["feat: a", "fix: b"]
        self.assertEqual(render_release_notes(msgs), render_release_notes(list(msgs)))

    def test_empty_sections_omitted(self) -> None:
        self.assertEqual(render_release_notes(["fix: a"]), "### Fixes\n- a\n")

    def test_empty_input(self) -> None:
        self.assertEqual(render_release_notes([]), "")
        self.assertEqual(render_release_notes([], version="1.0.0"), "## 1.0.0\n")
        self.assertEqual(render_release_notes(["", "  "]), "")

    def test_breaking_footer_listed_as_breaking(self) -> None:
        out = render_release_notes(["fix: a\n\nBREAKING CHANGE: b"])
        self.assertTrue(out.startswith("### Breaking changes\n- a\n"))


if __name__ == "__main__":
    unittest.main()
