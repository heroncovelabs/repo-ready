import unittest

from repo_ready.changelog_builder_d25o1_200 import (
    bump_level,
    next_version,
    parse_base_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_feature(self) -> None:
        c = parse_commit("feat: add login")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "feat")
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "add login")
        self.assertFalse(c.breaking)
        self.assertIsNone(c.breaking_note)

    def test_scope_and_type_is_lowercased(self) -> None:
        c = parse_commit("Fix(api): handle null")
        self.assertEqual(c.type, "fix")
        self.assertEqual(c.scope, "api")
        self.assertEqual(c.subject, "handle null")

    def test_bang_marks_breaking(self) -> None:
        c = parse_commit("feat(core)!: drop python 3.8")
        self.assertTrue(c.breaking)
        self.assertIsNone(c.breaking_note)
        self.assertEqual(c.scope, "core")

    def test_breaking_change_footer(self) -> None:
        msg = "fix: change output\n\nSome body.\n\nBREAKING CHANGE: output is now JSON"
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_note, "output is now JSON")
        self.assertEqual(c.body, "Some body.\n\nBREAKING CHANGE: output is now JSON")

    def test_breaking_hyphen_footer(self) -> None:
        c = parse_commit("feat: x\n\nBREAKING-CHANGE: renamed flag")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_note, "renamed flag")

    def test_non_conventional_message(self) -> None:
        c = parse_commit("Update the readme\n\nmore text")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "Update the readme")
        self.assertFalse(c.breaking)

    def test_missing_space_after_colon_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space").conventional)

    def test_empty_scope_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat(): x").conventional)

    def test_breaking_footer_on_non_conventional_is_not_breaking(self) -> None:
        c = parse_commit("misc change\n\nBREAKING CHANGE: nope")
        self.assertFalse(c.conventional)
        self.assertFalse(c.breaking)

    def test_crlf_is_normalised(self) -> None:
        c = parse_commit("fix: a\r\n\r\nBREAKING CHANGE: b")
        self.assertEqual(c.subject, "a")
        self.assertEqual(c.breaking_note, "b")

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]
        for empty in ("", "   \n  "):
            with self.subTest(empty=empty), self.assertRaises(ValueError):
                parse_commit(empty)

    def test_to_dict(self) -> None:
        d = parse_commit("feat(a): b").to_dict()
        self.assertEqual(d["type"], "feat")
        self.assertEqual(d["scope"], "a")
        self.assertEqual(d["subject"], "b")


class TestParseBaseVersion(unittest.TestCase):
    def test_valid(self) -> None:
        self.assertEqual(parse_base_version("1.2.3"), (1, 2, 3))
        self.assertEqual(parse_base_version("v0.4.0"), (0, 4, 0))

    def test_invalid(self) -> None:
        for bad in ("1.2", "1.2.3-rc.1", "01.0.0", "a.b.c", ""):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_base_version(bad)
        with self.assertRaises(TypeError):
            parse_base_version(1)  # type: ignore[arg-type]


class TestBumpLevel(unittest.TestCase):
    def test_levels(self) -> None:
        self.assertEqual(bump_level(["fix: a"]), "patch")
        self.assertEqual(bump_level(["fix: a", "feat: b"]), "minor")
        self.assertEqual(bump_level(["feat: b", "feat!: c"]), "major")
        self.assertEqual(bump_level(["fix: a\n\nBREAKING CHANGE: x"]), "major")

    def test_no_releasable_commits(self) -> None:
        self.assertIsNone(bump_level([]))
        self.assertIsNone(bump_level(["docs: readme", "chore: deps", "random text"]))


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat(x): b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: a", "fix: b"]), "2.0.0")
        self.assertEqual(next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: no"]), "2.0.0")

    def test_no_release_returns_base(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: x", "oops"]), "1.2.3")
        self.assertEqual(next_version("v1.2.3", []), "1.2.3")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat!: drop api"]), "0.3.0")
        self.assertEqual(next_version("0.2.3", ["fix: a\n\nBREAKING CHANGE: x"]), "0.3.0")

    def test_pre_1_0_feat_and_fix_bump_patch(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat: new"]), "0.2.4")
        self.assertEqual(next_version("0.2.3", ["fix: a"]), "0.2.4")
        self.assertEqual(next_version("0.2.3", ["feat: n", "feat!: b"]), "0.3.0")

    def test_pre_1_0_no_release(self) -> None:
        self.assertEqual(next_version("0.0.1", ["chore: x"]), "0.0.1")

    def test_invalid_base(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", ["fix: a"])

    def test_commits_must_be_iterable_not_string(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", "fix: a")  # type: ignore[arg-type]


class TestRenderReleaseNotes(unittest.TestCase):
    def test_grouping_and_order(self) -> None:
        commits = [
            "fix: first fix",
            "docs: readme",
            "feat(api): new endpoint",
            "feat!: remove v1",
            "fix(core): crash",
            "nonsense message",
        ]
        expected = (
            "## 2.0.0\n\n"
            "### Breaking changes\n\n"
            "- remove v1\n\n"
            "### Features\n\n"
            "- **api**: new endpoint\n\n"
            "### Fixes\n\n"
            "- first fix\n"
            "- **core**: crash\n\n"
            "### Other changes\n\n"
            "- readme\n"
            "- nonsense message\n"
        )
        self.assertEqual(render_release_notes("2.0.0", commits), expected)

    def test_breaking_note_is_listed(self) -> None:
        text = render_release_notes("1.0.0", ["fix: x\n\nBREAKING CHANGE: gone"])
        self.assertIn("### Breaking changes\n\n- x\n  - Note: gone\n", text)
        self.assertNotIn("### Fixes", text)

    def test_empty_commit_list(self) -> None:
        self.assertEqual(render_release_notes("0.1.0", []), "## 0.1.0\n\nNo notable changes.\n")

    def test_only_other_changes(self) -> None:
        text = render_release_notes("1.0.1", ["chore: bump"])
        self.assertEqual(text, "## 1.0.1\n\n### Other changes\n\n- bump\n")

    def test_deterministic(self) -> None:
        commits = ["feat: a", "fix: b"]
        self.assertEqual(
            render_release_notes("1.0.0", commits),
            render_release_notes("1.0.0", commits),
        )

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("1.0", [])
        with self.assertRaises(ValueError):
            render_release_notes("1.0.0", [""])
        with self.assertRaises(TypeError):
            render_release_notes("1.0.0", "fix: a")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
