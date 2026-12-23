import unittest
from dataclasses import FrozenInstanceError

from repo_ready.changelog_builder_m23_b02 import (
    ConventionalCommit,
    build_release,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


def commits(*messages: str) -> list[ConventionalCommit]:
    return [parse_commit(message) for message in messages]


class TestParseCommit(unittest.TestCase):
    def test_simple_commit(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, ConventionalCommit(subject="handle empty input", type="fix"))
        self.assertTrue(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")

    def test_type_is_lowercased_and_empty_scope_dropped(self) -> None:
        commit = parse_commit("Feat(): add thing")
        self.assertEqual(commit.type, "feat")
        self.assertIsNone(commit.scope)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        commit = parse_commit(
            "feat: new config format\n\n"
            "Explain the change.\n\n"
            "BREAKING CHANGE: the `paths` key\n"
            "is now a list.\n"
            "Refs: #12"
        )
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "the `paths` key is now a list.")

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "removed flag")

    def test_lowercase_footer_is_not_breaking(self) -> None:
        commit = parse_commit("fix: tweak\n\nbreaking change: not a footer")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in ("Merge branch 'main'", "feat:missing space", "fix(x: oops", "", "  \n"):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertFalse(commit.breaking)
        self.assertEqual(parse_commit("Update README\n\nbody").subject, "Update README")

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        commit = parse_commit("Big rewrite\n\nBREAKING CHANGE: everything")
        self.assertFalse(commit.breaking)

    def test_commit_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            parse_commit("fix: a").subject = "b"  # type: ignore[misc]


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        cases = [
            (("fix: a",), "1.2.4"),
            (("fix: a", "feat: b"), "1.3.0"),
            (("feat: b", "fix!: c"), "2.0.0"),
            (("fix: a\n\nBREAKING CHANGE: gone",), "2.0.0"),
            (("docs: readme", "chore(deps): bump", "Merge pull request #1"), "1.2.3"),
            ((), "1.2.3"),
        ]
        for messages, expected in cases:
            with self.subTest(messages=messages):
                self.assertEqual(next_version("1.2.3", commits(*messages)), expected)

    def test_pre_1_0_bumps(self) -> None:
        cases = [
            (("fix: a",), "0.4.2"),
            (("feat: b",), "0.4.2"),
            (("feat!: b",), "0.5.0"),
            (("feat: b\n\nBREAKING CHANGE: x",), "0.5.0"),
            (("chore: c",), "0.4.1"),
        ]
        for messages, expected in cases:
            with self.subTest(messages=messages):
                self.assertEqual(next_version("0.4.1", commits(*messages)), expected)

    def test_zero_zero_breaking_goes_to_minor(self) -> None:
        self.assertEqual(next_version("0.0.3", commits("feat!: x")), "0.1.0")

    def test_v_prefix_accepted(self) -> None:
        self.assertEqual(next_version("v1.0.0", commits("feat: x")), "1.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, [])

    def test_bump_level(self) -> None:
        self.assertIsNone(bump_level(commits("docs: x", "WIP")))
        self.assertEqual(bump_level(commits("fix: x")), "patch")
        self.assertEqual(bump_level(commits("feat: x", "fix: y")), "minor")
        self.assertEqual(bump_level(commits("fix: y", "chore!: z")), "major")


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = (
        "fix(cli): exit code on error",
        "Merge branch 'feature'",
        "feat(api)!: remove legacy route\n\nBREAKING CHANGE: /v1 is gone",
        "docs(readme): typo",
        "feat: add export",
        "fix: crash on empty file",
    )

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("2.0.0", commits(*self.MESSAGES))
        self.assertEqual(
            notes,
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** /v1 is gone\n"
            "\n"
            "### Features\n"
            "\n"
            "- **api:** remove legacy route\n"
            "- add export\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "- crash on empty file\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- **docs(readme):** typo\n"
            "- Merge branch 'feature'\n",
        )

    def test_deterministic_regardless_of_input_order(self) -> None:
        forward = render_release_notes("1.0.0", commits(*self.MESSAGES))
        backward = render_release_notes("1.0.0", commits(*reversed(self.MESSAGES)))
        self.assertEqual(forward, backward)

    def test_breaking_without_footer_uses_subject(self) -> None:
        notes = render_release_notes("1.0.0", commits("refactor!: rename module"))
        self.assertIn("### Breaking Changes\n\n- rename module\n", notes)
        self.assertIn("### Other Changes\n\n- **refactor:** rename module\n", notes)

    def test_empty_groups_omitted(self) -> None:
        notes = render_release_notes("0.1.1", commits("fix: a"))
        self.assertEqual(notes, "## 0.1.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\nNo changes.\n")


class TestBuildRelease(unittest.TestCase):
    def test_build_release_pre_1_0(self) -> None:
        release = build_release("0.3.0", ["feat(core): add hooks", "chore: tidy"])
        self.assertEqual(release.version, "0.3.1")
        self.assertTrue(release.notes.startswith("## 0.3.1\n\n### Features\n"))
        self.assertIn("- **chore:** tidy", release.notes)


if __name__ == "__main__":
    unittest.main()
