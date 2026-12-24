import unittest
from dataclasses import FrozenInstanceError

from repo_ready.changelog_builder_d24a6_050 import (
    ConventionalCommit,
    build_release_notes,
    next_version,
    parse_commit,
    render_release_notes,
)


class ParseCommitTests(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(
            commit,
            ConventionalCommit(
                type="fix",
                scope=None,
                subject="handle empty input",
                breaking=False,
                breaking_description=None,
                conventional=True,
            ),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: add thing").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Rewrites the loader.\n"
            "\n"
            "BREAKING CHANGE: the `paths` key is now required\n"
            "and must be a list.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description,
            "the `paths` key is now required and must be a list.",
        )

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: y changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "y changed")

    def test_footer_token_must_be_uppercase(self) -> None:
        commit = parse_commit("fix: x\n\nbreaking change: not a footer")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commit(self) -> None:
        for message in ("Update README", "fix:missing space", "feat(): ", ""):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertEqual(commit.type, "")
                self.assertFalse(commit.breaking)
        self.assertEqual(parse_commit("Merge branch 'x'\n\nbody").subject, "Merge branch 'x'")

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        commit = parse_commit("Update things\n\nBREAKING CHANGE: nope")
        self.assertFalse(commit.breaking)

    def test_commit_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            parse_commit("fix: a").type = "feat"  # type: ignore[misc]


class NextVersionTests(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: b", "fix: a"]), "2.0.0")
        self.assertEqual(next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: c"]), "2.0.0")

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.1", ["fix: a"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["feat: a"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["feat(core)!: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.1", ["chore: a\n\nBREAKING CHANGE: b"]), "0.5.0")

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "chore: b", "Random"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_accepts_v_prefix_and_parsed_commits(self) -> None:
        self.assertEqual(next_version("v1.0.0", [parse_commit("feat: a")]), "1.1.0")

    def test_invalid_base_version(self) -> None:
        for bad in ("1.2", "1.2.3-rc.1", "01.2.3", "abc"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_version(bad, ["fix: a"])


class RenderReleaseNotesTests(unittest.TestCase):
    COMMITS = [
        "chore(deps): bump lib",
        "fix(cli): exit code on error",
        "Update README",
        "feat(api)!: remove legacy auth\n\nBREAKING CHANGE: tokens are required",
        "feat: add export",
        "fix: typo in message",
        "feat(cli): add --json flag",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0 (2026-12-24)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** remove legacy auth\n"
            "  - tokens are required\n"
            "\n"
            "### Features\n"
            "\n"
            "- add export\n"
            "- **cli:** add --json flag\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- typo in message\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- **chore(deps):** bump lib\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.COMMITS, date="2026-12-24"), expected)

    def test_output_independent_of_input_order(self) -> None:
        forward = render_release_notes("1.0.0", self.COMMITS)
        backward = render_release_notes("1.0.0", list(reversed(self.COMMITS)))
        self.assertEqual(forward, backward)

    def test_empty_groups_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No notable changes._\n")

    def test_build_release_notes_uses_next_version(self) -> None:
        notes = build_release_notes("0.9.0", ["feat: a", "fix: b"])
        self.assertTrue(notes.startswith("## 0.9.1\n"))
        self.assertIn("### Features\n\n- a\n", notes)


if __name__ == "__main__":
    unittest.main()
