import unittest
from dataclasses import FrozenInstanceError

from repo_ready.changelog_builder_m23_c02 import (
    ConventionalCommit,
    next_version,
    parse_commit,
    render_release_notes,
)


class ParseCommitTest(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)
        self.assertIsNone(commit.breaking_description)
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("Feat(api): add pagination")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.subject, "add pagination")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(core)!: drop python 3.8")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "core")
        self.assertEqual(commit.breaking_description, "drop python 3.8")

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Rewrites the loader from scratch.\n"
            "\n"
            "Refs #42\n"
            "BREAKING CHANGE: the `paths` key is now required\n"
            "  for every profile\n"
            "Reviewed-by: Sam"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.body, "Rewrites the loader from scratch.")
        self.assertEqual(
            commit.footers,
            (
                ("Refs", "42"),
                ("BREAKING CHANGE", "the `paths` key is now required\nfor every profile"),
                ("Reviewed-by", "Sam"),
            ),
        )
        self.assertEqual(
            commit.breaking_description,
            "the `paths` key is now required\nfor every profile",
        )

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output order changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "output order changed")

    def test_lowercase_breaking_footer_is_not_breaking(self) -> None:
        commit = parse_commit("fix: tweak\n\nbreaking change: nope")
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.body, "breaking change: nope")

    def test_body_without_footers(self) -> None:
        commit = parse_commit("docs: explain setup\n\nFirst paragraph.\n\nSecond one.")
        self.assertEqual(commit.body, "First paragraph.\n\nSecond one.")
        self.assertEqual(commit.footers, ())

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Merge branch 'main' into feature",
            "Update README",
            "feat:missing space",
            "feat(): empty scope",
            "feat: ",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message + "\n\nsome body")
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message.strip())

    def test_empty_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")

    def test_result_is_frozen(self) -> None:
        commit = parse_commit("fix: x")
        with self.assertRaises(FrozenInstanceError):
            commit.type = "feat"  # type: ignore[misc]


class NextVersionTest(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: b", "fix: a"]), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", ["chore: x\n\nBREAKING CHANGE: removed y"]), "2.0.0"
        )

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.1", ["fix: a"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["feat(cli): b"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["feat!: b"]), "0.5.0")
        self.assertEqual(
            next_version("0.0.3", ["fix: x\n\nBREAKING CHANGE: removed y"]), "0.1.0"
        )

    def test_no_release_worthy_commits(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "Update README"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_accepts_parsed_commits(self) -> None:
        commits = [parse_commit("feat: a"), "fix: b"]
        self.assertEqual(next_version("2.0.0", commits), "2.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1", ""):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])


class RenderReleaseNotesTest(unittest.TestCase):
    COMMITS = [
        "chore(deps): bump lodash",
        "fix(parser): handle tabs",
        "Update README",
        "feat: export json",
        "feat(api)!: remove v1 endpoints",
        "fix: off-by-one in pager\n\nBREAKING CHANGE: page numbers start at 1",
        "feat(cli): add --quiet",
    ]

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("2.0.0", self.COMMITS, date="2026-12-24")
        self.assertEqual(
            notes,
            "## 2.0.0 (2026-12-24)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** remove v1 endpoints\n"
            "- page numbers start at 1\n"
            "\n"
            "### Features\n"
            "\n"
            "- **cli:** add --quiet\n"
            "- export json\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **parser:** handle tabs\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- **chore(deps):** bump lodash\n"
            "- Update README\n",
        )

    def test_deterministic_regardless_of_input_order(self) -> None:
        expected = render_release_notes("2.0.0", self.COMMITS)
        self.assertEqual(render_release_notes("2.0.0", self.COMMITS[::-1]), expected)
        parsed = [parse_commit(message) for message in self.COMMITS]
        self.assertEqual(render_release_notes("2.0.0", parsed), expected)

    def test_empty_groups_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a", "fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\nNo changes.\n")

    def test_multiline_breaking_description_is_joined(self) -> None:
        commit = ConventionalCommit(
            type="feat",
            scope=None,
            subject="x",
            breaking=True,
            breaking_description="line one\nline two",
        )
        notes = render_release_notes("1.0.0", [commit])
        self.assertIn("- line one line two\n", notes)


if __name__ == "__main__":
    unittest.main()
