import unittest

from repo_ready.changelog_builder_d24e1_238 import (
    ConventionalCommit,
    build_release,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class ParseCommitTests(unittest.TestCase):
    def test_simple_header(self) -> None:
        self.assertEqual(
            parse_commit("fix: handle empty input"),
            ConventionalCommit(type="fix", scope=None, subject="handle empty input"),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support footers\n\nLonger body.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support footers")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.conventional)

    def test_type_is_normalized_to_lowercase(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 routes")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.breaking_notes, ())

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Explain the change.\n"
            "\n"
            "Reviewed-by: Alice\n"
            "BREAKING CHANGE: the `legacy` key is no longer read\n"
            "  and must be migrated.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_notes,
            ("the `legacy` key is no longer read and must be migrated.",),
        )

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: y changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("y changed",))

    def test_breaking_text_in_body_is_not_a_footer(self) -> None:
        commit = parse_commit("fix: x\n\nThis is not a BREAKING CHANGE: really")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commit(self) -> None:
        for message in ("Update README", "fix:missing space", "feat(): ", "WIP"):
            with self.subTest(message=message):
                commit = parse_commit(message + "\n\nBREAKING CHANGE: ignored")
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message.strip())

    def test_empty_scope_is_none(self) -> None:
        commit = parse_commit("chore(): tidy")
        self.assertTrue(commit.conventional)
        self.assertIsNone(commit.scope)


class NextVersionTests(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        cases = [
            (["fix: a"], "1.2.4", "patch"),
            (["docs: a", "chore: b"], "1.2.4", "patch"),
            (["fix: a", "feat(cli): b"], "1.3.0", "minor"),
            (["feat: a", "fix!: b"], "2.0.0", "major"),
            (["fix: a\n\nBREAKING CHANGE: gone"], "2.0.0", "major"),
            (["Merge branch 'main'"], "1.2.4", "patch"),
        ]
        for messages, expected, level in cases:
            with self.subTest(messages=messages):
                self.assertEqual(next_version("1.2.3", messages), expected)
                self.assertEqual(bump_level("1.2.3", messages), level)

    def test_pre_1_0_bumps(self) -> None:
        cases = [
            (["fix: a"], "0.4.1"),
            (["feat: a"], "0.4.1"),
            (["feat!: a"], "0.5.0"),
            (["fix: a\n\nBREAKING CHANGE: gone"], "0.5.0"),
        ]
        for messages, expected in cases:
            with self.subTest(messages=messages):
                self.assertEqual(next_version("0.4.0", messages), expected)

    def test_breaking_from_zero_zero(self) -> None:
        self.assertEqual(next_version("0.0.3", ["feat!: x"]), "0.1.0")

    def test_no_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("v1.0.0", []), "1.0.0")
        self.assertEqual(next_version("1.0.0", ["", "  \n"]), "1.0.0")
        self.assertIsNone(bump_level("1.0.0", []))

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, ["fix: a"])


class RenderReleaseNotesTests(unittest.TestCase):
    MESSAGES = [
        "chore(deps): bump tooling",
        "fix(parser): accept tabs",
        "feat: add --json flag",
        "Update README",
        "feat(api)!: rename endpoints\n\nBREAKING CHANGE: /v1 paths removed",
        "fix: off-by-one",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** rename endpoints\n"
            "  - /v1 paths removed\n"
            "\n"
            "### Features\n"
            "\n"
            "- add --json flag\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **parser:** accept tabs\n"
            "- off-by-one\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- chore: **deps:** bump tooling\n"
            "- Update README\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.MESSAGES), expected)

    def test_deterministic(self) -> None:
        first = render_release_notes("1.0.0", self.MESSAGES)
        self.assertEqual(render_release_notes("1.0.0", list(self.MESSAGES)), first)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_changes(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")

    def test_build_release(self) -> None:
        version, notes = build_release("0.9.0", iter(["feat: a", "fix: b"]))
        self.assertEqual(version, "0.9.1")
        self.assertTrue(notes.startswith("## 0.9.1\n\n### Features\n\n- a\n"))


if __name__ == "__main__":
    unittest.main()
