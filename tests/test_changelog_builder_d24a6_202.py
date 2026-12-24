import unittest

from repo_ready.changelog_builder_d24a6_202 import (
    Commit,
    build_changelog,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, Commit(subject="handle empty input", type="fix"))
        self.assertTrue(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(cli): add --json flag\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "cli")
        self.assertEqual(commit.subject, "add --json flag")

    def test_type_is_normalized_to_lowercase(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Body paragraph.\n"
            "\n"
            "BREAKING CHANGE: the old format is no longer\n"
            "read at all.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "the old format is no longer read at all.")

    def test_breaking_change_hyphenated_footer(self) -> None:
        commit = parse_commit("fix: tighten parsing\n\nBREAKING-CHANGE: rejects tabs")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "rejects tabs")

    def test_lowercase_footer_is_not_breaking(self) -> None:
        commit = parse_commit("fix: tweak\n\nbreaking change: not a footer")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commit(self) -> None:
        for message in ("Update README", "feat:missing space", "feat(): empty scope", "WIP\n\nBREAKING CHANGE: x"):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message.splitlines()[0])

    def test_empty_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")


class TestNextVersion(unittest.TestCase):
    def bump(self, base: str, *messages: str) -> str:
        return next_version(base, [parse_commit(m) for m in messages])

    def test_post_1_0_bumps(self) -> None:
        self.assertEqual(self.bump("1.2.3", "fix: a"), "1.2.4")
        self.assertEqual(self.bump("1.2.3", "fix: a", "feat: b"), "1.3.0")
        self.assertEqual(self.bump("1.2.3", "feat: b", "fix!: c"), "2.0.0")
        self.assertEqual(self.bump("1.2.3", "chore: x\n\nBREAKING CHANGE: y"), "2.0.0")

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(self.bump("0.4.1", "fix: a"), "0.4.2")
        self.assertEqual(self.bump("0.4.1", "feat: b"), "0.5.0")
        self.assertEqual(self.bump("0.4.1", "feat!: c"), "0.5.0")
        self.assertEqual(self.bump("0.4.1", "fix: a\n\nBREAKING CHANGE: d"), "0.5.0")

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(self.bump("1.2.3", "docs: typo", "Merge branch 'main'"), "1.2.3")
        self.assertEqual(self.bump("0.1.0"), "0.1.0")

    def test_leading_v_is_accepted(self) -> None:
        self.assertEqual(self.bump("v2.0.0", "fix: a"), "2.0.1")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "1.2.3-rc.1", "01.2.3", "latest"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, [])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "chore(deps): bump lib",
        "fix(parser): handle tabs",
        "Update README",
        "feat(cli): add --json flag",
        "feat!: remove legacy mode\n\nBREAKING CHANGE: use --modern instead",
        "feat: add summary",
        "docs: clarify install",
        "fix: off-by-one",
    ]

    def test_grouped_and_ordered(self) -> None:
        version, notes = build_changelog("1.4.0", self.MESSAGES)
        self.assertEqual(version, "2.0.0")
        self.assertEqual(
            notes,
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- remove legacy mode\n"
            "  - use --modern instead\n"
            "\n"
            "### Features\n"
            "\n"
            "- add summary\n"
            "- **cli:** add --json flag\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- off-by-one\n"
            "- **parser:** handle tabs\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- **chore(deps):** bump lib\n"
            "- **docs:** clarify install\n",
        )

    def test_output_independent_of_input_order(self) -> None:
        forward = build_changelog("1.4.0", self.MESSAGES)
        backward = build_changelog("1.4.0", list(reversed(self.MESSAGES)))
        self.assertEqual(forward, backward)

    def test_empty_groups_omitted(self) -> None:
        notes = render_release_notes("0.1.1", [parse_commit("fix: a")])
        self.assertEqual(notes, "## 0.1.1\n\n### Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\nNo notable changes.\n")


if __name__ == "__main__":
    unittest.main()
