import unittest

from repo_ready.changelog_builder_d27n2_082 import (
    Commit,
    next_version,
    parse_commit,
    parse_commits,
    render_release_notes,
    required_bump,
)


class TestParseCommit(unittest.TestCase):
    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(cli): add --json flag")
        self.assertEqual(commit, Commit(type="feat", scope="cli", subject="add --json flag"))

    def test_unscoped_type_is_lower_cased(self) -> None:
        commit = parse_commit("FIX: handle empty lockfile")
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)
        self.assertFalse(commit.breaking)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop legacy endpoint")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Rewrites the loader.\n"
            "\n"
            "BREAKING CHANGE: the `paths` key is now\n"
            "a list of globs\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "the `paths` key is now a list of globs")

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: tighten parsing\n\nBREAKING-CHANGE: rejects tabs")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "rejects tabs")

    def test_breaking_word_in_body_is_not_a_footer(self) -> None:
        commit = parse_commit("fix: typo\n\nThis is not a BREAKING CHANGE: really")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commit(self) -> None:
        for message in ("Merge branch 'main'", "feat:missing space", "fix(): empty scope", ""):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertEqual(commit.type, "")
                self.assertEqual(commit.subject, message)

    def test_parse_commits_skips_blank_messages(self) -> None:
        commits = parse_commits(["feat: a", "  ", "fix: b"])
        self.assertEqual([c.subject for c in commits], ["a", "b"])


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        cases = {
            "fix: a": "1.2.4",
            "feat: a": "1.3.0",
            "feat!: a": "2.0.0",
            "chore: a\n\nBREAKING CHANGE: b": "2.0.0",
        }
        for message, expected in cases.items():
            with self.subTest(message=message):
                self.assertEqual(next_version("1.2.3", [parse_commit(message)]), expected)

    def test_highest_bump_wins(self) -> None:
        commits = parse_commits(["fix: a", "feat: b", "docs: c"])
        self.assertEqual(next_version("1.2.3", commits), "1.3.0")

    def test_pre_1_0_bumps(self) -> None:
        cases = {
            "fix: a": "0.4.2",
            "feat: a": "0.4.2",
            "feat(api)!: a": "0.5.0",
            "fix: a\n\nBREAKING CHANGE: b": "0.5.0",
        }
        for message, expected in cases.items():
            with self.subTest(message=message):
                self.assertEqual(next_version("0.4.1", [parse_commit(message)]), expected)

    def test_required_bump_levels(self) -> None:
        commits = parse_commits(["feat: a", "fix!: b"])
        self.assertEqual(required_bump(commits), "major")
        self.assertEqual(required_bump(commits, pre_1_0=True), "minor")
        self.assertEqual(required_bump(parse_commits(["docs: a"])), "none")

    def test_no_release_commits_keep_version(self) -> None:
        commits = parse_commits(["docs: a", "Merge branch 'x'"])
        self.assertEqual(next_version("v1.2.3", commits), "v1.2.3")

    def test_v_prefix_preserved(self) -> None:
        self.assertEqual(next_version("v0.9.9", [parse_commit("feat!: a")]), "v0.10.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, [])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "fix: handle empty lockfile",
        "Update README",
        "feat(cli): add --json flag",
        "refactor(api)!: drop legacy endpoint",
        "feat: support workspaces\n\nBREAKING CHANGE: config moved to pyproject",
        "chore: bump tooling",
        "feat(api): add pagination",
    ]

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("1.0.0", parse_commits(self.MESSAGES), date="2026-12-27")
        expected = (
            "## 1.0.0 (2026-12-27)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- support workspaces\n"
            "  - config moved to pyproject\n"
            "- **api:** drop legacy endpoint\n"
            "\n"
            "### Features\n"
            "\n"
            "- **api:** add pagination\n"
            "- **cli:** add --json flag\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- handle empty lockfile\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- bump tooling\n"
            "- Update README\n"
        )
        self.assertEqual(notes, expected)

    def test_deterministic_regardless_of_input_order(self) -> None:
        forward = render_release_notes("1.0.0", parse_commits(self.MESSAGES))
        backward = render_release_notes("1.0.0", parse_commits(reversed(self.MESSAGES)))
        self.assertEqual(forward, backward)

    def test_empty_groups_omitted(self) -> None:
        notes = render_release_notes("0.1.1", parse_commits(["fix: a"]))
        self.assertEqual(notes, "## 0.1.1\n\n### Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("0.1.0", []), "## 0.1.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
