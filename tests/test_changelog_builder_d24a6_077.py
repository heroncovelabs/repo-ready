import unittest

from repo_ready.changelog_builder_d24a6_077 import (
    Commit,
    build_release,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, Commit(subject="handle empty input", type="fix"))
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support scopes\n\nLonger body.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support scopes")
        self.assertFalse(commit.breaking)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Body text.\n"
            "\n"
            "BREAKING CHANGE: the `cfg` key was renamed\n"
            "  to `config`.\n"
            "Reviewed-by: Alice\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description, "the `cfg` key was renamed to `config`."
        )

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "removed flag")

    def test_lowercase_footer_is_not_breaking(self) -> None:
        commit = parse_commit("fix: x\n\nbreaking change: not a footer")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commit(self) -> None:
        for message in ("Update README", "feat:missing space", "(scope): no type"):
            with self.subTest(message=message):
                commit = parse_commit(message + "\n\nBREAKING CHANGE: ignored")
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message)

    def test_type_is_normalised_to_lowercase(self) -> None:
        self.assertEqual(parse_commit("FEAT: shout").type, "feat")

    def test_empty_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")


class TestNextVersion(unittest.TestCase):
    def commits(self, *messages: str) -> list[Commit]:
        return [parse_commit(message) for message in messages]

    def test_bump_level(self) -> None:
        self.assertIsNone(bump_level(self.commits("chore: deps", "Merge branch")))
        self.assertEqual(bump_level(self.commits("fix: a", "docs: b")), "patch")
        self.assertEqual(bump_level(self.commits("fix: a", "feat: b")), "minor")
        self.assertEqual(
            bump_level(self.commits("feat: a", "fix: b\n\nBREAKING CHANGE: c")),
            "major",
        )

    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", self.commits("fix: a")), "1.2.4")
        self.assertEqual(next_version("1.2.3", self.commits("feat: a")), "1.3.0")
        self.assertEqual(next_version("1.2.3", self.commits("feat!: a")), "2.0.0")

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", self.commits("fix: a")), "0.4.3")
        self.assertEqual(next_version("0.4.2", self.commits("feat: a")), "0.4.3")
        self.assertEqual(next_version("0.4.2", self.commits("feat!: a")), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", self.commits("fix: a\n\nBREAKING CHANGE: b")),
            "0.5.0",
        )

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", self.commits("docs: a")), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_v_prefix_accepted(self) -> None:
        self.assertEqual(next_version("v1.0.0", self.commits("fix: a")), "1.0.1")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, [])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "Update README",
        "fix(cli): exit code on error",
        "feat: add JSON output",
        "docs(readme): fix typo",
        "feat(api)!: remove legacy endpoint",
        "fix: crash on empty file\n\nBREAKING CHANGE: empty files now raise",
        "feat(cli): add --quiet flag",
    ]

    def test_grouped_and_ordered(self) -> None:
        version, notes = build_release("1.4.0", self.MESSAGES, date="2026-12-24")
        self.assertEqual(version, "2.0.0")
        self.assertEqual(
            notes,
            "## 2.0.0 (2026-12-24)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** remove legacy endpoint\n"
            "- crash on empty file (empty files now raise)\n"
            "\n"
            "### Features\n"
            "\n"
            "- **cli:** add --quiet flag\n"
            "- add JSON output\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- docs(readme): fix typo\n",
        )

    def test_deterministic_regardless_of_commit_order(self) -> None:
        _, forward = build_release("1.4.0", self.MESSAGES)
        _, backward = build_release("1.4.0", list(reversed(self.MESSAGES)))
        self.assertEqual(forward, backward)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("0.1.1", [parse_commit("fix: a")])
        self.assertEqual(notes, "## 0.1.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\nNo changes.\n")


if __name__ == "__main__":
    unittest.main()
