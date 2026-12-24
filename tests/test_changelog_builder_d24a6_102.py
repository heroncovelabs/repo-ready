import unittest

from repo_ready.changelog_builder_d24a6_102 import (
    ConventionalCommit,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_header(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, ConventionalCommit("fix", None, "handle empty input"))
        self.assertTrue(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("Feat(parser): support nested scopes\n\nSome body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support nested scopes")

    def test_breaking_bang(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_note)
        self.assertEqual(commit.scope, "api")

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n\n"
            "Body paragraph.\n\n"
            "Reviewed-by: Alex\n"
            "BREAKING CHANGE: config files must be TOML\n"
            "and live in the project root.\n"
            "Refs: #12\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_note, "config files must be TOML and live in the project root."
        )

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "removed flag")

    def test_footer_in_header_line_is_ignored(self) -> None:
        commit = parse_commit("docs: explain BREAKING CHANGE: footers")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        messages = (
            "Update README",
            "feat:missing space",
            "fix(): ",
            "WIP\n\nBREAKING CHANGE: x",
        )
        for message in messages:
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message.splitlines()[0].strip())

    def test_empty_scope_is_none(self) -> None:
        self.assertIsNone(parse_commit("chore(): tidy").scope)

    def test_empty_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b", "fix!: c"]), "2.0.0")
        self.assertEqual(
            next_version("v1.2.3", ["chore: x\n\nBREAKING CHANGE: y"]), "2.0.0"
        )

    def test_no_releasable_changes(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: x", "Merge branch main"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["feat!: a"]), "0.5.0")
        self.assertEqual(next_version("0.0.1", ["fix: a\n\nBREAKING CHANGE: b"]), "0.1.0")

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("2.0.0", [parse_commit("feat: x")]), "2.1.0")

    def test_invalid_base(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore(deps): bump lib",
        "fix: off-by-one",
        "feat(cli): add --json",
        "Update README",
        "feat: add plugin hooks",
        "fix(parser)!: reject tabs",
        "refactor: rename\n\nBREAKING CHANGE: Config.load is now Config.read",
    ]

    def test_grouped_sections(self) -> None:
        expected = (
            "## 2.0.0\n\n"
            "### Breaking Changes\n\n"
            "- **parser:** reject tabs\n"
            "- rename\n"
            "  Config.load is now Config.read\n\n"
            "### Features\n\n"
            "- add plugin hooks\n"
            "- **cli:** add --json\n\n"
            "### Bug Fixes\n\n"
            "- off-by-one\n\n"
            "### Other Changes\n\n"
            "- Update README\n"
            "- **chore(deps):** bump lib\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.COMMITS), expected)

    def test_deterministic_regardless_of_order(self) -> None:
        self.assertEqual(
            render_release_notes("2.0.0", self.COMMITS),
            render_release_notes("2.0.0", list(reversed(self.COMMITS))),
        )

    def test_omits_empty_sections(self) -> None:
        self.assertEqual(
            render_release_notes("0.1.1", ["fix(io): close files"]),
            "## 0.1.1\n\n### Bug Fixes\n\n- **io:** close files\n",
        )

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
