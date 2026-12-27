import unittest

from repo_ready.changelog_builder_d27o10c_046 import (
    Commit,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_header(self) -> None:
        commit = parse_commit("feat: add login")
        self.assertEqual(commit, Commit(subject="add login", type="feat"))
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("fix(parser): handle empty input")
        self.assertEqual(commit.type, "fix")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat(ui): dark mode").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Reworks loading.\n"
            "\n"
            "BREAKING CHANGE: config files must be YAML\n"
            "and live under .repo/.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description,
            "config files must be YAML and live under .repo/.",
        )

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "removed flag")

    def test_footer_text_in_body_prose_is_not_breaking(self) -> None:
        commit = parse_commit("fix: x\n\nMentions a BREAKING CHANGE: inline")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "feat add thing",
            "feat:missing space",
            "(scope): no type",
            "feat: ",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertIsNone(commit.type)
                self.assertFalse(commit.conventional)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message.strip())

    def test_non_conventional_uses_first_line(self) -> None:
        commit = parse_commit("Merge branch 'main'\n\nBREAKING CHANGE: ignored")
        self.assertEqual(commit, Commit(subject="Merge branch 'main'"))

    def test_empty_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b", "fix!: c"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        commits = ["docs: a", "chore: b\n\nBREAKING CHANGE: node 20 required"]
        self.assertEqual(next_version("1.9.9", commits), "2.0.0")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat(api)!: rename"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0"
        )

    def test_pre_1_0_feature_and_fix_bump_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["feat: a", "fix: b"]), "0.0.2")

    def test_no_releasable_commits_keeps_version(self) -> None:
        commits = ["docs: a", "chore(ci): b", "Random message"]
        self.assertEqual(next_version("1.2.3", commits), "1.2.3")
        self.assertEqual(next_version("0.4.0", []), "0.4.0")

    def test_v_prefix_is_preserved(self) -> None:
        self.assertEqual(next_version("v1.0.0", ["feat: a"]), "v1.1.0")

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("1.0.0", [parse_commit("fix: a")]), "1.0.1")

    def test_invalid_base_rejected(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "Update README",
        "fix(cli): exit code on error",
        "chore(deps): bump pytest",
        "feat: add export",
        "feat(api)!: remove v1",
        "fix: crash\n\nBREAKING CHANGE: config key renamed",
        "feat(ui): dark mode",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0\n"
            "\n"
            "### ⚠ BREAKING CHANGES\n"
            "\n"
            "- **api:** remove v1\n"
            "- crash\n"
            "  - config key renamed\n"
            "\n"
            "### Features\n"
            "\n"
            "- add export\n"
            "- **ui:** dark mode\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- **deps:** bump pytest (chore)\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.COMMITS), expected)

    def test_deterministic(self) -> None:
        first = render_release_notes("2.0.0", self.COMMITS)
        second = render_release_notes("2.0.0", list(self.COMMITS))
        self.assertEqual(first, second)

    def test_empty_groups_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []), "## 1.0.0\n\nNo changes.\n"
        )


if __name__ == "__main__":
    unittest.main()
