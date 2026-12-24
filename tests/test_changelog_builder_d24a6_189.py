import unittest

from repo_ready.changelog_builder_d24a6_189 import (
    ConventionalCommit,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat(api): add endpoint").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(core)!: drop python 3.8")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "core")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Rewrites the loader.\n"
            "\n"
            "BREAKING CHANGE: the `path` option was removed\n"
            "  in favour of `paths`.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description,
            "the `path` option was removed in favour of `paths`.",
        )
        self.assertIn("Rewrites the loader.", commit.body)

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output format changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "output format changed")

    def test_crlf_message(self) -> None:
        commit = parse_commit("fix(io): flush\r\n\r\nBREAKING CHANGE: sync writes\r\n")
        self.assertEqual(commit.scope, "io")
        self.assertEqual(commit.breaking_description, "sync writes")

    def test_non_conventional_commit(self) -> None:
        for message in ("Update README", "feat:no space", "fix(): empty scope", "feat: "):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertEqual(commit.subject, message.strip())
                self.assertFalse(commit.breaking)

    def test_breaking_footer_ignored_for_non_conventional(self) -> None:
        commit = parse_commit("Merge branch main\n\nBREAKING CHANGE: nope")
        self.assertFalse(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_blank_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertEqual(bump_level(["fix: a"]), "patch")
        self.assertEqual(bump_level(["fix: a", "feat: b"]), "minor")
        self.assertEqual(bump_level(["feat: b", "chore!: c"]), "major")
        self.assertIsNone(bump_level(["docs: a", "Update README"]))

    def test_stable_versions(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["feat: a", "fix: b"]), "1.3.0")
        self.assertEqual(next_version("v1.2.3", ["feat: a\n\nBREAKING CHANGE: x"]), "2.0.0")

    def test_no_releasable_commits_keeps_base(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: typo", "Update README"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: new api"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: x\n\nBREAKING CHANGE: y"]), "0.5.0")

    def test_pre_1_0_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["fix: a"]), "0.0.2")

    def test_accepts_parsed_commits(self) -> None:
        commit = ConventionalCommit(type="feat", scope=None, subject="a")
        self.assertEqual(next_version("2.0.0", [commit]), "2.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "1.2.3-rc.1", "01.2.3", "latest"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore(deps): bump lodash",
        "fix(cli): exit code on failure",
        "Update README",
        "feat(api): add pagination",
        "feat: dark mode",
        "feat(config)!: rename settings file",
        "fix: crash on start\n\nBREAKING CHANGE: requires config v2",
        "fix(api): null handling",
    ]

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("1.0.0", self.COMMITS, date="2026-01-31")
        expected = (
            "## 1.0.0 (2026-01-31)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- requires config v2\n"
            "- **config:** rename settings file\n"
            "\n"
            "### Features\n"
            "\n"
            "- dark mode\n"
            "- **api:** add pagination\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- **api:** null handling\n"
            "- **cli:** exit code on failure\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- **chore(deps):** bump lodash\n"
        )
        self.assertEqual(notes, expected)

    def test_deterministic_regardless_of_input_order(self) -> None:
        forward = render_release_notes("1.0.0", self.COMMITS)
        backward = render_release_notes("1.0.0", list(reversed(self.COMMITS)))
        self.assertEqual(forward, backward)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("0.1.1", ["fix: a"])
        self.assertEqual(notes, "## 0.1.1\n\n### Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("0.1.0", []), "## 0.1.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
