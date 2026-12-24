import unittest
from dataclasses import FrozenInstanceError

from repo_ready.changelog_builder_d24a6_214 import (
    SECTIONS,
    Commit,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(cli): add --json flag")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "cli")
        self.assertEqual(commit.subject, "add --json flag")

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 routes")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = "feat: new config loader\n\nLonger body.\n\nBREAKING CHANGE: config.yml is no longer read"
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "config.yml is no longer read")
        self.assertEqual(commit.subject, "new config loader")

    def test_breaking_change_hyphenated_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: y")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "y")

    def test_breaking_footer_must_be_uppercase(self) -> None:
        self.assertFalse(parse_commit("fix: x\n\nbreaking change: y").breaking)

    def test_non_conventional_commit(self) -> None:
        commit = parse_commit("Update README\n\nBREAKING CHANGE: ignored")
        self.assertFalse(commit.conventional)
        self.assertIsNone(commit.type)
        self.assertEqual(commit.subject, "Update README")
        self.assertFalse(commit.breaking)

    def test_missing_space_after_colon_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("fix:typo").conventional)
        self.assertFalse(parse_commit("fix(): typo").conventional)

    def test_invalid_input(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("   \n")
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]

    def test_commit_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            parse_commit("fix: a").subject = "b"  # type: ignore[misc]


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b", "chore!: c"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: b"]), "2.0.0")

    def test_no_release_worthy_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "Merge branch 'x'"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat(api)!: drop v1"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0")

    def test_pre_1_0_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["fix: a"]), "0.0.2")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1", ""):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])

    def test_bump_level_none(self) -> None:
        self.assertIsNone(bump_level([parse_commit("style: a")]))
        self.assertEqual(bump_level([Commit(header="x", subject="x", breaking=True)]), "major")


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "chore(deps): bump lib",
        "fix(parser): handle tabs",
        "Tweak wording",
        "feat: top-level feature",
        "feat(cli): add --json flag",
        "fix: crash on empty file\n\nBREAKING CHANGE: empty files now raise",
        "feat(api)!: drop v1 routes",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- crash on empty file (empty files now raise)\n"
            "- **api:** drop v1 routes\n"
            "\n"
            "### Features\n"
            "\n"
            "- top-level feature\n"
            "- **cli:** add --json flag\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **parser:** handle tabs\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Tweak wording\n"
            "- chore(deps): bump lib\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.MESSAGES), expected)

    def test_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", self.MESSAGES),
            render_release_notes("1.0.0", list(reversed(self.MESSAGES))),
        )

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertIn("### Bug Fixes", notes)
        for section in SECTIONS:
            if section != "Bug Fixes":
                self.assertNotIn(section, notes)

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
