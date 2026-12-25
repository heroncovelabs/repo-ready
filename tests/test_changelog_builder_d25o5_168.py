import unittest

from repo_ready.changelog_builder_d25o5_168 import (
    SECTIONS,
    ConventionalCommit,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_header(self) -> None:
        self.assertEqual(
            parse_commit("fix: handle empty input"),
            ConventionalCommit("fix", None, "handle empty input", False),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("Feat(cli): add --dry-run flag\n\nLonger body text.")
        self.assertEqual(commit, ConventionalCommit("feat", "cli", "add --dry-run flag", False))

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_footer(self) -> None:
        message = (
            "feat: switch config format\n"
            "\n"
            "Body paragraph.\n"
            "\n"
            "BREAKING CHANGE: config files must be TOML\n"
            "and old YAML files are ignored.\n"
            "Refs: #12\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description,
            "config files must be TOML and old YAML files are ignored.",
        )

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: tighten parsing\n\nBREAKING-CHANGE: rejects tabs")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "rejects tabs")

    def test_breaking_text_in_body_is_not_a_footer(self) -> None:
        commit = parse_commit("fix: note\n\nMentions a BREAKING CHANGE: inline.")
        self.assertFalse(commit.breaking)

    def test_non_conventional_messages(self) -> None:
        for message in (
            "Update README",
            "fix:missing space",
            "fix(): empty scope",
            "feat(cli: unclosed scope",
            ": no type",
            "",
            "   \n",
        ):
            with self.subTest(message=message):
                self.assertIsNone(parse_commit(message))

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)


class TestNextVersion(unittest.TestCase):
    def test_breaking_bumps_major(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix: a", "feat!: b"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "2.0.0")

    def test_feature_bumps_minor(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix: a", "feat(cli): b"]), "1.5.0")

    def test_fix_and_perf_bump_patch(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix: a"]), "1.4.3")
        self.assertEqual(next_version("1.4.2", ["perf: a"]), "1.4.3")

    def test_no_releasable_commits_keeps_base(self) -> None:
        self.assertEqual(next_version("1.4.2", ["chore: a", "Merge branch x"]), "1.4.2")
        self.assertEqual(next_version("1.4.2", []), "1.4.2")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.7", ["feat(api)!: b"]), "0.5.0")
        self.assertEqual(next_version("0.4.7", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0")

    def test_pre_1_0_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.7", ["feat: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.7", ["fix: a"]), "0.4.8")
        self.assertEqual(next_version("0.0.1", ["fix: a"]), "0.0.2")

    def test_accepts_generator(self) -> None:
        self.assertEqual(next_version("2.0.0", (m for m in ["feat: a"])), "2.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1", "", None):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "chore: bump deps",
        "fix(parser): handle tabs",
        "Update README",
        "feat(cli): add --dry-run",
        "feat: add plugin hooks",
        "feat(api)!: drop v1 endpoints",
        "fix: crash on empty file\n\nBREAKING CHANGE: empty files now error",
    ]

    def test_grouped_output(self) -> None:
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- crash on empty file — empty files now error\n"
            "- **api:** drop v1 endpoints\n"
            "\n"
            "### Features\n"
            "\n"
            "- add plugin hooks\n"
            "- **cli:** add --dry-run\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- **parser:** handle tabs\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- chore: bump deps\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.MESSAGES), expected)

    def test_independent_of_input_order(self) -> None:
        self.assertEqual(
            render_release_notes("2.0.0", self.MESSAGES),
            render_release_notes("2.0.0", list(reversed(self.MESSAGES))),
        )

    def test_section_order(self) -> None:
        notes = render_release_notes("2.0.0", self.MESSAGES)
        positions = [notes.index(f"### {section}") for section in SECTIONS]
        self.assertEqual(positions, sorted(positions))

    def test_empty_sections_are_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Fixes\n\n- a\n")

    def test_no_changes(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", ["", "  "]), "## 1.0.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
