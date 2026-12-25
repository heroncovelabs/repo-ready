import unittest

from repo_ready.changelog_builder_d25o5_108 import (
    SECTIONS,
    Commit,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_header(self):
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, Commit("fix", None, "handle empty input", False, None, True))

    def test_scoped_commit(self):
        commit = parse_commit("feat(parser): support arrays")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased(self):
        self.assertEqual(parse_commit("Feat: add thing").type, "feat")

    def test_bang_marks_breaking(self):
        commit = parse_commit("refactor(api)!: drop v1 routes")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self):
        message = (
            "feat: new config format\n"
            "\n"
            "Longer description.\n"
            "\n"
            "BREAKING CHANGE: the `paths` key is now a list\n"
            "of glob patterns\n"
            "Refs: #12\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "the `paths` key is now a list of glob patterns")

    def test_hyphenated_breaking_footer(self):
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "removed flag")

    def test_footer_text_in_subject_is_not_breaking(self):
        self.assertFalse(parse_commit("docs: explain BREAKING CHANGE: usage").breaking)

    def test_non_conventional_commit(self):
        commit = parse_commit("Update README\n\nBREAKING CHANGE: ignored")
        self.assertFalse(commit.conventional)
        self.assertIsNone(commit.type)
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "Update README")
        self.assertFalse(commit.breaking)

    def test_malformed_headers_are_non_conventional(self):
        for message in ("feat:missing space", "feat(): empty scope", ": no type", "feat: ", ""):
            with self.subTest(message=message):
                self.assertFalse(parse_commit(message).conventional)


class TestNextVersion(unittest.TestCase):
    def test_patch_minor_major(self):
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["perf: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b", "fix!: c"]), "2.0.0")

    def test_breaking_footer_bumps_major(self):
        self.assertEqual(next_version("1.2.3", ["chore: x\n\nBREAKING CHANGE: y"]), "2.0.0")

    def test_no_releasable_commits_keeps_base(self):
        self.assertEqual(next_version("1.2.3", ["docs: a", "Random message"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_0_breaking_bumps_minor(self):
        self.assertEqual(next_version("0.4.2", ["feat(api)!: rework"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: x\n\nBREAKING CHANGE: y"]), "0.5.0")

    def test_pre_1_0_feature_and_fix(self):
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["fix: a"]), "0.0.2")

    def test_accepts_parsed_commits(self):
        self.assertEqual(next_version("2.0.0", [parse_commit("feat: a")]), "2.1.0")

    def test_invalid_base_version(self):
        for base in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1", ""):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, ["fix: a"])

    def test_bump_level(self):
        self.assertIsNone(bump_level([parse_commit("ci: a")]))
        self.assertEqual(bump_level([parse_commit("feat: a"), parse_commit("fix: b")]), "minor")


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "fix(cli): exit code on error",
        "chore: bump deps",
        "Merge branch 'main'",
        "feat(parser): support arrays",
        "feat: add --json flag",
        "feat(api)!: drop v1 routes",
        "fix: typo\n\nBREAKING CHANGE: renamed `colour` option to `color`",
    ]

    def test_grouped_and_ordered(self):
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- renamed `colour` option to `color`\n"
            "- **api:** drop v1 routes\n"
            "\n"
            "### Features\n"
            "\n"
            "- add --json flag\n"
            "- **parser:** support arrays\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Merge branch 'main'\n"
            "- chore: bump deps\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.COMMITS), expected)

    def test_deterministic_regardless_of_input_order(self):
        self.assertEqual(
            render_release_notes("2.0.0", self.COMMITS),
            render_release_notes("2.0.0", list(reversed(self.COMMITS))),
        )

    def test_empty_sections_omitted(self):
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")
        for section in SECTIONS:
            if section != "Bug Fixes":
                self.assertNotIn(section, notes)

    def test_no_changes(self):
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\nNo changes.\n")


if __name__ == "__main__":
    unittest.main()
