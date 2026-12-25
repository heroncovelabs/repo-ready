import unittest

from repo_ready.changelog_builder_d24e1_114 import (
    SECTIONS,
    Commit,
    build_release,
    next_version,
    parse_commit,
    render_release_notes,
)


class ParseCommitTest(unittest.TestCase):
    def test_plain_type_and_subject(self):
        self.assertEqual(
            parse_commit("fix: handle empty input"),
            Commit(type="fix", scope=None, subject="handle empty input"),
        )

    def test_scoped_commit(self):
        commit = parse_commit("feat(parser): support arrays")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased(self):
        self.assertEqual(parse_commit("FEAT: shout").type, "feat")

    def test_bang_marks_breaking(self):
        commit = parse_commit("feat(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self):
        commit = parse_commit(
            "refactor: rename config keys\n\nLonger body.\n\nBREAKING CHANGE: `port` is now `listen_port`"
        )
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.type, "refactor")
        self.assertEqual(commit.breaking_note, "`port` is now `listen_port`")

    def test_hyphenated_breaking_change_footer(self):
        commit = parse_commit("fix: tighten checks\n\nBREAKING-CHANGE: rejects blank names")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "rejects blank names")

    def test_footer_text_in_header_is_not_breaking(self):
        self.assertFalse(parse_commit("docs: explain BREAKING CHANGE: footers").breaking)

    def test_non_conventional_commits(self):
        for message in ("Update README", "feat:missing space", "feat(): empty scope", "wip", ""):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
        self.assertEqual(parse_commit("Merge branch 'main'\n\nbody").subject, "Merge branch 'main'")

    def test_non_string_rejected(self):
        with self.assertRaises(TypeError):
            parse_commit(None)


class NextVersionTest(unittest.TestCase):
    def test_stable_bumps(self):
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: b", "fix: a"]), "2.0.0")
        self.assertEqual(next_version("1.2.3", ["chore: x\n\nBREAKING CHANGE: y"]), "2.0.0")

    def test_pre_1_0_bumps(self):
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat(api)!: a"]), "0.5.0")
        self.assertEqual(next_version("0.0.1", ["fix: a\n\nBREAKING CHANGE: b"]), "0.1.0")

    def test_no_releasable_commits_keeps_version(self):
        self.assertEqual(next_version("1.2.3", ["docs: a", "Update README"]), "1.2.3")
        self.assertEqual(next_version("0.1.0", []), "0.1.0")

    def test_invalid_base_version(self):
        for version in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1", None):
            with self.subTest(version=version), self.assertRaises(ValueError):
                next_version(version, ["fix: a"])


class RenderReleaseNotesTest(unittest.TestCase):
    MESSAGES = [
        "Update README",
        "fix(cli): exit non-zero on error",
        "docs: add usage",
        "feat(parser): support arrays",
        "feat: add --json flag",
        "refactor(core)!: remove legacy loader",
        "chore: tidy\n\nBREAKING CHANGE: python 3.8 dropped",
    ]

    def test_grouped_sections_in_order(self):
        self.assertEqual(
            render_release_notes("2.0.0", self.MESSAGES),
            "## 2.0.0\n"
            "\n### Breaking Changes\n\n"
            "- tidy: python 3.8 dropped\n"
            "- **core:** remove legacy loader\n"
            "\n### Features\n\n"
            "- add --json flag\n"
            "- **parser:** support arrays\n"
            "\n### Bug Fixes\n\n"
            "- **cli:** exit non-zero on error\n"
            "\n### Other Changes\n\n"
            "- Update README\n"
            "- docs: add usage\n",
        )
        self.assertEqual(SECTIONS, ("Breaking Changes", "Features", "Bug Fixes", "Other Changes"))

    def test_output_is_independent_of_input_order(self):
        self.assertEqual(
            render_release_notes("2.0.0", self.MESSAGES),
            render_release_notes("2.0.0", list(reversed(self.MESSAGES))),
        )

    def test_empty_sections_omitted(self):
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_changes(self):
        self.assertEqual(render_release_notes("1.0.0", ["", "  "]), "## 1.0.0\n\n_No changes._\n")


class BuildReleaseTest(unittest.TestCase):
    def test_build_release_from_generator(self):
        messages = (message for message in ["feat(ui): dark mode", "fix: typo"])
        version, notes = build_release("0.4.0", messages)
        self.assertEqual(version, "0.4.1")
        self.assertTrue(notes.startswith("## 0.4.1\n"))
        self.assertIn("- **ui:** dark mode", notes)
        self.assertIn("- typo", notes)


if __name__ == "__main__":
    unittest.main()
