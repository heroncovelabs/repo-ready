import unittest

from repo_ready.changelog_builder_d25o5_171 import (
    SECTIONS,
    Commit,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        self.assertEqual(
            parse_commit("fix: handle empty input"),
            Commit(type="fix", scope=None, subject="handle empty input"),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.conventional)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.breaking_notes, ())

    def test_breaking_change_footer(self) -> None:
        message = "feat: new config format\n\nLonger body.\n\nBREAKING CHANGE: old keys are rejected"
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("old keys are rejected",))

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output order changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("output order changed",))

    def test_footer_text_in_header_is_not_breaking(self) -> None:
        commit = parse_commit("docs: explain BREAKING CHANGE: footers")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Fix: typo").type, "fix")

    def test_non_conventional_commit(self) -> None:
        commit = parse_commit("Update README\n\nBREAKING CHANGE: ignored")
        self.assertFalse(commit.conventional)
        self.assertIsNone(commit.type)
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "Update README")
        self.assertFalse(commit.breaking)

    def test_missing_space_after_colon_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space").conventional)

    def test_empty_message(self) -> None:
        self.assertEqual(parse_commit("   "), Commit(type=None, scope=None, subject=""))


class TestNextVersion(unittest.TestCase):
    def test_breaking_bumps_major(self) -> None:
        self.assertEqual(next_version("1.4.2", ["feat!: redo"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        commits = ["fix: x\n\nBREAKING CHANGE: y", "feat: z"]
        self.assertEqual(next_version("1.4.2", commits), "2.0.0")

    def test_feat_bumps_minor(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix: a", "feat(cli): b"]), "1.5.0")

    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix(core): a", "docs: b"]), "1.4.3")

    def test_no_releasable_changes_keeps_version(self) -> None:
        self.assertEqual(next_version("1.4.2", ["chore: a", "Merge branch main"]), "1.4.2")
        self.assertEqual(next_version("1.4.2", []), "1.4.2")

    def test_leading_v_is_accepted(self) -> None:
        self.assertEqual(next_version("v1.0.0", ["fix: a"]), "1.0.1")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.3.7", ["feat(api)!: rename"]), "0.4.0")
        self.assertEqual(next_version("0.3.7", ["fix: a\n\nBREAKING CHANGE: b"]), "0.4.0")

    def test_pre_1_0_feat_and_fix(self) -> None:
        self.assertEqual(next_version("0.3.7", ["feat: a"]), "0.4.0")
        self.assertEqual(next_version("0.3.7", ["fix: a"]), "0.3.8")
        self.assertEqual(next_version("0.0.1", ["fix: a"]), "0.0.2")

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("2.0.0", [parse_commit("feat: a")]), "2.1.0")

    def test_invalid_base_raises(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "abc"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, [])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore: bump deps",
        "fix(parser): handle tabs",
        "Update README",
        "feat(cli): add --json",
        "feat!: drop python 3.8",
        "fix: crash on empty file",
        "feat(api): stream results\n\nBREAKING CHANGE: callbacks removed",
        "feat: colour output",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- drop python 3.8\n"
            "- **api:** stream results\n"
            "  - callbacks removed\n"
            "\n"
            "### Features\n"
            "\n"
            "- colour output\n"
            "- **cli:** add --json\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- crash on empty file\n"
            "- **parser:** handle tabs\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- bump deps\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.COMMITS), expected)

    def test_independent_of_commit_order(self) -> None:
        self.assertEqual(
            render_release_notes("2.0.0", self.COMMITS),
            render_release_notes("2.0.0", list(reversed(self.COMMITS))),
        )

    def test_section_order(self) -> None:
        notes = render_release_notes("2.0.0", self.COMMITS)
        positions = [notes.index(f"### {title}") for title in SECTIONS]
        self.assertEqual(positions, sorted(positions))

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
