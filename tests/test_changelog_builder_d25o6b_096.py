import unittest
from dataclasses import FrozenInstanceError

from repo_ready.changelog_builder_d25o6b_096 import (
    SECTIONS,
    Commit,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(
            commit,
            Commit(
                type="fix",
                scope=None,
                subject="handle empty input",
                breaking=False,
                breaking_note=None,
                conventional=True,
            ),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support nested scopes")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support nested scopes")
        self.assertFalse(commit.breaking)

    def test_type_is_lower_cased(self) -> None:
        self.assertEqual(parse_commit("FEAT: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Rewrites the loader.\n"
            "\n"
            "BREAKING CHANGE: the `paths` key is now a list\n"
            "of strings instead of a comma-separated string.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.subject, "new config loader")
        self.assertEqual(
            commit.breaking_note,
            "the `paths` key is now a list of strings instead of a comma-separated string.",
        )

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: tighten checks\n\nBREAKING-CHANGE: rejects nulls")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "rejects nulls")

    def test_lowercase_footer_is_not_breaking(self) -> None:
        commit = parse_commit("fix: tighten checks\n\nbreaking change: maybe")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commit(self) -> None:
        commit = parse_commit("Merge branch 'main'\n\nBREAKING CHANGE: ignored")
        self.assertFalse(commit.conventional)
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.type, "")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "Merge branch 'main'")

    def test_missing_space_after_colon_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("fix:no space").conventional)

    def test_empty_scope_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("fix(): nothing").conventional)

    def test_blank_message_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")

    def test_commit_is_frozen(self) -> None:
        commit = parse_commit("fix: x")
        with self.assertRaises(FrozenInstanceError):
            commit.subject = "y"  # type: ignore[misc]


class TestNextVersion(unittest.TestCase):
    def test_breaking_bumps_major(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix: a", "feat!: b"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "2.0.0")

    def test_feat_bumps_minor(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix: a", "feat(cli): b"]), "1.5.0")

    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix(io): a", "docs: b"]), "1.4.3")

    def test_other_commits_keep_version(self) -> None:
        self.assertEqual(next_version("1.4.2", ["docs: a", "Update README"]), "1.4.2")

    def test_no_commits_keep_version(self) -> None:
        self.assertEqual(next_version("1.4.2", []), "1.4.2")

    def test_v_prefix_accepted(self) -> None:
        self.assertEqual(next_version("v1.4.2", ["feat: a"]), "1.5.0")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.3.1", ["feat!: a"]), "0.4.0")

    def test_pre_1_0_feat_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.3.1", ["feat: a"]), "0.4.0")

    def test_pre_1_0_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.3.1", ["fix: a"]), "0.3.2")

    def test_pre_1_0_initial_development(self) -> None:
        self.assertEqual(next_version("0.0.0", ["fix: a\n\nBREAKING CHANGE: b"]), "0.1.0")

    def test_invalid_version_raises(self) -> None:
        for bad in ("1.2", "1.2.3-rc.1", "01.2.3", "a.b.c", ""):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_version(bad, [])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore: bump deps",
        "fix(parser): handle tabs",
        "feat(cli): add --json flag",
        "Update README",
        "feat(api)!: remove legacy route",
        "fix: crash on empty file\n\nBREAKING CHANGE: empty files now raise",
        "feat: colour output",
    ]

    def test_grouped_markdown(self) -> None:
        notes = render_release_notes("2.0.0", self.COMMITS, date="2026-01-31")
        self.assertEqual(
            notes,
            "## 2.0.0 (2026-01-31)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- crash on empty file\n"
            "  - empty files now raise\n"
            "- **api:** remove legacy route\n"
            "\n"
            "### Features\n"
            "\n"
            "- colour output\n"
            "- **cli:** add --json flag\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **parser:** handle tabs\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- bump deps\n",
        )

    def test_section_order(self) -> None:
        notes = render_release_notes("2.0.0", self.COMMITS)
        positions = [notes.index(f"### {section}") for section in SECTIONS]
        self.assertEqual(positions, sorted(positions))

    def test_output_independent_of_commit_order(self) -> None:
        self.assertEqual(
            render_release_notes("2.0.0", self.COMMITS),
            render_release_notes("2.0.0", list(reversed(self.COMMITS))),
        )

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
