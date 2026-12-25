import unittest

from repo_ready.changelog_builder_d25o3_071 import (
    ConventionalCommit,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        self.assertEqual(
            parse_commit("fix: handle empty input"),
            ConventionalCommit(
                type="fix",
                scope=None,
                subject="handle empty input",
                breaking=False,
                breaking_note=None,
                conventional=True,
            ),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)

    def test_blank_scope_is_none(self) -> None:
        self.assertIsNone(parse_commit("feat( ): support arrays").scope)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_note)
        self.assertEqual(commit.scope, "api")

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Body text explaining the change.\n"
            "\n"
            "BREAKING CHANGE: the `paths` key is now\n"
            "a list of globs\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "the `paths` key is now a list of globs")

    def test_hyphenated_breaking_change_footer(self) -> None:
        commit = parse_commit("fix: tighten checks\n\nBREAKING-CHANGE: rejects nulls")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "rejects nulls")

    def test_footer_text_in_header_is_not_breaking(self) -> None:
        commit = parse_commit("docs: explain BREAKING CHANGE: usage")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Merge branch 'main'",
            "fix missing colon",
            "feat:no space",
            "feat(): empty scope",
            "",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
        self.assertEqual(parse_commit("Update README\n\nmore").subject, "Update README")


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["perf: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: a", "fix: b"]), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", ["chore: a\n\nBREAKING CHANGE: gone"]), "2.0.0"
        )

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.1", ["fix: a"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["feat: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.1", ["feat(api)!: a"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.1", ["fix: a\n\nBREAKING CHANGE: gone"]), "0.5.0"
        )

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", []), "1.2.3")
        self.assertEqual(next_version("0.1.0", ["docs: a", "Fix typo"]), "0.1.0")

    def test_scoped_commits_bump_like_unscoped(self) -> None:
        self.assertEqual(next_version("2.0.0", ["fix(cli): a"]), "2.0.1")
        self.assertEqual(next_version("2.0.0", ["feat(cli): a"]), "2.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1", ""):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "chore: bump deps",
        "fix(parser): handle tabs",
        "feat(cli): add --json",
        "Merge pull request #7",
        "feat: plugin hooks",
        "feat(api)!: remove legacy routes\n\nBREAKING CHANGE: /v1 is gone",
        "fix: crash on empty file",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** /v1 is gone\n"
            "\n"
            "### Features\n"
            "\n"
            "- plugin hooks\n"
            "- **api:** remove legacy routes\n"
            "- **cli:** add --json\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- crash on empty file\n"
            "- **parser:** handle tabs\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Merge pull request #7\n"
            "- bump deps\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.MESSAGES), expected)

    def test_deterministic_regardless_of_order(self) -> None:
        forward = render_release_notes("2.0.0", self.MESSAGES)
        backward = render_release_notes("2.0.0", list(reversed(self.MESSAGES)))
        self.assertEqual(forward, backward)

    def test_breaking_without_note_uses_subject(self) -> None:
        notes = render_release_notes("0.2.0", ["refactor!: rename module"])
        self.assertIn("### Breaking Changes\n\n- rename module\n", notes)
        self.assertIn("### Other Changes\n\n- rename module\n", notes)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_changes(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", ["", "  "]), "## 1.0.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
