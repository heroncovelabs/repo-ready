import unittest
from dataclasses import FrozenInstanceError

from repo_ready.changelog_builder_d26o8a_020 import (
    Commit,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        self.assertEqual(
            parse_commit("fix: handle empty input"),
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
        commit = parse_commit("feat(parser): support arrays")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FEAT(api): add route").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(core)!: drop python 3.8")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_note)
        self.assertEqual(commit.scope, "core")

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Rewrites the loader.\n"
            "\n"
            "BREAKING CHANGE: the `paths` key is now a list\n"
            "of strings.\n"
            "Refs: #12\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "the `paths` key is now a list of strings.")
        self.assertEqual(commit.subject, "new config format")

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "removed flag")

    def test_breaking_text_in_body_prose_is_ignored(self) -> None:
        commit = parse_commit("fix: tweak\n\nThis is not a BREAKING CHANGE: really")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commit(self) -> None:
        commit = parse_commit("Merge branch 'main'\n\nBREAKING CHANGE: ignored")
        self.assertFalse(commit.conventional)
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.type, "")
        self.assertEqual(commit.subject, "Merge branch 'main'")

    def test_malformed_headers_are_non_conventional(self) -> None:
        for header in ("feat:missing space", "feat(): empty scope", "feat: ", "1fix: digit"):
            with self.subTest(header=header):
                self.assertFalse(parse_commit(header).conventional)

    def test_blank_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]

    def test_commit_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            parse_commit("fix: x").subject = "y"  # type: ignore[misc]


class TestNextVersion(unittest.TestCase):
    def test_breaking_bumps_major(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix: a", "feat!: b"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix: a\n\nBREAKING CHANGE: gone"]), "2.0.0")

    def test_feat_bumps_minor(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix: a", "feat(ui): b"]), "1.5.0")

    def test_fix_and_perf_bump_patch(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix: a"]), "1.4.3")
        self.assertEqual(next_version("1.4.2", ["perf: a"]), "1.4.3")

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.4.2", ["docs: a", "chore: b", "Update README"]), "1.4.2")
        self.assertEqual(next_version("1.4.2", []), "1.4.2")

    def test_zero_major_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.3.7", ["feat!: b"]), "0.4.0")
        self.assertEqual(next_version("0.3.7", ["fix: a\n\nBREAKING CHANGE: x"]), "0.4.0")

    def test_zero_major_feat_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.3.7", ["feat: b"]), "0.4.0")

    def test_zero_major_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.3.7", ["fix: a"]), "0.3.8")
        self.assertEqual(next_version("0.0.1", ["fix: a"]), "0.0.2")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1", ""):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "chore: bump deps",
        "fix(cli): exit code on error",
        "feat(api): add search",
        "Update README",
        "feat: dark mode",
        "fix: crash on start",
        "feat(core)!: remove legacy loader",
        "refactor: tidy\n\nBREAKING CHANGE: `run` renamed to `start`",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- tidy (`run` renamed to `start`)\n"
            "- **core:** remove legacy loader\n"
            "\n"
            "### Features\n"
            "\n"
            "- dark mode\n"
            "- **api:** add search\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- crash on start\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- bump deps\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.MESSAGES), expected)

    def test_output_independent_of_input_order(self) -> None:
        self.assertEqual(
            render_release_notes("2.0.0", self.MESSAGES),
            render_release_notes("2.0.0", list(reversed(self.MESSAGES))),
        )

    def test_empty_sections_omitted(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.1", ["fix: a"]),
            "## 1.0.1\n\n### Bug Fixes\n\n- a\n",
        )

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\nNo changes.\n")


if __name__ == "__main__":
    unittest.main()
