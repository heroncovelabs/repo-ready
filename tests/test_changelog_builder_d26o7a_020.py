import unittest

from repo_ready.changelog_builder_d26o7a_020 import (
    Commit,
    next_version,
    parse_commit,
    render_release_notes,
)


class ParseCommitTests(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("Feat(parser): support nested scopes\n\nLonger body.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support nested scopes")
        self.assertEqual(commit.body, "Longer body.")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop legacy endpoint")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_note)
        self.assertEqual(commit.scope, "api")

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Rewrites loading.\n"
            "\n"
            "BREAKING CHANGE: config files must now be TOML\n"
            "  instead of INI.\n"
            "Refs: #42"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_note, "config files must now be TOML instead of INI."
        )

    def test_hyphenated_breaking_change_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output order changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "output order changed")

    def test_non_conventional_commit(self) -> None:
        commit = parse_commit("Update README\n\nBREAKING CHANGE: ignored here")
        self.assertFalse(commit.conventional)
        self.assertEqual(commit.type, "")
        self.assertEqual(commit.subject, "Update README")
        self.assertFalse(commit.breaking)

    def test_missing_space_after_colon_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space").conventional)
        self.assertFalse(parse_commit("feat(): empty scope").conventional)

    def test_empty_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("   \n ")


class NextVersionTests(unittest.TestCase):
    def test_patch_minor_major(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["perf: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(
            next_version("1.2.3", ["feat: b", "chore!: drop py38"]), "2.0.0"
        )

    def test_breaking_footer_bumps_major(self) -> None:
        commits = ["fix: x\n\nBREAKING CHANGE: removed flag"]
        self.assertEqual(next_version("v1.2.3", commits), "2.0.0")

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: typo", "WIP"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: new api"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", ["fix: y\n\nBREAKING CHANGE: z"]), "0.5.0"
        )

    def test_pre_1_0_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: thing"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: thing"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["fix: thing"]), "0.0.2")

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("1.0.0", [parse_commit("feat: a")]), "1.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, [])


class RenderReleaseNotesTests(unittest.TestCase):
    COMMITS = [
        "docs: update guide",
        "fix(cli): exit code on error",
        "feat(api): add search endpoint",
        "Merge branch 'main'",
        "feat: add dark mode",
        "fix: crash on startup\n\nBREAKING CHANGE: settings path moved",
        "feat(api)!: remove v1 routes",
    ]

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("2.0.0", self.COMMITS, date="2026-12-26")
        expected = (
            "## 2.0.0 (2026-12-26)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- settings path moved\n"
            "- **api:** remove v1 routes\n"
            "\n"
            "### Features\n"
            "\n"
            "- add dark mode\n"
            "- **api:** add search endpoint\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Merge branch 'main'\n"
            "- docs: update guide\n"
        )
        self.assertEqual(notes, expected)

    def test_deterministic_regardless_of_input_order(self) -> None:
        forward = render_release_notes("2.0.0", self.COMMITS)
        backward = render_release_notes("2.0.0", list(reversed(self.COMMITS)))
        self.assertEqual(forward, backward)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: only fix"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- only fix\n")

    def test_no_commits(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []), "## 1.0.0\n\nNo notable changes.\n"
        )

    def test_accepts_commit_objects(self) -> None:
        commit = Commit(
            type="feat",
            scope=None,
            subject="hand built",
            body="",
            breaking=False,
            breaking_note=None,
            conventional=True,
        )
        self.assertIn("- hand built", render_release_notes("1.1.0", [commit]))


if __name__ == "__main__":
    unittest.main()
