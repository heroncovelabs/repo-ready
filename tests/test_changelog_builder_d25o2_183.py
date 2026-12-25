import unittest
from dataclasses import FrozenInstanceError

from repo_ready.changelog_builder_d25o2_183 import (
    ParsedCommit,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        self.assertEqual(
            parse_commit("fix: handle empty input"),
            ParsedCommit("fix", None, "handle empty input", False, (), True),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("Feat(cli): add --json flag\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "cli")
        self.assertEqual(commit.subject, "add --json flag")
        self.assertFalse(commit.breaking)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.breaking_notes, ())

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Body paragraph.\n"
            "\n"
            "Reviewed-by: Sam\n"
            "BREAKING CHANGE: the `paths` key is now required\n"
            "  and must be a list.\n"
            "Refs #12\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("the `paths` key is now required and must be a list.",))

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed y")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("removed y",))

    def test_breaking_change_in_body_prose_is_not_a_footer(self) -> None:
        commit = parse_commit("fix: x\n\nThis is not a BREAKING CHANGE: really")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in ("Update README", "fix:missing space", "feat(): empty scope", "Merge branch 'main'"):
            with self.subTest(message=message):
                commit = parse_commit(message + "\n\nBREAKING CHANGE: ignored")
                self.assertFalse(commit.conventional)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.type, "")
                self.assertEqual(commit.subject, message)

    def test_invalid_input(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            parse_commit("  \n ")

    def test_result_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            parse_commit("fix: x").subject = "y"  # type: ignore[misc]


class TestNextVersion(unittest.TestCase):
    def test_bump_level(self) -> None:
        self.assertIsNone(bump_level(["chore: deps", "Update README"]))
        self.assertEqual(bump_level(["fix: a", "chore: b"]), "patch")
        self.assertEqual(bump_level(["fix: a", "feat: b", "fix: c"]), "minor")
        self.assertEqual(bump_level(["feat: a", "fix: b\n\nBREAKING CHANGE: c"]), "major")

    def test_stable_versions(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat(cli): b"]), "1.3.0")
        self.assertEqual(next_version("v1.2.3", ["feat!: b"]), "2.0.0")
        self.assertEqual(next_version("1.2.3", ["docs: a", "Update README"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_0_versions(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat!: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0")
        self.assertEqual(next_version("0.0.0", ["chore: a"]), "0.0.0")

    def test_invalid_base(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "", None):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])  # type: ignore[arg-type]


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "chore(ci): bump runner",
        "fix: handle empty input",
        "Update README",
        "feat(cli): add --json flag",
        "feat(api): new config loader\n\nBREAKING CHANGE: `paths` is required",
        "fix(cli): exit code on error",
        "feat: add audit command",
        "refactor!: drop python 3.8",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- drop python 3.8\n"
            "- **api:** new config loader — `paths` is required\n"
            "\n"
            "### Features\n"
            "\n"
            "- add audit command\n"
            "- **cli:** add --json flag\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- handle empty input\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- **ci:** chore: bump runner\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.MESSAGES), expected)

    def test_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(
            render_release_notes("2.0.0", self.MESSAGES),
            render_release_notes("2.0.0", list(reversed(self.MESSAGES))),
        )

    def test_empty_sections_are_omitted(self) -> None:
        notes = render_release_notes("0.4.3", ["fix: a"])
        self.assertEqual(notes, "## 0.4.3\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
