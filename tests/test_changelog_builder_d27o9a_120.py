import unittest
from dataclasses import FrozenInstanceError

from repo_ready.changelog_builder_d27o9a_120 import (
    MAJOR,
    MINOR,
    PATCH,
    ParsedCommit,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, ParsedCommit(type="fix", scope=None, subject="handle empty input"))
        self.assertTrue(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support nested scopes")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support nested scopes")

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FEAT: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_note)
        self.assertEqual(commit.scope, "api")

    def test_breaking_change_footer(self) -> None:
        message = "feat: new config format\n\nLonger body.\n\nBREAKING CHANGE: old keys are ignored\nRefs: #12"
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "old keys are ignored")
        self.assertEqual(commit.subject, "new config format")

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output differs")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "output differs")

    def test_lowercase_footer_is_not_breaking(self) -> None:
        self.assertFalse(parse_commit("fix: tweak\n\nbreaking change: nope").breaking)

    def test_non_conventional_commit(self) -> None:
        commit = parse_commit("Merge branch 'main'\n\nBREAKING CHANGE: ignored")
        self.assertIsNone(commit.type)
        self.assertFalse(commit.conventional)
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.subject, "Merge branch 'main'")

    def test_malformed_headers_are_non_conventional(self) -> None:
        for header in ("feat:missing space", "feat(): empty scope", "feat: ", "(x): no type", ""):
            with self.subTest(header=header):
                self.assertFalse(parse_commit(header).conventional)

    def test_parsed_commit_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            parse_commit("fix: x").subject = "y"  # type: ignore[misc]


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertEqual(bump_level(["fix: a", "feat!: b"]), MAJOR)
        self.assertEqual(bump_level(["fix: a", "feat: b"]), MINOR)
        self.assertEqual(bump_level(["docs: a", "perf: b"]), PATCH)
        self.assertIsNone(bump_level(["docs: a", "random message"]))

    def test_post_1_0_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat(core)!: b"]), "2.0.0")
        self.assertEqual(next_version("1.2.3", ["chore: x\n\nBREAKING CHANGE: y"]), "2.0.0")

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat!: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0")
        self.assertEqual(next_version("0.0.1", ["feat: a"]), "0.0.2")

    def test_no_release_commits_keep_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "Update README"]), "1.2.3")
        self.assertEqual(next_version("0.1.0", []), "0.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1", ""):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "chore: bump deps",
        "fix(cli): handle missing file",
        "feat: add json output",
        "Update README",
        "feat(api)!: remove legacy route",
        "fix: off by one\n\nBREAKING CHANGE: indices now start at zero",
        "feat(api): add pagination",
        "docs: clarify usage",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- off by one: indices now start at zero\n"
            "- **api:** remove legacy route\n"
            "\n"
            "### Features\n"
            "\n"
            "- add json output\n"
            "- **api:** add pagination\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** handle missing file\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- bump deps\n"
            "- clarify usage\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.MESSAGES), expected)

    def test_deterministic_regardless_of_order(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", self.MESSAGES),
            render_release_notes("1.0.0", list(reversed(self.MESSAGES))),
        )

    def test_empty_sections_are_omitted(self) -> None:
        notes = render_release_notes("0.1.1", ["fix: a"])
        self.assertEqual(notes, "## 0.1.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("0.1.0", []), "## 0.1.0\n\n_No changes._\n")
        self.assertEqual(render_release_notes("0.1.0", ["", "   "]), "## 0.1.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
