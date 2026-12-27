import unittest

from repo_ready.changelog_builder_d27o9a_156 import (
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
    def test_plain_type_and_subject(self) -> None:
        self.assertEqual(
            parse_commit("fix: handle empty input"),
            ParsedCommit(
                type="fix",
                scope=None,
                subject="handle empty input",
                breaking=False,
                breaking_note=None,
                conventional=True,
            ),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support footers\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support footers")
        self.assertFalse(commit.breaking)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop legacy endpoint")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_note)
        self.assertEqual(commit.scope, "api")

    def test_breaking_change_footer(self) -> None:
        commit = parse_commit(
            "feat: new config loader\n\nBody.\n\nBREAKING CHANGE: config moved to\n  a TOML file\nRefs: #12"
        )
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "config moved to a TOML file")

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output format changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "output format changed")

    def test_footer_text_in_header_is_not_a_footer(self) -> None:
        self.assertFalse(parse_commit("docs: explain BREAKING CHANGE: usage").breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_non_conventional_commit(self) -> None:
        for message in ("Update README", "fix:missing space", "feat(): empty scope", ""):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertFalse(commit.breaking)
        self.assertEqual(parse_commit("Merge branch 'main'\n\ndetails").subject, "Merge branch 'main'")

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertEqual(bump_level(["chore: tidy", "fix: bug"]), PATCH)
        self.assertEqual(bump_level(["fix: bug", "feat: thing"]), MINOR)
        self.assertEqual(bump_level(["feat: thing", "fix: x\n\nBREAKING CHANGE: gone"]), MAJOR)
        self.assertIsNone(bump_level(["docs: readme", "Random message"]))

    def test_stable_versions(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: bug"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["perf: faster"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["feat(cli): flag"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: rewrite"]), "2.0.0")

    def test_pre_1_0_versions(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: rewrite"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["chore: x\n\nBREAKING CHANGE: gone"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["feat: thing"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["fix: bug"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["feat!: rewrite"]), "0.1.0")

    def test_no_release_returns_base(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: readme", "Update README"]), "1.2.3")
        self.assertEqual(next_version("0.1.0", []), "0.1.0")

    def test_invalid_base_rejected(self) -> None:
        for base in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: bug"])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "chore(deps): bump lib",
        "fix(parser): trailing newline",
        "Update README",
        "feat(cli): add --json flag",
        "fix: crash on empty file",
        "feat(api)!: remove v1 routes",
        "refactor: split module\n\nBREAKING CHANGE: helpers are private now",
        "feat: colour output",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- split module: helpers are private now\n"
            "- **api:** remove v1 routes\n"
            "\n"
            "### Features\n"
            "\n"
            "- colour output\n"
            "- **cli:** add --json flag\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- crash on empty file\n"
            "- **parser:** trailing newline\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- **deps:** bump lib\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.MESSAGES), expected)

    def test_deterministic_regardless_of_order(self) -> None:
        self.assertEqual(
            render_release_notes("2.0.0", self.MESSAGES),
            render_release_notes("2.0.0", list(reversed(self.MESSAGES))),
        )

    def test_empty_sections_omitted(self) -> None:
        self.assertEqual(render_release_notes("1.0.1", ["fix: bug"]), "## 1.0.1\n\n### Bug Fixes\n\n- bug\n")

    def test_no_changes(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", ["", "  "]), "## 1.0.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
