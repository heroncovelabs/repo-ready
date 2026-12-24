import unittest

from repo_ready.changelog_builder_d24e1_077 import (
    ConventionalCommit,
    build_release_notes,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_commit(self) -> None:
        self.assertEqual(
            parse_commit("fix: handle empty input"),
            ConventionalCommit("fix", None, "handle empty input", False),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)

    def test_type_is_case_insensitive(self) -> None:
        self.assertEqual(parse_commit("Feat: add thing").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Body text.\n"
            "\n"
            "BREAKING CHANGE: the `extends` key\n"
            "is no longer supported\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_note, "the `extends` key is no longer supported"
        )

    def test_breaking_change_hyphenated_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed y")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "removed y")

    def test_lowercase_footer_is_not_breaking(self) -> None:
        self.assertFalse(parse_commit("fix: x\n\nbreaking change: no").breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "Merge branch 'main' into dev",
            "feat:missing space",
            "feat(): empty scope",
            "fix: ",
            "",
            "   \n",
        ):
            with self.subTest(message=message):
                self.assertIsNone(parse_commit(message))


class TestNextVersion(unittest.TestCase):
    def test_patch_bump(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "docs: b"]), "1.2.4")

    def test_perf_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["perf: faster"]), "1.2.4")

    def test_minor_bump(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")

    def test_major_bump_from_bang(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat!: b", "fix: a"]), "2.0.0")

    def test_major_bump_from_footer(self) -> None:
        messages = ["chore: x\n\nBREAKING CHANGE: dropped Python 3.10"]
        self.assertEqual(next_version("v1.2.3", messages), "2.0.0")

    def test_no_bump(self) -> None:
        self.assertEqual(
            next_version("1.2.3", ["docs: a", "Update README"]), "1.2.3"
        )

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat(api)!: rename"]), "0.5.0")
        footer = "fix: x\n\nBREAKING CHANGE: y"
        self.assertEqual(next_version("0.4.2", [footer]), "0.5.0")

    def test_pre_1_0_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["fix: a"]), "0.0.2")

    def test_invalid_base_version(self) -> None:
        for version in ("1.2", "1.2.3-rc.1", "01.2.3", "latest"):
            with self.subTest(version=version):
                with self.assertRaises(ValueError):
                    next_version(version, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "Update README",
        "fix(cli): exit code on failure",
        "docs: clarify install",
        "feat(parser): support arrays",
        "feat: add --json flag",
        "fix: crash on empty file",
        "refactor(core)!: rename Engine to Runner",
        "feat: new config\n\nBREAKING CHANGE: `extends` was removed",
        "",
    ]

    EXPECTED = (
        "## 2.0.0 (2026-12-24)\n"
        "\n"
        "### Breaking changes\n"
        "\n"
        "- new config\n"
        "  - `extends` was removed\n"
        "- **core:** rename Engine to Runner\n"
        "\n"
        "### Features\n"
        "\n"
        "- add --json flag\n"
        "- **parser:** support arrays\n"
        "\n"
        "### Bug fixes\n"
        "\n"
        "- crash on empty file\n"
        "- **cli:** exit code on failure\n"
        "\n"
        "### Other changes\n"
        "\n"
        "- Update README\n"
        "- docs: clarify install\n"
    )

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("2.0.0", self.MESSAGES, date="2026-12-24")
        self.assertEqual(notes, self.EXPECTED)

    def test_output_independent_of_commit_order(self) -> None:
        forward = render_release_notes("2.0.0", self.MESSAGES, date="2026-12-24")
        backward = render_release_notes(
            "2.0.0", list(reversed(self.MESSAGES)), date="2026-12-24"
        )
        self.assertEqual(forward, backward)

    def test_empty_sections_omitted(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.1", ["fix: a"]),
            "## 1.0.1\n\n### Bug fixes\n\n- a\n",
        )

    def test_no_commits(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []),
            "## 1.0.0\n\n_No notable changes._\n",
        )

    def test_build_release_notes(self) -> None:
        version, notes = build_release_notes(
            "1.4.0", self.MESSAGES, date="2026-12-24"
        )
        self.assertEqual(version, "2.0.0")
        self.assertEqual(notes, self.EXPECTED)

    def test_build_release_notes_accepts_iterator(self) -> None:
        version, notes = build_release_notes("0.3.1", iter(["feat: a"]))
        self.assertEqual(version, "0.4.0")
        self.assertEqual(notes, "## 0.4.0\n\n### Features\n\n- a\n")


if __name__ == "__main__":
    unittest.main()
