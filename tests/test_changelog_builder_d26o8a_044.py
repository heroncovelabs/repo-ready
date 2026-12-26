import unittest

from repo_ready.changelog_builder_d26o8a_044 import (
    Commit,
    build_release,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        self.assertEqual(
            parse_commit("fix: handle empty input"),
            Commit(type="fix", scope=None, subject="handle empty input", breaking=False, breaking_notes=()),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.is_conventional)

    def test_type_is_normalised_to_lowercase(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop legacy endpoint")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.breaking_notes, ())

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Body paragraph.\n"
            "\n"
            "BREAKING CHANGE: the `extends` key\n"
            "is no longer supported\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("the `extends` key is no longer supported",))

    def test_hyphenated_breaking_change_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output order changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("output order changed",))

    def test_breaking_text_in_body_is_not_a_footer(self) -> None:
        commit = parse_commit("docs: explain\n\nA breaking change: maybe later")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commit(self) -> None:
        for message in ("Update README", "feat:missing space", "feat(): empty scope", ""):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertIsNone(commit.type)
                self.assertFalse(commit.is_conventional)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message)

    def test_non_conventional_header_ignores_footer(self) -> None:
        commit = parse_commit("Merge branch 'main'\n\nBREAKING CHANGE: nope")
        self.assertIsNone(commit.type)
        self.assertFalse(commit.breaking)


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertEqual(bump_level([parse_commit("chore: deps")]), None)
        self.assertEqual(bump_level([parse_commit("fix: a")]), "patch")
        self.assertEqual(bump_level([parse_commit("fix: a"), parse_commit("feat: b")]), "minor")
        self.assertEqual(bump_level([parse_commit("feat: b"), parse_commit("fix!: c")]), "major")

    def test_stable_versions(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b", "fix: c\n\nBREAKING CHANGE: x"]), "2.0.0")
        self.assertEqual(next_version("v1.2.3", ["feat!: b"]), "2.0.0")

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "Update README"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat(api)!: rename"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0")

    def test_pre_1_0_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["fix: a"]), "0.0.2")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "chore: bump deps",
        "fix(cli): exit code on error",
        "Update README",
        "feat(parser)!: strict mode by default\n\nBREAKING CHANGE: lenient parsing removed",
        "feat: add --json flag",
        "refactor!: drop python 3.10",
    ]

    def test_grouped_and_ordered_sections(self) -> None:
        notes = render_release_notes("2.0.0", self.MESSAGES, date="2026-12-26")
        self.assertEqual(
            notes,
            "## 2.0.0 - 2026-12-26\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **parser:** lenient parsing removed\n"
            "- drop python 3.10\n"
            "\n"
            "### Features\n"
            "\n"
            "- **parser:** strict mode by default\n"
            "- add --json flag\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- bump deps\n"
            "- Update README\n"
            "- drop python 3.10\n",
        )

    def test_rendering_is_deterministic(self) -> None:
        first = render_release_notes("2.0.0", self.MESSAGES)
        second = render_release_notes("2.0.0", list(self.MESSAGES))
        self.assertEqual(first, second)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_changes(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", ["", "  "]), "## 1.0.0\n\nNo notable changes.\n")

    def test_build_release(self) -> None:
        version, notes = build_release("0.4.0", iter(["feat(cli): add flag", "fix: typo"]))
        self.assertEqual(version, "0.5.0")
        self.assertTrue(notes.startswith("## 0.5.0\n\n### Features\n\n- **cli:** add flag\n"))


if __name__ == "__main__":
    unittest.main()
