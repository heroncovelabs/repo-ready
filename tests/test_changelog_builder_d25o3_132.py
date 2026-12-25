import unittest

from repo_ready.changelog_builder_d25o3_132 import (
    Commit,
    build_release,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        self.assertEqual(
            parse_commit("fix: handle empty input"),
            Commit(subject="handle empty input", type="fix"),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(api): add pagination\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.subject, "add pagination")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat(ui): dark mode").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(core)!: drop python 3.8")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_note)
        self.assertEqual(commit.scope, "core")

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Reworks loading.\n"
            "\n"
            "BREAKING CHANGE: the `config` key is now\n"
            "  required in every file.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_note, "the `config` key is now required in every file."
        )

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output format changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "output format changed")

    def test_lowercase_breaking_footer_is_ignored(self) -> None:
        commit = parse_commit("fix: tweak\n\nbreaking change: not a real footer")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commit(self) -> None:
        commit = parse_commit("Update README\n\nBREAKING CHANGE: ignored")
        self.assertFalse(commit.is_conventional)
        self.assertIsNone(commit.type)
        self.assertEqual(commit.subject, "Update README")
        self.assertFalse(commit.breaking)

    def test_malformed_headers_are_non_conventional(self) -> None:
        for message in ("feat:missing space", "feat(): empty scope", "fix:   ", ""):
            with self.subTest(message=message):
                self.assertFalse(parse_commit(message).is_conventional)


class TestNextVersion(unittest.TestCase):
    def test_major_bump_for_breaking(self) -> None:
        self.assertEqual(next_version("1.4.2", ["feat!: remove v1 api"]), "2.0.0")

    def test_major_bump_for_breaking_footer(self) -> None:
        messages = ["fix: patch", "chore: deps\n\nBREAKING CHANGE: node 20 required"]
        self.assertEqual(next_version("1.4.2", messages), "2.0.0")

    def test_minor_bump_for_feature(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix: a", "feat(cli): b"]), "1.5.0")

    def test_patch_bump_for_fix(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix(io): a", "docs: b"]), "1.4.3")

    def test_no_bump_without_releasable_commits(self) -> None:
        self.assertEqual(next_version("1.4.2", ["docs: a", "Merge branch x"]), "1.4.2")
        self.assertEqual(next_version("1.4.2", []), "1.4.2")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.3.7", ["feat!: new schema"]), "0.4.0")
        self.assertEqual(
            next_version("0.3.7", ["fix: x\n\nBREAKING CHANGE: y"]), "0.4.0"
        )

    def test_pre_1_0_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.3.7", ["feat: thing"]), "0.4.0")
        self.assertEqual(next_version("0.3.7", ["fix: thing"]), "0.3.8")
        self.assertEqual(next_version("0.0.1", ["fix: thing"]), "0.0.2")

    def test_invalid_base_version(self) -> None:
        for version in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1"):
            with self.subTest(version=version):
                with self.assertRaises(ValueError):
                    next_version(version, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "chore: bump deps",
        "fix(parser): handle tabs",
        "feat(api)!: rename endpoints\n\nBREAKING CHANGE: /v1 routes were removed",
        "Merge pull request #7",
        "feat: add --json flag",
        "refactor!: drop legacy mode",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** /v1 routes were removed\n"
            "- drop legacy mode\n"
            "\n"
            "### Features\n"
            "\n"
            "- **api:** rename endpoints\n"
            "- add --json flag\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- **parser:** handle tabs\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- bump deps\n"
            "- Merge pull request #7\n"
            "- drop legacy mode\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.MESSAGES), expected)

    def test_deterministic(self) -> None:
        first = render_release_notes("2.0.0", self.MESSAGES)
        self.assertEqual(first, render_release_notes("2.0.0", list(self.MESSAGES)))

    def test_empty_sections_omitted(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.1", ["fix: one"]),
            "## 1.0.1\n\n### Fixes\n\n- one\n",
        )

    def test_no_commits(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []), "## 1.0.0\n\n_No notable changes._\n"
        )

    def test_build_release(self) -> None:
        version, notes = build_release("0.9.0", iter(["feat(ui): theme"]))
        self.assertEqual(version, "0.10.0")
        self.assertEqual(notes, "## 0.10.0\n\n### Features\n\n- **ui:** theme\n")


if __name__ == "__main__":
    unittest.main()
