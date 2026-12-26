import unittest

from repo_ready.changelog_builder_d26o8b_044 import (
    MAJOR,
    MINOR,
    PATCH,
    ConventionalCommit,
    build_release,
    bump_for,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, ConventionalCommit(type="fix", scope=None, subject="handle empty input"))

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)

    def test_type_is_normalised_to_lowercase(self) -> None:
        self.assertEqual(parse_commit("FEAT: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 routes")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_note)
        self.assertEqual(commit.scope, "api")

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Body paragraph.\n"
            "\n"
            "Reviewed-by: Alice\n"
            "BREAKING CHANGE: the `extends` key\n"
            "  is no longer supported\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "the `extends` key is no longer supported")

    def test_hyphenated_breaking_change_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output format changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "output format changed")

    def test_breaking_footer_must_be_uppercase(self) -> None:
        commit = parse_commit("fix: tweak\n\nbreaking change: not a real footer")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in ("Update README", "fix:missing space", "feat(): empty scope", "", "WIP\n\nBREAKING CHANGE: x"):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message.splitlines()[0] if message else "")


class TestNextVersion(unittest.TestCase):
    def test_bump_for_each_kind(self) -> None:
        self.assertEqual(bump_for(parse_commit("feat!: x")), MAJOR)
        self.assertEqual(bump_for(parse_commit("feat: x")), MINOR)
        self.assertEqual(bump_for(parse_commit("fix: x")), PATCH)
        self.assertIsNone(bump_for(parse_commit("docs: x")))
        self.assertIsNone(bump_for(parse_commit("Merge branch main")))

    def test_post_1_0_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b", "chore: c\n\nBREAKING CHANGE: d"]), "2.0.0")

    def test_no_bump_returns_base(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "Update README"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.3.1", ["feat(api)!: rework"]), "0.4.0")
        self.assertEqual(next_version("0.3.1", ["fix: a\n\nBREAKING CHANGE: b"]), "0.4.0")

    def test_pre_1_0_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.3.1", ["feat: a"]), "0.4.0")
        self.assertEqual(next_version("0.3.1", ["fix: a"]), "0.3.2")
        self.assertEqual(next_version("0.0.1", ["fix: a"]), "0.0.2")

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("2.0.0", [parse_commit("feat: a")]), "2.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1", ""):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "docs(readme): clarify install",
        "fix(cli): exit code on error",
        "Update CI config",
        "feat(parser): support arrays",
        "feat: add --json flag",
        "fix(api)!: rename endpoint\n\nBREAKING CHANGE: /v1/items is now /v1/entries",
        "chore: bump deps",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** rename endpoint\n"
            "  /v1/items is now /v1/entries\n"
            "\n"
            "### Features\n"
            "\n"
            "- add --json flag\n"
            "- **parser:** support arrays\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update CI config\n"
            "- **chore:** bump deps\n"
            "- **docs(readme):** clarify install\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.COMMITS), expected)

    def test_deterministic_regardless_of_order(self) -> None:
        self.assertEqual(
            render_release_notes("2.0.0", self.COMMITS),
            render_release_notes("2.0.0", list(reversed(self.COMMITS))),
        )

    def test_empty_sections_are_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


class TestBuildRelease(unittest.TestCase):
    def test_build_release_pre_1_0(self) -> None:
        release = build_release("0.9.0", ["feat!: new storage", "fix: typo"])
        self.assertEqual(release.version, "0.10.0")
        self.assertEqual(release.bump, MAJOR)
        self.assertTrue(release.notes.startswith("## 0.10.0\n\n### Breaking Changes\n\n- new storage\n"))
        self.assertIn("### Fixes\n\n- typo\n", release.notes)


if __name__ == "__main__":
    unittest.main()
