import unittest

from repo_ready.changelog_builder_d24e1_250 import (
    ConventionalCommit,
    build_release,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(
            commit,
            ConventionalCommit(type="fix", scope=None, subject="handle empty input"),
        )
        self.assertTrue(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)

    def test_type_is_normalized_to_lowercase(self) -> None:
        self.assertEqual(parse_commit("Feat: thing").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Rewrites the loader.\n"
            "\n"
            "BREAKING CHANGE: the `env` key is removed\n"
            "  and replaced by `environment`.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description,
            "the `env` key is removed and replaced by `environment`.",
        )

    def test_breaking_change_hyphenated_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: y changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "y changed")

    def test_lowercase_breaking_footer_is_not_breaking(self) -> None:
        commit = parse_commit("fix: x\n\nbreaking change: nope")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commit(self) -> None:
        for message in ("Merge branch 'main'", "fix:no space", "feat(): ", "WIP"):
            with self.subTest(message=message):
                commit = parse_commit(message + "\n\nBREAKING CHANGE: ignored")
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message.strip())

    def test_empty_scope_is_none(self) -> None:
        commit = parse_commit("chore(): tidy")
        self.assertTrue(commit.conventional)
        self.assertIsNone(commit.scope)

    def test_empty_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")


class TestNextVersion(unittest.TestCase):
    def test_major_bump_for_breaking(self) -> None:
        self.assertEqual(next_version("1.4.2", ["feat!: x", "fix: y"]), "2.0.0")

    def test_major_bump_for_breaking_footer(self) -> None:
        commits = ["fix: y", "chore: z\n\nBREAKING CHANGE: removed flag"]
        self.assertEqual(next_version("1.4.2", commits), "2.0.0")

    def test_minor_bump_for_feature(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix: y", "feat(cli): x"]), "1.5.0")

    def test_patch_bump_for_fix_and_perf(self) -> None:
        self.assertEqual(next_version("1.4.2", ["fix: y"]), "1.4.3")
        self.assertEqual(next_version("1.4.2", ["perf: faster"]), "1.4.3")

    def test_no_release_for_other_commits(self) -> None:
        commits = ["docs: readme", "Merge branch 'x'"]
        self.assertEqual(next_version("1.4.2", commits), "1.4.2")
        self.assertEqual(next_version("1.4.2", []), "1.4.2")

    def test_zero_x_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.3", ["feat!: x"]), "0.5.0")
        commits = ["fix: x\n\nBREAKING CHANGE: y"]
        self.assertEqual(next_version("0.0.7", commits), "0.1.0")

    def test_zero_x_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.3", ["feat: x"]), "0.5.0")
        self.assertEqual(next_version("0.4.3", ["fix: x"]), "0.4.4")

    def test_accepts_v_prefix_and_parsed_commits(self) -> None:
        self.assertEqual(next_version("v2.0.0", [parse_commit("fix: a")]), "2.0.1")

    def test_invalid_base_version(self) -> None:
        for version in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(version=version):
                with self.assertRaises(ValueError):
                    next_version(version, [])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "docs: update readme",
        "fix(parser): handle tabs",
        "feat(cli): add --json flag",
        "Merge pull request #7",
        "feat: add plugin API",
        "fix: crash on empty file",
        "refactor(core)!: rename Engine",
        "feat(config): new loader\n\nBREAKING CHANGE: `env` key removed",
    ]

    EXPECTED = (
        "## 2.0.0 - 2026-01-02\n"
        "\n"
        "### Breaking Changes\n"
        "\n"
        "- **config:** new loader (`env` key removed)\n"
        "- **core:** rename Engine\n"
        "\n"
        "### Features\n"
        "\n"
        "- add plugin API\n"
        "- **cli:** add --json flag\n"
        "\n"
        "### Bug Fixes\n"
        "\n"
        "- crash on empty file\n"
        "- **parser:** handle tabs\n"
        "\n"
        "### Other Changes\n"
        "\n"
        "- Merge pull request #7\n"
        "- update readme\n"
    )

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("2.0.0", self.COMMITS, date="2026-01-02")
        self.assertEqual(notes, self.EXPECTED)

    def test_deterministic_regardless_of_input_order(self) -> None:
        forward = render_release_notes("2.0.0", self.COMMITS, date="2026-01-02")
        backward = render_release_notes(
            "2.0.0", list(reversed(self.COMMITS)), date="2026-01-02"
        )
        self.assertEqual(forward, backward)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_build_release(self) -> None:
        version, notes = build_release("1.9.0", self.COMMITS, date="2026-01-02")
        self.assertEqual(version, "2.0.0")
        self.assertEqual(notes, self.EXPECTED)

    def test_build_release_zero_x(self) -> None:
        version, notes = build_release("0.3.1", ["feat(ui): dark mode"])
        self.assertEqual(version, "0.4.0")
        self.assertEqual(notes, "## 0.4.0\n\n### Features\n\n- **ui:** dark mode\n")


if __name__ == "__main__":
    unittest.main()
