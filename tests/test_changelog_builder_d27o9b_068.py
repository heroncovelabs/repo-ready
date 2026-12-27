import unittest

from repo_ready.changelog_builder_d27o9b_068 import (
    ConventionalCommit,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_header(self) -> None:
        commit = parse_commit("feat: add parser")
        self.assertEqual(commit, ConventionalCommit(type="feat", scope=None, subject="add parser"))

    def test_scoped_commit(self) -> None:
        commit = parse_commit("fix(cli): handle empty input")
        self.assertEqual(commit.type, "fix")
        self.assertEqual(commit.scope, "cli")
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 routes")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = "feat: new config format\n\nBody text.\n\nBREAKING CHANGE: old keys are rejected"
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "old keys are rejected")

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: tighten checks\n\nBREAKING-CHANGE: stricter input")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "stricter input")

    def test_footer_text_in_header_is_not_breaking(self) -> None:
        self.assertFalse(parse_commit("docs: explain BREAKING CHANGE: footers").breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FEAT: shout").type, "feat")

    def test_non_conventional_commit(self) -> None:
        commit = parse_commit("Merge branch 'main'\n\nBREAKING CHANGE: ignored")
        self.assertFalse(commit.conventional)
        self.assertEqual(commit.type, "")
        self.assertEqual(commit.subject, "Merge branch 'main'")
        self.assertFalse(commit.breaking)

    def test_missing_space_after_colon_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space").conventional)

    def test_invalid_input(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)
        with self.assertRaises(ValueError):
            parse_commit("  \n ")


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertEqual(bump_level(["fix: a", "feat: b"]), "minor")
        self.assertEqual(bump_level(["perf: a"]), "patch")
        self.assertEqual(bump_level(["docs: a", "random message"]), None)
        self.assertEqual(bump_level(["fix: a", "feat!: b"]), "major")

    def test_stable_versions(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b\n\nBREAKING CHANGE: c"]), "2.0.0")

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["chore: tidy", "Update README"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat(api)!: remove endpoint"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: x\n\nBREAKING CHANGE: y"]), "0.5.0")

    def test_pre_1_0_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: add"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: repair"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["fix: repair"]), "0.0.2")

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("1.0.0", [parse_commit("feat: a")]), "1.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1", None):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "docs(readme): clarify install",
        "fix(cli): handle empty input",
        "Merge pull request #7",
        "feat: add exporter",
        "feat(api)!: drop v1 routes",
        "refactor: rename config\n\nBREAKING CHANGE: config keys renamed",
        "feat(core): faster startup",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** drop v1 routes\n"
            "- rename config (config keys renamed)\n"
            "\n"
            "### Features\n"
            "\n"
            "- add exporter\n"
            "- **core:** faster startup\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** handle empty input\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- docs(readme): clarify install\n"
            "- Merge pull request #7\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.COMMITS), expected)

    def test_deterministic(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", self.COMMITS),
            render_release_notes("1.0.0", list(self.COMMITS)),
        )

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
