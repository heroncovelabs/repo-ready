import unittest

from repo_ready.changelog_builder_d24a6_250 import (
    Commit,
    build_release,
    determine_bump,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        self.assertEqual(
            parse_commit("fix: handle empty input"),
            Commit(subject="handle empty input", type="fix", conventional=True),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(cli): add --json flag")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "cli")
        self.assertEqual(commit.subject, "add --json flag")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        commit = parse_commit(
            "feat: new config format\n\n"
            "Rewrite the loader.\n\n"
            "BREAKING CHANGE: the old INI format\n"
            "is no longer read\n"
            "Refs: #12\n"
        )
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "the old INI format is no longer read")

    def test_hyphenated_breaking_change_footer(self) -> None:
        commit = parse_commit("fix: tighten parser\n\nBREAKING-CHANGE: rejects tabs")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "rejects tabs")

    def test_breaking_change_in_subject_is_not_a_footer(self) -> None:
        self.assertFalse(parse_commit("docs: explain BREAKING CHANGE: usage").breaking)

    def test_non_conventional_commit(self) -> None:
        commit = parse_commit("Merge branch 'main'\n\nBREAKING CHANGE: ignored")
        self.assertEqual(commit, Commit(subject="Merge branch 'main'"))

    def test_missing_space_after_colon_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space").conventional)

    def test_empty_scope_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat(): nothing").conventional)


class TestNextVersion(unittest.TestCase):
    def test_bumps_from_one_dot_x(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b", "chore!: c"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: b"]), "2.0.0")

    def test_zero_x_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: new api"]), "0.5.0")

    def test_zero_x_feature_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: thing"]), "0.4.3")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: thing"]), "0.4.3")

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("v1.2.3", ["docs: x", "random message"]), "1.2.3")
        self.assertIsNone(determine_bump([]))

    def test_invalid_base_version(self) -> None:
        for bad in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_version(bad, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "chore: bump deps",
        "fix(parser): handle tabs",
        "feat(cli): add --json flag",
        "Update README",
        "feat: support YAML",
        "fix: crash on empty file\n\nBREAKING CHANGE: empty files now raise",
        "refactor(api)!: drop v1 endpoints",
    ]

    EXPECTED = (
        "## 2.0.0\n"
        "\n"
        "### Breaking Changes\n"
        "\n"
        "- empty files now raise\n"
        "- **api:** drop v1 endpoints\n"
        "\n"
        "### Features\n"
        "\n"
        "- support YAML\n"
        "- **cli:** add --json flag\n"
        "\n"
        "### Bug Fixes\n"
        "\n"
        "- **parser:** handle tabs\n"
        "\n"
        "### Other Changes\n"
        "\n"
        "- Update README\n"
        "- bump deps\n"
    )

    def test_grouped_and_ordered(self) -> None:
        self.assertEqual(render_release_notes("2.0.0", self.MESSAGES), self.EXPECTED)

    def test_deterministic_regardless_of_commit_order(self) -> None:
        reversed_notes = render_release_notes("2.0.0", list(reversed(self.MESSAGES)))
        self.assertEqual(reversed_notes, self.EXPECTED)

    def test_empty_sections_are_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a", ""])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_changes(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\nNo changes.\n")


class TestBuildRelease(unittest.TestCase):
    def test_build_release(self) -> None:
        release = build_release("0.9.0", iter(["feat(ui): dark mode", "fix: typo"]))
        self.assertEqual(release.previous_version, "0.9.0")
        self.assertEqual(release.next_version, "0.9.1")
        self.assertEqual(release.bump, "patch")
        self.assertEqual(
            release.notes,
            "## 0.9.1\n\n### Features\n\n- **ui:** dark mode\n\n### Bug Fixes\n\n- typo\n",
        )


if __name__ == "__main__":
    unittest.main()
