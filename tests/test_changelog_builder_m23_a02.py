import unittest

from repo_ready.changelog_builder_m23_a02 import (
    ConventionalCommit,
    bump_level,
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

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)

    def test_type_is_lower_cased(self) -> None:
        self.assertEqual(parse_commit("FEAT: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 routes")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Body text.\n"
            "\n"
            "Reviewed-by: Alice\n"
            "BREAKING CHANGE: the old format is\n"
            "  no longer read\n"
            "Refs: #12\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description, "the old format is no longer read"
        )

    def test_breaking_change_hyphen_token(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: y changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "y changed")

    def test_lowercase_breaking_footer_is_not_breaking(self) -> None:
        commit = parse_commit("fix: x\n\nbreaking change: nope")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "fix:missing space",
            "feat(): empty scope",
            "Merge branch 'main'\n\nBREAKING CHANGE: ignored",
            "",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertFalse(commit.breaking)
                first_line = message.splitlines()[0] if message else ""
                self.assertEqual(commit.subject, first_line)


class TestNextVersion(unittest.TestCase):
    def test_major_minor_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: b", "fix: a"]), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", ["docs: x\n\nBREAKING CHANGE: y"]), "2.0.0"
        )

    def test_perf_is_patch(self) -> None:
        self.assertEqual(bump_level("1.0.0", ["perf(db): faster"]), "patch")

    def test_no_releasable_commits_keeps_version(self) -> None:
        commits = ["docs: readme", "chore(ci): bump", "Random message"]
        self.assertIsNone(bump_level("1.2.3", commits))
        self.assertEqual(next_version("1.2.3", commits), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_one_point_zero_rules(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: break"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", ["fix: x\n\nBREAKING CHANGE: y"]), "0.5.0"
        )
        self.assertEqual(next_version("0.4.2", ["feat: add"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["fix: bug"]), "0.4.3")
        self.assertEqual(bump_level("0.4.2", ["feat!: break"]), "minor")

    def test_v_prefix_and_parsed_commits(self) -> None:
        commits = [parse_commit("feat: a")]
        self.assertEqual(next_version("v2.0.9", commits), "2.1.0")

    def test_invalid_base_version(self) -> None:
        for bad in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(version=bad), self.assertRaises(ValueError):
                next_version(bad, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore: tidy",
        "fix(cli): exit code on error",
        "feat(parser): support arrays",
        "Update README",
        "feat: add --json flag",
        "fix: crash on empty file",
        "refactor(api)!: drop v1 routes\n\nBREAKING CHANGE: v1 clients must migrate",
        "docs(readme): typo",
    ]

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("2.0.0", self.COMMITS, date="2026-12-24")
        expected = (
            "## 2.0.0 (2026-12-24)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** drop v1 routes\n"
            "  - v1 clients must migrate\n"
            "\n"
            "### Features\n"
            "\n"
            "- add --json flag\n"
            "- **parser:** support arrays\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- crash on empty file\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- chore: tidy\n"
            "- docs(readme): typo\n"
        )
        self.assertEqual(notes, expected)

    def test_deterministic_regardless_of_input_order(self) -> None:
        first = render_release_notes("2.0.0", self.COMMITS)
        second = render_release_notes("2.0.0", list(reversed(self.COMMITS)))
        self.assertEqual(first, second)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: one"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- one\n")

    def test_no_commits(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []), "## 1.0.0\n\n_No notable changes._\n"
        )


if __name__ == "__main__":
    unittest.main()
