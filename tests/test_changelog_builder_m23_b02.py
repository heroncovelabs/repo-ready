import unittest

from repo_ready.changelog_builder_m23_b02 import (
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
        commit = parse_commit("Feat(parser): support unicode\n\nLonger body.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support unicode")
        self.assertFalse(commit.breaking)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 routes")
        self.assertEqual(commit.scope, "api")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Body text.\n"
            "\n"
            "BREAKING CHANGE: the `legacy` key is removed\n"
            "and must be migrated.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description,
            "the `legacy` key is removed and must be migrated.",
        )

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: y")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "y")

    def test_lowercase_footer_is_not_breaking(self) -> None:
        self.assertFalse(parse_commit("fix: x\n\nbreaking change: y").breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "fix:missing space",
            "feat(): empty scope",
            "feat: ",
            "Merge branch 'main' into dev",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.scope)
                self.assertEqual(commit.subject, message.strip())
                self.assertFalse(commit.breaking)

    def test_breaking_footer_ignored_for_non_conventional(self) -> None:
        commit = parse_commit("Update things\n\nBREAKING CHANGE: nope")
        self.assertFalse(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_empty_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertEqual(bump_level(["fix: a", "docs: b"]), "patch")
        self.assertEqual(bump_level(["fix: a", "feat(x): b"]), "minor")
        self.assertEqual(bump_level(["feat: a", "chore!: b"]), "major")
        self.assertEqual(bump_level(["feat: a", "fix: b\n\nBREAKING CHANGE: c"]), "major")
        self.assertIsNone(bump_level(["docs: a", "Update README"]))
        self.assertIsNone(bump_level([]))

    def test_stable_versions(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["feat: a", "fix: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: a"]), "2.0.0")
        self.assertEqual(next_version("v1.2.3", ["feat: a"]), "v1.3.0")

    def test_no_release_commits_keep_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "Tidy up"]), "1.2.3")

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat(api)!: a"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0"
        )
        self.assertEqual(next_version("0.0.1", ["feat!: a"]), "0.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "1.2.3-rc.1", "01.2.3", "latest"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore: bump deps",
        "fix(cli): exit code on error",
        "Update README",
        "feat(parser): support unicode",
        "feat: add --json flag",
        "fix: crash on empty file",
        "feat(api)!: rename endpoints",
        "refactor: split module\n\nBREAKING CHANGE: `load` moved to `io.load`",
    ]

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("2.0.0", self.COMMITS, date="2026-12-24")
        self.assertEqual(
            notes,
            "## 2.0.0 (2026-12-24)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- split module\n"
            "  - `load` moved to `io.load`\n"
            "- **api:** rename endpoints\n"
            "\n"
            "### Features\n"
            "\n"
            "- add --json flag\n"
            "- **parser:** support unicode\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- crash on empty file\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- bump deps\n",
        )

    def test_deterministic_regardless_of_order(self) -> None:
        forward = render_release_notes("2.0.0", self.COMMITS)
        backward = render_release_notes("2.0.0", list(reversed(self.COMMITS)))
        self.assertEqual(forward, backward)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", [parse_commit("fix: a")])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []), "## 1.0.0\n\n_No notable changes._\n"
        )


if __name__ == "__main__":
    unittest.main()
