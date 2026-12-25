import unittest

from repo_ready.changelog_builder_d25o4_168 import (
    ConventionalCommit,
    build_release,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_commit(self) -> None:
        self.assertEqual(
            parse_commit("fix: handle empty input"),
            ConventionalCommit(type="fix", scope=None, subject="handle empty input"),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("Feat(parser): support footers\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support footers")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.conventional)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop legacy endpoint")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Body paragraph.\n"
            "\n"
            "BREAKING CHANGE: config files must now be TOML\n"
            "  instead of INI.\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description, "config files must now be TOML instead of INI."
        )

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed y")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "removed y")

    def test_breaking_text_in_body_is_not_a_footer(self) -> None:
        commit = parse_commit("docs: explain\n\nThis mentions a BREAKING CHANGE: inline.")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Merge branch 'main'",
            "fix:missing space",
            "feat(): empty scope",
            "",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertEqual(commit.type, "")
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message.splitlines()[0] if message else "")


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("v1.2.3", ["feat!: b", "fix: a"]), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", ["chore: x\n\nBREAKING CHANGE: gone"]), "2.0.0"
        )
        self.assertEqual(next_version("1.2.3", ["perf(db): faster"]), "1.2.4")

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.1", ["fix: a"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["feat: a"]), "0.4.2")
        self.assertEqual(next_version("0.4.1", ["feat!: a"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.1", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0"
        )
        self.assertEqual(bump_level("0.4.1", ["feat(api)!: a", "fix: b"]), "minor")

    def test_no_releasable_commits_keeps_version(self) -> None:
        commits = ["docs: readme", "Merge branch 'x'", "chore(ci): pin"]
        self.assertIsNone(bump_level("1.0.0", commits))
        self.assertEqual(next_version("1.0.0", commits), "1.0.0")
        self.assertEqual(next_version("1.0.0", []), "1.0.0")

    def test_invalid_base_version(self) -> None:
        for version in ("1.2", "1.2.3-rc.1", "01.2.3", "latest"):
            with self.subTest(version=version):
                with self.assertRaises(ValueError):
                    next_version(version, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore: tidy",
        "fix(cli): exit code on error",
        "Update README",
        "feat(parser): add footers",
        "feat: add json output",
        "fix: crash on empty file",
        "feat(api)!: remove v1\n\nBREAKING CHANGE: v1 endpoints are gone",
        "docs(readme): usage",
    ]

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("2.0.0", self.COMMITS, date="2026-12-25")
        self.assertEqual(
            notes,
            "## 2.0.0 (2026-12-25)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** remove v1 — v1 endpoints are gone\n"
            "\n"
            "### Features\n"
            "\n"
            "- add json output\n"
            "- **parser:** add footers\n"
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
            "- docs(readme): usage\n",
        )

    def test_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", self.COMMITS),
            render_release_notes("1.0.0", list(reversed(self.COMMITS))),
        )

    def test_empty_sections_omitted(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.1", ["fix: a"]),
            "## 1.0.1\n\n### Bug Fixes\n\n- a\n",
        )
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\nNo changes.\n")


class TestBuildRelease(unittest.TestCase):
    def test_build_release(self) -> None:
        release = build_release("0.9.0", ["feat(ui): dark mode", "fix: typo"])
        self.assertEqual(release.version, "0.9.1")
        self.assertEqual(release.bump, "patch")
        self.assertTrue(release.notes.startswith("## 0.9.1\n\n### Features\n"))


if __name__ == "__main__":
    unittest.main()
