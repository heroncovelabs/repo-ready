import unittest

from repo_ready.changelog_builder_d26o7c_144 import (
    ConventionalCommit,
    build_release,
    determine_bump,
    next_version,
    parse_commit,
    render_release_notes,
)


class ParseCommitTests(unittest.TestCase):
    def test_simple_commit(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(
            commit,
            ConventionalCommit(type="fix", scope=None, subject="handle empty input"),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: add thing").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.breaking_description, "drop v1 endpoints")

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Rewrites the loader.\n"
            "\n"
            "BREAKING CHANGE: the `paths` key is now\n"
            "  required in every config file\n"
            "Refs: #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description,
            "the `paths` key is now required in every config file",
        )

    def test_hyphenated_breaking_footer_with_crlf(self) -> None:
        commit = parse_commit("fix: x\r\n\r\nBREAKING-CHANGE: removed y\r\n")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "removed y")

    def test_lowercase_footer_is_not_breaking(self) -> None:
        self.assertFalse(parse_commit("fix: x\n\nbreaking change: no").breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "feat:missing space",
            "feat(): empty scope",
            "Merge branch 'main' into dev",
            "",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertEqual(commit.type, "")
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
        self.assertEqual(parse_commit("Update README\n\nbody").subject, "Update README")


class NextVersionTests(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["perf: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: b", "fix: a"]), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", ["chore: x\n\nBREAKING CHANGE: y"]), "2.0.0"
        )

    def test_no_release_worthy_commits(self) -> None:
        commits = ["docs: typo", "chore(deps): bump", "Update README"]
        self.assertIsNone(determine_bump(commits))
        self.assertEqual(next_version("1.2.3", commits), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.7", ["feat(api)!: rename"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.7", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0"
        )

    def test_pre_1_0_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.7", ["feat: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.7", ["fix: a"]), "0.4.8")
        self.assertEqual(next_version("0.0.1", ["fix: a"]), "0.0.2")

    def test_v_prefix_and_invalid_base(self) -> None:
        self.assertEqual(next_version("v1.0.0", ["fix: a"]), "1.0.1")
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "abc"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, [])


class RenderReleaseNotesTests(unittest.TestCase):
    COMMITS = [
        "chore: tidy",
        "fix(cli): exit code on error",
        "Update README",
        "feat: add --json flag",
        "feat(api)!: drop v1",
        "docs(guide): explain flags",
        "fix: crash\n\nBREAKING CHANGE: config format changed",
        "feat(cli): colors",
    ]

    def test_grouped_order(self) -> None:
        expected = (
            "## 2.0.0 (2026-01-02)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** drop v1\n"
            "- config format changed\n"
            "\n"
            "### Features\n"
            "\n"
            "- add --json flag\n"
            "- **cli:** colors\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- chore: tidy\n"
            "- Update README\n"
            "- docs: **guide:** explain flags\n"
        )
        notes = render_release_notes("2.0.0", self.COMMITS, date="2026-01-02")
        self.assertEqual(notes, expected)

    def test_deterministic_and_accepts_parsed_commits(self) -> None:
        parsed = [parse_commit(message) for message in self.COMMITS]
        self.assertEqual(
            render_release_notes("2.0.0", self.COMMITS),
            render_release_notes("2.0.0", parsed),
        )

    def test_empty_sections_omitted(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.1", ["fix: a"]),
            "## 1.0.1\n\n### Bug Fixes\n\n- a\n",
        )
        self.assertEqual(
            render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n"
        )


class BuildReleaseTests(unittest.TestCase):
    def test_build_release_pre_1_0(self) -> None:
        release = build_release("0.4.0", ["feat!: new api", "fix: bug"])
        self.assertEqual(release.version, "0.5.0")
        self.assertEqual(release.bump, "major")
        self.assertTrue(release.notes.startswith("## 0.5.0\n"))
        self.assertIn("### Breaking Changes\n\n- new api\n", release.notes)


if __name__ == "__main__":
    unittest.main()
