import unittest

from repo_ready.changelog_builder_d25o6a_056 import (
    ConventionalCommit,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(
            commit,
            ConventionalCommit(subject="handle empty input", type="fix", conventional=True),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertFalse(commit.breaking)

    def test_breaking_bang(self) -> None:
        commit = parse_commit("refactor(api)!: drop legacy endpoint")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_description)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n\n"
            "Rewrites the loader.\n\n"
            "BREAKING CHANGE: config files must be YAML\n"
            "Refs: #12"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "config files must be YAML")
        self.assertEqual(commit.subject, "new config format")

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: y changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "y changed")

    def test_footer_text_in_subject_is_not_breaking(self) -> None:
        self.assertFalse(parse_commit("docs: explain BREAKING CHANGE: usage").breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FEAT: shout").type, "feat")

    def test_non_conventional_commit(self) -> None:
        for message in ("Merge branch 'main'", "fix missing colon", "feat:no space"):
            with self.subTest(message=message):
                commit = parse_commit(message + "\n\nbody")
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message)

    def test_empty_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")


class TestNextVersion(unittest.TestCase):
    def test_patch_bump(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "docs: b"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["perf: faster"]), "1.2.4")

    def test_minor_bump(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat(ui): b"]), "1.3.0")

    def test_major_bump_from_bang(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat!: b", "fix: a"]), "2.0.0")

    def test_major_bump_from_footer(self) -> None:
        commits = ["chore: deps\n\nBREAKING CHANGE: requires Python 3.11"]
        self.assertEqual(next_version("1.2.3", commits), "2.0.0")

    def test_zero_major_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: new api"]), "0.5.0")
        commits = ["fix: x\n\nBREAKING CHANGE: removed y"]
        self.assertEqual(next_version("0.4.2", commits), "0.5.0")

    def test_zero_major_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: thing"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: thing"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["fix: thing"]), "0.0.2")

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "Update README"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "fix(cli): exit code on error",
        "Update README",
        "feat: add export",
        "chore: bump deps",
        "feat(api)!: rename endpoints",
        "fix: crash on empty file\n\nBREAKING CHANGE: empty files now raise",
        "feat(cli): add --json",
    ]

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0 - 2026-12-25\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- empty files now raise\n"
            "- **api:** rename endpoints\n"
            "\n"
            "### Features\n"
            "\n"
            "- add export\n"
            "- **cli:** add --json\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- bump deps\n"
        )
        self.assertEqual(
            render_release_notes("2.0.0", self.COMMITS, date="2026-12-25"), expected
        )

    def test_deterministic_regardless_of_order(self) -> None:
        forward = render_release_notes("2.0.0", self.COMMITS)
        backward = render_release_notes("2.0.0", list(reversed(self.COMMITS)))
        self.assertEqual(forward, backward)

    def test_empty_sections_omitted(self) -> None:
        self.assertEqual(
            render_release_notes("0.1.1", ["fix(io): close handle"]),
            "## 0.1.1\n\n### Bug Fixes\n\n- **io:** close handle\n",
        )


if __name__ == "__main__":
    unittest.main()
