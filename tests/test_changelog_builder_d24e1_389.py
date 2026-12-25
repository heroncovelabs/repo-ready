import unittest

from repo_ready.changelog_builder_d24e1_389 import (
    ConventionalCommit,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_commit(self) -> None:
        commit = parse_commit("feat: add login")
        self.assertEqual(commit, ConventionalCommit("feat", None, "add login"))
        self.assertTrue(commit.is_conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("Fix(api): handle empty payload\n\nLonger body.")
        self.assertEqual(commit.type, "fix")
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.subject, "handle empty payload")
        self.assertFalse(commit.breaking)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(core)!: drop python 3.10")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "core")
        self.assertEqual(commit.breaking_notes, ())

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Body text.\n"
            "\n"
            "Reviewed-by: Alice\n"
            "BREAKING CHANGE: the `legacy` key\n"
            "  is no longer read\n"
            "Refs #42\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("the `legacy` key is no longer read",))

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed flag")
        self.assertEqual(commit.breaking_notes, ("removed flag",))

    def test_lowercase_footer_is_not_breaking(self) -> None:
        commit = parse_commit("fix: x\n\nbreaking change: nope")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commit(self) -> None:
        for message in ("Update README", "feat:missing space", "fix(): ", "Merge branch 'main'"):
            with self.subTest(message=message):
                commit = parse_commit(message + "\n\nBREAKING CHANGE: ignored")
                self.assertIsNone(commit.type)
                self.assertFalse(commit.is_conventional)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message.strip())

    def test_crlf_line_endings(self) -> None:
        commit = parse_commit("feat(ui): dark mode\r\n\r\nBREAKING CHANGE: new theme API\r\n")
        self.assertEqual(commit.subject, "dark mode")
        self.assertEqual(commit.breaking_notes, ("new theme API",))


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertEqual(bump_level(["docs: typo"]), None)
        self.assertEqual(bump_level(["fix: a", "docs: b"]), "patch")
        self.assertEqual(bump_level(["fix: a", "feat: b"]), "minor")
        self.assertEqual(bump_level(["feat: a", "chore!: b"]), "major")

    def test_stable_versions(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["perf: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["feat: a", "fix: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: b"]), "2.0.0")
        self.assertEqual(next_version("v1.2.3", ["feat(x)!: a"]), "2.0.0")

    def test_no_releasable_changes(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "Update README"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["feat!: a"]), "0.1.0")

    def test_accepts_parsed_commits(self) -> None:
        self.assertEqual(next_version("1.0.0", [parse_commit("feat: a")]), "1.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "1.2.3-rc.1", "01.2.3", "latest"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "docs: update guide",
        "fix(cli): exit code on error",
        "Update README",
        "feat(api): add pagination",
        "feat!: drop legacy endpoint",
        "chore(deps): bump lib\n\nBREAKING CHANGE: requires lib 2\nBREAKING CHANGE: config moved",
        "feat: add search",
        "perf: faster parse",
    ]

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("1.0.0", self.COMMITS, date="2026-12-25")
        self.assertEqual(
            notes,
            "## 1.0.0 - 2026-12-25\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **deps:** config moved\n"
            "- **deps:** requires lib 2\n"
            "- drop legacy endpoint\n"
            "\n"
            "### Features\n"
            "\n"
            "- **api:** add pagination\n"
            "- add search\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "- faster parse\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- docs: update guide\n",
        )

    def test_deterministic_regardless_of_order(self) -> None:
        forward = render_release_notes("1.0.0", self.COMMITS)
        backward = render_release_notes("1.0.0", list(reversed(self.COMMITS)))
        self.assertEqual(forward, backward)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("0.1.1", ["fix: a"])
        self.assertEqual(notes, "## 0.1.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("0.1.0", []), "## 0.1.0\n\nNo changes.\n")


if __name__ == "__main__":
    unittest.main()
