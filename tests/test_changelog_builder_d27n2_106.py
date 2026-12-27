import unittest

from repo_ready.changelog_builder_d27n2_106 import (
    MAJOR,
    MINOR,
    PATCH,
    Commit,
    Release,
    build_release,
    determine_bump,
    next_version,
    parse_commit,
    parse_commits,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_header(self) -> None:
        self.assertEqual(parse_commit("fix: handle empty input"), Commit("fix", "handle empty input"))

    def test_scoped_commit(self) -> None:
        commit = parse_commit("Feat(cli): add --json flag\n\nLonger body text.")
        self.assertEqual(commit, Commit("feat", "add --json flag", scope="cli"))

    def test_blank_scope_is_none(self) -> None:
        self.assertIsNone(parse_commit("docs( ): tidy").scope)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop legacy endpoint")
        self.assertEqual(commit, Commit("refactor", "drop legacy endpoint", scope="api", breaking=True))

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Rewrites the loader.\n"
            "\n"
            "Refs: #12\n"
            "BREAKING CHANGE: config keys are now\n"
            "case-sensitive\n"
            "Reviewed-by: someone\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("config keys are now case-sensitive",))

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed y")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("removed y",))

    def test_breaking_text_in_header_is_not_a_footer(self) -> None:
        commit = parse_commit("docs: explain BREAKING CHANGE: usage")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in ("Merge branch 'main'", "update stuff", "fix:missing space", "feat(x: bad", ""):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertEqual(commit.subject, message)
                self.assertEqual(commit.group, "Other Changes")

    def test_parse_commits_skips_blank_messages(self) -> None:
        self.assertEqual(parse_commits(["chore: a", "  ", "b"]), [Commit("chore", "a"), Commit(None, "b")])


class TestNextVersion(unittest.TestCase):
    def bump(self, base: str, *messages: str) -> str:
        return next_version(base, parse_commits(messages))

    def test_stable_bumps(self) -> None:
        self.assertEqual(self.bump("1.2.3", "fix: a"), "1.2.4")
        self.assertEqual(self.bump("1.2.3", "perf: a"), "1.2.4")
        self.assertEqual(self.bump("1.2.3", "fix: a", "feat: b"), "1.3.0")
        self.assertEqual(self.bump("1.2.3", "feat: b", "chore!: c"), "2.0.0")
        self.assertEqual(self.bump("v1.2.3", "fix: a\n\nBREAKING CHANGE: gone"), "2.0.0")

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(self.bump("0.4.2", "fix: a"), "0.4.3")
        self.assertEqual(self.bump("0.4.2", "feat: a"), "0.4.3")
        self.assertEqual(self.bump("0.4.2", "feat!: a"), "0.5.0")
        self.assertEqual(self.bump("0.4.2", "fix: a\n\nBREAKING CHANGE: b"), "0.5.0")
        self.assertEqual(self.bump("0.0.1", "feat(api)!: a"), "0.1.0")

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(self.bump("1.2.3", "chore: a", "docs: b", "random message"), "1.2.3")
        self.assertEqual(self.bump("0.1.0"), "0.1.0")

    def test_determine_bump(self) -> None:
        commits = parse_commits(["fix: a", "feat: b"])
        self.assertEqual(determine_bump(commits), MINOR)
        self.assertEqual(determine_bump(commits, pre_1_0=True), PATCH)
        self.assertEqual(determine_bump(parse_commits(["x!: y"])), MAJOR)
        self.assertIsNone(determine_bump([]))

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "1.2.3-rc.1", "01.2.3", "abc"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, [])


MESSAGES = [
    "chore: bump tooling",
    "fix(scan): handle symlinks",
    "feat: support workspaces",
    "Merge pull request #7",
    "feat(cli)!: rename --out to --output",
    "fix: correct exit code",
    "feat(api): add search\n\nBREAKING CHANGE: search requires a query",
    "feat(cli): add --json flag",
]

EXPECTED_NOTES = """\
## 2.0.0 (2026-12-27)

### Breaking Changes

- **api:** search requires a query
- **cli:** rename --out to --output

### Features

- **cli:** add --json flag
- support workspaces

### Fixes

- **scan:** handle symlinks
- correct exit code

### Other Changes

- Merge pull request #7
- bump tooling
"""


class TestReleaseNotes(unittest.TestCase):
    def test_grouped_markdown(self) -> None:
        commits = parse_commits(MESSAGES)
        self.assertEqual(render_release_notes("2.0.0", commits, date="2026-12-27"), EXPECTED_NOTES)

    def test_output_is_independent_of_commit_order(self) -> None:
        forward = render_release_notes("1.0.0", parse_commits(MESSAGES))
        backward = render_release_notes("1.0.0", parse_commits(reversed(MESSAGES)))
        self.assertEqual(forward, backward)

    def test_empty_groups_are_omitted(self) -> None:
        notes = render_release_notes("0.1.1", parse_commits(["fix: a"]))
        self.assertEqual(notes, "## 0.1.1\n\n### Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")

    def test_build_release(self) -> None:
        release = build_release("1.4.0", MESSAGES, date="2026-12-27")
        self.assertEqual(release, Release(version="2.0.0", bump=MAJOR, notes=EXPECTED_NOTES))

    def test_build_release_pre_1_0(self) -> None:
        release = build_release("0.3.1", ["feat(cli): add flag", "fix: typo"])
        self.assertEqual(release.version, "0.3.2")
        self.assertEqual(release.bump, PATCH)
        self.assertIn("### Features\n\n- **cli:** add flag", release.notes)


if __name__ == "__main__":
    unittest.main()
