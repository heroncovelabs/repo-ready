import unittest

from repo_ready.changelog_builder_d26o7a_068 import (
    Commit,
    build_release,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


def _commits(*messages: str) -> list[Commit]:
    return [parse_commit(message) for message in messages]


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, Commit(subject="handle empty input", type="fix"))
        self.assertTrue(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(cli): add --json flag")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "cli")
        self.assertEqual(commit.subject, "add --json flag")

    def test_type_is_normalised_to_lowercase(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        commit = parse_commit(
            "feat: new config loader\n\n"
            "Rewrites the loader.\n\n"
            "BREAKING CHANGE: config files must be TOML\n"
            "and live in the project root.\n"
            "Refs: #42"
        )
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "config files must be TOML and live in the project root.")

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output format changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "output format changed")

    def test_breaking_text_in_body_is_not_a_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nThis mentions BREAKING CHANGE: inline only.")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in ("Update README", "fix:missing space", "feat(): empty scope", "WIP", ""):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertFalse(commit.breaking)
        self.assertEqual(parse_commit("Update README\n\nmore").subject, "Update README")

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        commit = parse_commit("Merge branch main\n\nBREAKING CHANGE: nope")
        self.assertFalse(commit.breaking)


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", _commits("fix: a")), "1.2.4")
        self.assertEqual(next_version("1.2.3", _commits("perf: a")), "1.2.4")
        self.assertEqual(next_version("1.2.3", _commits("fix: a", "feat: b")), "1.3.0")
        self.assertEqual(next_version("1.2.3", _commits("feat: b", "chore!: c")), "2.0.0")
        self.assertEqual(next_version("1.2.3", _commits("fix: a\n\nBREAKING CHANGE: x")), "2.0.0")

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", _commits("fix: a")), "0.4.3")
        self.assertEqual(next_version("0.4.2", _commits("feat: a")), "0.4.3")
        self.assertEqual(next_version("0.4.2", _commits("feat!: a")), "0.5.0")
        self.assertEqual(next_version("0.4.2", _commits("fix: a\n\nBREAKING CHANGE: x")), "0.5.0")
        self.assertEqual(next_version("0.0.1", _commits("feat(api)!: a")), "0.1.0")

    def test_no_releasable_commits_keeps_version(self) -> None:
        commits = _commits("docs: readme", "chore(ci): bump", "Update stuff")
        self.assertIsNone(bump_level(commits, "1.0.0"))
        self.assertEqual(next_version("1.0.0", commits), "1.0.0")
        self.assertEqual(next_version("1.0.0", []), "1.0.0")

    def test_v_prefix_is_preserved(self) -> None:
        self.assertEqual(next_version("v2.0.0", _commits("feat: a")), "v2.1.0")

    def test_invalid_base_version(self) -> None:
        for version in ("1.2", "01.2.3", "1.2.3-rc.1", "latest"):
            with self.subTest(version=version):
                with self.assertRaises(ValueError):
                    next_version(version, [])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = (
        "docs: update guide",
        "fix(parser): handle tabs",
        "feat(cli): add --json flag",
        "Bump dependencies",
        "feat: add plugin hooks",
        "feat(api)!: remove legacy routes",
        "fix: crash on empty file\n\nBREAKING CHANGE: empty files now raise",
    )

    def test_grouped_ordered_markdown(self) -> None:
        notes = render_release_notes("2.0.0", _commits(*self.MESSAGES), date="2026-12-26")
        self.assertEqual(
            notes,
            "## 2.0.0 - 2026-12-26\n\n"
            "### Breaking Changes\n\n"
            "- **api:** remove legacy routes\n"
            "- crash on empty file\n"
            "  empty files now raise\n\n"
            "### Features\n\n"
            "- **cli:** add --json flag\n"
            "- add plugin hooks\n\n"
            "### Bug Fixes\n\n"
            "- **parser:** handle tabs\n\n"
            "### Other Changes\n\n"
            "- Bump dependencies\n"
            "- docs: update guide\n",
        )

    def test_output_is_independent_of_commit_order(self) -> None:
        forward = render_release_notes("1.0.0", _commits(*self.MESSAGES))
        backward = render_release_notes("1.0.0", _commits(*reversed(self.MESSAGES)))
        self.assertEqual(forward, backward)

    def test_empty_groups_are_omitted(self) -> None:
        notes = render_release_notes("1.0.1", _commits("fix: a"))
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\nNo notable changes.\n")


class TestBuildRelease(unittest.TestCase):
    def test_end_to_end_pre_1_0(self) -> None:
        release = build_release("0.3.1", ["feat(core): new engine", "fix: typo"])
        self.assertEqual(release.version, "0.3.2")
        self.assertEqual(release.bump, "patch")
        self.assertTrue(release.notes.startswith("## 0.3.2\n\n### Features\n\n- **core:** new engine\n"))

    def test_end_to_end_breaking_footer(self) -> None:
        release = build_release("1.4.0", ["refactor: rework\n\nBREAKING CHANGE: new API"])
        self.assertEqual(release.version, "2.0.0")
        self.assertEqual(release.bump, "major")
        self.assertIn("### Breaking Changes\n\n- rework\n  new API\n", release.notes)


if __name__ == "__main__":
    unittest.main()
