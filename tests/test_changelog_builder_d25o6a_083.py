import unittest
from dataclasses import FrozenInstanceError

from repo_ready.changelog_builder_d25o6a_083 import (
    SECTIONS,
    Commit,
    build_release,
    next_version,
    parse_commit,
    render_release_notes,
)


def _commits(*messages):
    return [parse_commit(message) for message in messages]


class ParseCommitTests(unittest.TestCase):
    def test_simple_header(self):
        commit = parse_commit("feat: add login")
        self.assertEqual(commit, Commit(type="feat", scope=None, subject="add login"))
        self.assertTrue(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_scoped_commit(self):
        commit = parse_commit("fix(parser): handle empty input\n\nLonger body.")
        self.assertEqual(commit.type, "fix")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "handle empty input")

    def test_type_is_lowercased(self):
        self.assertEqual(parse_commit("Feat(ui): dark mode").type, "feat")

    def test_bang_marks_breaking_with_subject_as_note(self):
        commit = parse_commit("feat(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.breaking_note, "drop v1 endpoints")

    def test_breaking_change_footer(self):
        commit = parse_commit(
            "refactor: rework config\n\nBody text.\n\nBREAKING CHANGE: config keys renamed"
        )
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.type, "refactor")
        self.assertEqual(commit.breaking_note, "config keys renamed")

    def test_hyphenated_breaking_change_footer(self):
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output format changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "output format changed")

    def test_footer_note_wins_over_bang_subject(self):
        commit = parse_commit("feat!: new engine\n\nBREAKING CHANGE: plugins must be rebuilt")
        self.assertEqual(commit.breaking_note, "plugins must be rebuilt")

    def test_breaking_change_in_header_is_not_a_footer(self):
        commit = parse_commit("docs: explain BREAKING CHANGE: usage")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self):
        for message in ("Update README", "feat add thing", "feat:missing space", "fix(): x", ""):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message.strip())

    def test_non_conventional_ignores_breaking_footer(self):
        commit = parse_commit("Merge branch main\n\nBREAKING CHANGE: nope")
        self.assertFalse(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_rejects_non_string(self):
        with self.assertRaises(TypeError):
            parse_commit(None)

    def test_commit_is_frozen(self):
        with self.assertRaises(FrozenInstanceError):
            parse_commit("feat: x").subject = "y"


class NextVersionTests(unittest.TestCase):
    def test_major_minor_patch_bumps(self):
        self.assertEqual(next_version("1.2.3", _commits("fix: a")), "1.2.4")
        self.assertEqual(next_version("1.2.3", _commits("fix: a", "feat: b")), "1.3.0")
        self.assertEqual(next_version("1.2.3", _commits("feat: b", "feat!: c")), "2.0.0")

    def test_breaking_footer_bumps_major(self):
        commits = _commits("chore: deps\n\nBREAKING CHANGE: node 20 required")
        self.assertEqual(next_version("1.2.3", commits), "2.0.0")

    def test_no_releasable_commits_keeps_version(self):
        commits = _commits("docs: typo", "chore(ci): cache", "Update README")
        self.assertEqual(next_version("1.2.3", commits), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_0_breaking_bumps_minor(self):
        self.assertEqual(next_version("0.4.2", _commits("feat!: redesign")), "0.5.0")
        commits = _commits("fix: x\n\nBREAKING CHANGE: y")
        self.assertEqual(next_version("0.0.3", commits), "0.1.0")

    def test_pre_1_0_feature_and_fix(self):
        self.assertEqual(next_version("0.4.2", _commits("feat: thing")), "0.5.0")
        self.assertEqual(next_version("0.4.2", _commits("fix: thing")), "0.4.3")

    def test_leading_v_is_accepted(self):
        self.assertEqual(next_version("v1.0.0", _commits("fix: a")), "1.0.1")

    def test_invalid_base_version(self):
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest", None):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, [])


class RenderReleaseNotesTests(unittest.TestCase):
    MESSAGES = (
        "Update README",
        "fix(cli): exit code on error",
        "docs(api): document limits",
        "feat(ui): dark mode",
        "feat!: remove legacy flag",
        "fix: crash on start",
        "perf: faster parse\n\nBREAKING CHANGE: cache format changed",
        "feat(api): pagination",
    )

    def test_sections_and_entries(self):
        notes = render_release_notes("2.0.0", _commits(*self.MESSAGES), date="2026-01-31")
        self.assertEqual(
            notes,
            "## 2.0.0 (2026-01-31)\n"
            "\n### Breaking Changes\n\n"
            "- cache format changed\n"
            "- remove legacy flag\n"
            "\n### Features\n\n"
            "- **api:** pagination\n"
            "- **ui:** dark mode\n"
            "\n### Bug Fixes\n\n"
            "- **cli:** exit code on error\n"
            "- crash on start\n"
            "\n### Other Changes\n\n"
            "- **docs(api):** document limits\n"
            "- Update README\n",
        )

    def test_section_order_matches_sections(self):
        notes = render_release_notes("2.0.0", _commits(*self.MESSAGES))
        positions = [notes.index(f"### {section}") for section in SECTIONS]
        self.assertEqual(positions, sorted(positions))

    def test_output_is_independent_of_commit_order(self):
        forward = render_release_notes("2.0.0", _commits(*self.MESSAGES))
        backward = render_release_notes("2.0.0", _commits(*reversed(self.MESSAGES)))
        self.assertEqual(forward, backward)

    def test_empty_sections_are_omitted(self):
        notes = render_release_notes("1.0.1", _commits("fix(db): close pool"))
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- **db:** close pool\n")

    def test_no_commits(self):
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\nNo notable changes.\n")


class BuildReleaseTests(unittest.TestCase):
    def test_builds_version_and_notes(self):
        version, notes = build_release("0.4.0", ["feat(core): plugins", "chore: bump"])
        self.assertEqual(version, "0.5.0")
        self.assertEqual(
            notes,
            "## 0.5.0\n\n### Features\n\n- **core:** plugins\n"
            "\n### Other Changes\n\n- **chore:** bump\n",
        )


if __name__ == "__main__":
    unittest.main()
