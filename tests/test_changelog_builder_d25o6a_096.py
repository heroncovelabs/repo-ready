import unittest
from dataclasses import FrozenInstanceError

from repo_ready.changelog_builder_d25o6a_096 import (
    SECTIONS,
    ParsedCommit,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self):
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, ParsedCommit("fix", None, "handle empty input", False))
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self):
        commit = parse_commit("feat(api): add pagination")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.subject, "add pagination")
        self.assertFalse(commit.breaking)

    def test_type_is_lower_cased(self):
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_bang_marks_breaking(self):
        commit = parse_commit("refactor(core)!: drop python 3.8")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "core")
        self.assertEqual(commit.breaking_notes, ())

    def test_breaking_change_footer(self):
        message = (
            "feat: new config loader\n"
            "\n"
            "Rewrites the loader.\n"
            "\n"
            "BREAKING CHANGE: the `paths` key is now\n"
            "a list instead of a string\n"
            "Refs: #12\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("the `paths` key is now a list instead of a string",))

    def test_hyphenated_breaking_footer(self):
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed flag --old")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("removed flag --old",))

    def test_breaking_text_in_body_prose_is_ignored(self):
        commit = parse_commit("docs: explain\n\nThis mentions a BREAKING CHANGE: in prose.")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self):
        for message in ("Merge branch 'main'", "feat:missing space", "feat(): empty scope", "fix(a)(b): two"):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertIsNone(commit.type)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.conventional)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message)

    def test_non_conventional_ignores_breaking_footer(self):
        commit = parse_commit("Update stuff\n\nBREAKING CHANGE: nope")
        self.assertFalse(commit.breaking)

    def test_rejects_blank_and_non_string(self):
        with self.assertRaises(ValueError):
            parse_commit("  \n ")
        with self.assertRaises(TypeError):
            parse_commit(None)

    def test_result_is_frozen(self):
        with self.assertRaises(FrozenInstanceError):
            parse_commit("fix: a").subject = "b"


class TestNextVersion(unittest.TestCase):
    def test_bumps_from_stable_version(self):
        cases = [
            (["fix: a"], "1.2.4"),
            (["perf: a"], "1.2.4"),
            (["feat: a", "fix: b"], "1.3.0"),
            (["feat!: a"], "2.0.0"),
            (["fix: a\n\nBREAKING CHANGE: b"], "2.0.0"),
            (["docs: a", "chore: b", "Merge branch"], "1.2.3"),
            ([], "1.2.3"),
        ]
        for commits, expected in cases:
            with self.subTest(commits=commits):
                self.assertEqual(next_version("1.2.3", commits), expected)

    def test_pre_1_0_rules(self):
        self.assertEqual(next_version("0.4.2", ["feat!: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["feat!: a"]), "0.1.0")

    def test_keeps_v_prefix(self):
        self.assertEqual(next_version("v1.0.0", ["feat: a"]), "v1.1.0")

    def test_accepts_parsed_commits(self):
        self.assertEqual(next_version("1.0.0", [parse_commit("fix: a")]), "1.0.1")

    def test_rejects_invalid_base(self):
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "x", None):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore: bump deps",
        "fix(cli): exit code on error",
        "feat(api)!: remove v1 endpoints",
        "feat: add export",
        "Merge pull request #7",
        "fix: typo\n\nBREAKING CHANGE: renamed `--out` to `--output`",
        "docs(readme): usage",
    ]

    def test_grouped_markdown(self):
        expected = (
            "## 2.0.0 (2026-12-25)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- renamed `--out` to `--output`\n"
            "- **api:** remove v1 endpoints\n"
            "\n"
            "### Features\n"
            "\n"
            "- add export\n"
            "- **api:** remove v1 endpoints\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- typo\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Merge pull request #7\n"
            "- **chore:** bump deps\n"
            "- **docs(readme):** usage\n"
        )
        self.assertEqual(render_release_notes("2.0.0", self.COMMITS, date="2026-12-25"), expected)

    def test_section_order(self):
        notes = render_release_notes("2.0.0", self.COMMITS)
        positions = [notes.index(f"### {title}") for title in SECTIONS]
        self.assertEqual(positions, sorted(positions))

    def test_deterministic_regardless_of_order(self):
        forward = render_release_notes("2.0.0", self.COMMITS)
        self.assertEqual(forward, render_release_notes("2.0.0", list(reversed(self.COMMITS))))
        self.assertEqual(forward, render_release_notes("2.0.0", self.COMMITS))

    def test_omits_empty_sections(self):
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self):
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
