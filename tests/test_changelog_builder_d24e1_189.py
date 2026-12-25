import unittest

from repo_ready.changelog_builder_d24e1_189 import (
    build_release,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.breaking_notes, ())

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(cli): add --json flag")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "cli")
        self.assertEqual(commit.subject, "add --json flag")

    def test_type_is_normalized_to_lowercase(self) -> None:
        self.assertEqual(parse_commit("Feat: shout").type, "feat")

    def test_bang_marks_breaking_with_subject_as_note(self) -> None:
        commit = parse_commit("feat(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.breaking_notes, ("drop v1 endpoints",))

    def test_breaking_change_footer(self) -> None:
        message = (
            "refactor(config): rename options\n"
            "\n"
            "Simplify the configuration loader.\n"
            "\n"
            "Refs: #42\n"
            "BREAKING CHANGE: `timeout` is now `timeout_s`\n"
            "  and is measured in seconds."
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.body, "Simplify the configuration loader.")
        self.assertEqual(
            commit.breaking_notes,
            ("`timeout` is now `timeout_s`\nand is measured in seconds.",),
        )
        self.assertEqual(commit.footers[0], ("Refs", "#42"))

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("output changed",))

    def test_footer_token_in_body_is_not_a_footer(self) -> None:
        commit = parse_commit(
            "fix: tweak\n\nBREAKING CHANGE: not really\n\nJust a closing remark."
        )
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.footers, ())

    def test_non_conventional_commit(self) -> None:
        for message in ("Update README", "feat:missing space", "fix: ", "(cli): no type"):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message.strip())

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        commit = parse_commit("Merge branch main\n\nBREAKING CHANGE: nope")
        self.assertFalse(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_empty_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        cases = [
            (["fix: a"], "1.2.4", "patch"),
            (["perf: a"], "1.2.4", "patch"),
            (["fix: a", "feat: b"], "1.3.0", "minor"),
            (["feat: b", "fix!: c"], "2.0.0", "major"),
            (["chore: x\n\nBREAKING CHANGE: y"], "2.0.0", "major"),
        ]
        for commits, expected, level in cases:
            with self.subTest(commits=commits):
                self.assertEqual(next_version("1.2.3", commits), expected)
                self.assertEqual(bump_level("1.2.3", commits), level)

    def test_pre_1_0_bumps(self) -> None:
        cases = [
            (["fix: a"], "0.4.1", "patch"),
            (["feat: b"], "0.4.1", "patch"),
            (["feat!: c"], "0.5.0", "minor"),
            (["docs: d\n\nBREAKING CHANGE: e"], "0.5.0", "minor"),
        ]
        for commits, expected, level in cases:
            with self.subTest(commits=commits):
                self.assertEqual(next_version("0.4.0", commits), expected)
                self.assertEqual(bump_level("0.4.0", commits), level)

    def test_no_releasable_commits_keeps_version(self) -> None:
        commits = ["docs: readme", "chore(ci): bump", "Update README"]
        self.assertIsNone(bump_level("1.2.3", commits))
        self.assertEqual(next_version("1.2.3", commits), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    COMMITS = [
        "chore: tidy",
        "fix(parser): handle tabs",
        "feat(cli)!: replace --out with --output",
        "Update README",
        "feat: add JSON report",
        "fix: off-by-one\n\nBREAKING CHANGE: indices now start at 1",
    ]

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("2.0.0", self.COMMITS, date="2026-12-25")
        self.assertEqual(
            notes,
            "## 2.0.0 (2026-12-25)\n"
            "\n"
            "### ⚠ BREAKING CHANGES\n"
            "\n"
            "- indices now start at 1\n"
            "- **cli:** replace --out with --output\n"
            "\n"
            "### Features\n"
            "\n"
            "- add JSON report\n"
            "- **cli:** replace --out with --output\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- off-by-one\n"
            "- **parser:** handle tabs\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- chore: tidy\n",
        )

    def test_deterministic_regardless_of_input_order(self) -> None:
        forward = render_release_notes("2.0.0", self.COMMITS)
        backward = render_release_notes("2.0.0", list(reversed(self.COMMITS)))
        self.assertEqual(forward, backward)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", ["fix: a"])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")
        self.assertEqual(render_release_notes("1.0.1", []), "## 1.0.1\n\nNo changes.\n")


class TestBuildRelease(unittest.TestCase):
    def test_combines_version_and_notes(self) -> None:
        release = build_release("0.9.3", ["feat(ui): dark mode", "fix: crash"])
        self.assertEqual(release["version"], "0.9.4")
        self.assertEqual(release["bump"], "patch")
        self.assertTrue(release["notes"].startswith("## 0.9.4\n"))
        self.assertIn("- **ui:** dark mode", release["notes"])


if __name__ == "__main__":
    unittest.main()
