import unittest

from repo_ready.changelog_builder_d25o6a_068 import (
    MAJOR,
    MINOR,
    PATCH,
    Commit,
    build_release,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


class ParseCommitTest(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        self.assertEqual(
            parse_commit("fix: handle empty input"),
            Commit(
                type="fix",
                scope=None,
                subject="handle empty input",
                breaking=False,
                breaking_note=None,
                conventional=True,
            ),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("Feat(parser): support tables\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support tables")
        self.assertFalse(commit.breaking)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Body paragraph.\n"
            "\n"
            "BREAKING CHANGE: the YAML config\n"
            "is no longer read\n"
            "Refs: #12\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "the YAML config is no longer read")

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: rename flag\n\nBREAKING-CHANGE: --old is now --new")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "--old is now --new")

    def test_breaking_text_in_body_is_not_a_footer(self) -> None:
        commit = parse_commit("docs: explain BREAKING CHANGE: usage\n\nmention BREAKING CHANGE: here")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commit(self) -> None:
        for message in ("Update README", "feat:missing space", "fix(): empty scope", ""):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertEqual(commit.type, "")
                self.assertEqual(commit.subject, message)
                self.assertFalse(commit.breaking)

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        commit = parse_commit("Merge branch 'main'\n\nBREAKING CHANGE: nope")
        self.assertFalse(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class NextVersionTest(unittest.TestCase):
    def test_bump_levels(self) -> None:
        cases = [
            (["fix: a"], "1.2.3", "1.2.4"),
            (["fix: a", "feat: b"], "1.2.3", "1.3.0"),
            (["feat: b", "fix!: c"], "1.2.3", "2.0.0"),
            (["fix: a\n\nBREAKING CHANGE: gone"], "1.2.3", "2.0.0"),
            (["docs: a", "chore(deps): b", "Update README"], "1.2.3", "1.2.3"),
            ([], "1.2.3", "1.2.3"),
        ]
        for messages, base, expected in cases:
            with self.subTest(messages=messages):
                self.assertEqual(next_version(base, messages), expected)

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: rewrite"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: x\n\nBREAKING CHANGE: y"]), "0.5.0")

    def test_pre_1_0_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: add"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: repair"]), "0.4.3")
        self.assertEqual(next_version("0.0.1", ["fix: repair"]), "0.0.2")

    def test_v_prefix_is_preserved(self) -> None:
        self.assertEqual(next_version("v1.0.0", ["feat: x"]), "v1.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "01.2.3", "1.2.3-rc.1", "latest", ""):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, ["fix: a"])

    def test_bump_level(self) -> None:
        self.assertEqual(bump_level([parse_commit("fix: a")]), PATCH)
        self.assertEqual(bump_level([parse_commit("feat: a")]), MINOR)
        self.assertEqual(bump_level([parse_commit("perf!: a")]), MAJOR)
        self.assertIsNone(bump_level([parse_commit("chore: a")]))


class ReleaseNotesTest(unittest.TestCase):
    MESSAGES = [
        "chore: tidy",
        "fix(cli): exit code on error",
        "Update README",
        "feat(api): add search",
        "feat: export csv",
        "refactor(core)!: remove legacy mode",
        "fix: crash on empty file\n\nBREAKING CHANGE: empty files now raise",
    ]

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("2.0.0", [parse_commit(m) for m in self.MESSAGES], date="2026-12-25")
        self.assertEqual(
            notes,
            "## 2.0.0 (2026-12-25)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- crash on empty file (empty files now raise)\n"
            "- **core:** remove legacy mode\n"
            "\n"
            "### Features\n"
            "\n"
            "- export csv\n"
            "- **api:** add search\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- chore: tidy\n",
        )

    def test_deterministic_regardless_of_input_order(self) -> None:
        forward = render_release_notes("1.0.0", [parse_commit(m) for m in self.MESSAGES])
        backward = render_release_notes("1.0.0", [parse_commit(m) for m in reversed(self.MESSAGES)])
        self.assertEqual(forward, backward)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", [parse_commit("fix: a")])
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


class BuildReleaseTest(unittest.TestCase):
    def test_build_release(self) -> None:
        release = build_release("1.4.0", ["feat(ui): dark mode", "fix: typo"])
        self.assertEqual(release.version, "1.5.0")
        self.assertEqual(release.bump, MINOR)
        self.assertTrue(release.notes.startswith("## 1.5.0\n"))
        self.assertIn("- **ui:** dark mode", release.notes)

    def test_build_release_pre_1_0_reports_applied_bump(self) -> None:
        release = build_release("0.9.1", ["feat!: new api"])
        self.assertEqual(release.version, "0.10.0")
        self.assertEqual(release.bump, MINOR)
        self.assertIn("### Breaking Changes", release.notes)


if __name__ == "__main__":
    unittest.main()
