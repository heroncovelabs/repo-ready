import unittest

from repo_ready.changelog_builder_m23_a02 import (
    build_release,
    bump_kind,
    next_version,
    parse_commit,
    render_release_notes,
)


def _parse_all(*messages: str):
    return [parse_commit(message) for message in messages]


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
        commit = parse_commit("Feat(cli): add --json flag\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "cli")
        self.assertEqual(commit.subject, "add --json flag")
        self.assertFalse(commit.breaking)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.breaking_notes, ())

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Explains the change.\n"
            "\n"
            "Refs: #12\n"
            "BREAKING CHANGE: config files must now be TOML\n"
            "and live in the project root.\n"
            "Reviewed-by: someone"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_notes,
            ("config files must now be TOML and live in the project root.",),
        )

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: renamed option")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("renamed option",))

    def test_breaking_text_in_body_is_not_a_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nThis mentions BREAKING CHANGE: inline.")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "Merge branch 'main' into feature",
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

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        commit = parse_commit("Rewrite everything\n\nBREAKING CHANGE: all of it")
        self.assertFalse(commit.conventional)
        self.assertFalse(commit.breaking)


class TestNextVersion(unittest.TestCase):
    def test_bump_kinds(self) -> None:
        self.assertIsNone(bump_kind(_parse_all("docs: typo", "Update README")))
        self.assertEqual(bump_kind(_parse_all("docs: typo", "perf: faster")), "patch")
        self.assertEqual(bump_kind(_parse_all("fix: a", "feat: b")), "minor")
        self.assertEqual(bump_kind(_parse_all("feat: b", "fix!: a")), "major")

    def test_post_1_0_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", _parse_all("fix: a")), "1.2.4")
        self.assertEqual(next_version("1.2.3", _parse_all("fix: a", "feat: b")), "1.3.0")
        self.assertEqual(
            next_version("v1.2.3", _parse_all("feat: b\n\nBREAKING CHANGE: gone")),
            "2.0.0",
        )

    def test_no_releasable_changes_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", _parse_all("chore: deps", "WIP")), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.0", _parse_all("fix: a")), "0.4.1")
        self.assertEqual(next_version("0.4.1", _parse_all("feat: b")), "0.5.0")
        self.assertEqual(next_version("0.4.1", _parse_all("feat!: b")), "0.5.0")
        self.assertEqual(
            next_version("0.0.3", _parse_all("fix: a\n\nBREAKING CHANGE: x")), "0.1.0"
        )

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "1.2.3-rc.1", "01.2.3", "latest"):
            with self.subTest(base=base):
                with self.assertRaises(ValueError):
                    next_version(base, [])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = (
        "chore(deps): bump pyyaml",
        "fix(parser): handle tabs",
        "Update README",
        "feat(cli): add --json flag",
        "feat: support globs",
        "refactor(api)!: drop v1 endpoints",
        "fix: crash on empty file\n\nBREAKING CHANGE: empty files now error",
        "docs: clarify usage",
    )

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes(
            "2.0.0", _parse_all(*self.MESSAGES), date="2026-12-24"
        )
        expected = (
            "## 2.0.0 (2026-12-24)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **fix:** crash on empty file\n"
            "  - empty files now error\n"
            "- **refactor(api):** drop v1 endpoints\n"
            "\n"
            "### Features\n"
            "\n"
            "- support globs\n"
            "- **cli:** add --json flag\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **parser:** handle tabs\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- **docs:** clarify usage\n"
            "- Update README\n"
            "- **chore(deps):** bump pyyaml\n"
        )
        self.assertEqual(notes, expected)

    def test_output_independent_of_input_order(self) -> None:
        forward = render_release_notes("1.0.0", _parse_all(*self.MESSAGES))
        backward = render_release_notes("1.0.0", _parse_all(*reversed(self.MESSAGES)))
        self.assertEqual(forward, backward)

    def test_empty_sections_are_omitted(self) -> None:
        notes = render_release_notes("1.0.1", _parse_all("fix: a"))
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")
        self.assertEqual(render_release_notes("1.0.1", []), "## 1.0.1\n\n_No changes._\n")


class TestBuildRelease(unittest.TestCase):
    def test_build_release(self) -> None:
        release = build_release("0.4.0", ["feat(core)!: new engine", "fix: typo"])
        self.assertEqual(release.version, "0.5.0")
        self.assertTrue(release.notes.startswith("## 0.5.0\n\n### Breaking Changes\n"))
        self.assertIn("- **feat(core):** new engine", release.notes)
        self.assertIn("### Bug Fixes\n\n- typo\n", release.notes)


if __name__ == "__main__":
    unittest.main()
