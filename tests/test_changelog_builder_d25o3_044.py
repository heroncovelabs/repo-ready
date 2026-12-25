import unittest

from repo_ready.changelog_builder_d25o3_044 import (
    Commit,
    build_release,
    bump_level,
    next_version,
    parse_commit,
    render_release_notes,
)


def commits(*messages: str) -> list[Commit]:
    return [parse_commit(message) for message in messages]


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        commit = parse_commit("feat: add login")
        self.assertEqual(commit, Commit(subject="add login", type="feat"))
        self.assertTrue(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("fix(parser): handle empty input")
        self.assertEqual(commit.type, "fix")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "handle empty input")

    def test_type_is_normalized_to_lowercase(self) -> None:
        self.assertEqual(parse_commit("Feat(ui): dark mode").type, "feat")

    def test_empty_scope_is_none(self) -> None:
        self.assertIsNone(parse_commit("chore(): tidy").scope)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        commit = parse_commit(
            "feat: new config format\n\n"
            "Explain the change.\n\n"
            "BREAKING CHANGE: config.yml is no longer read\n"
            "use config.toml instead\n"
            "Refs: #42\n"
        )
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_note,
            "config.yml is no longer read use config.toml instead",
        )

    def test_breaking_change_hyphenated_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "removed flag")

    def test_breaking_footer_in_header_is_not_a_footer(self) -> None:
        commit = parse_commit("docs: mention BREAKING CHANGE: policy")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commit(self) -> None:
        commit = parse_commit("Merge branch 'main'\n\nBREAKING CHANGE: nope")
        self.assertFalse(commit.conventional)
        self.assertIsNone(commit.type)
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.subject, "Merge branch 'main'")

    def test_missing_space_after_colon_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space").conventional)

    def test_blank_message_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("  \n ")


class TestNextVersion(unittest.TestCase):
    def test_bump_levels(self) -> None:
        self.assertEqual(bump_level(commits("fix: a")), "patch")
        self.assertEqual(bump_level(commits("fix: a", "feat: b")), "minor")
        self.assertEqual(bump_level(commits("feat: b", "fix!: c")), "major")
        self.assertIsNone(bump_level(commits("docs: a", "random text")))

    def test_post_1_0_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", commits("fix: a")), "1.2.4")
        self.assertEqual(next_version("1.2.3", commits("feat: a")), "1.3.0")
        self.assertEqual(
            next_version("1.2.3", commits("chore: a\n\nBREAKING CHANGE: b")),
            "2.0.0",
        )

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.1", commits("fix: a")), "0.4.2")
        self.assertEqual(next_version("0.4.1", commits("feat: a")), "0.4.2")
        self.assertEqual(next_version("0.4.1", commits("feat!: a")), "0.5.0")
        self.assertEqual(
            next_version("0.4.1", commits("fix: a\n\nBREAKING CHANGE: b")),
            "0.5.0",
        )

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(
            next_version("1.0.0", commits("docs: a", "WIP")), "1.0.0"
        )
        self.assertEqual(next_version("1.0.0", []), "1.0.0")

    def test_v_prefix_accepted(self) -> None:
        self.assertEqual(next_version("v1.0.0", commits("fix: a")), "1.0.1")

    def test_invalid_base_version_rejected(self) -> None:
        for bad in ("1.0", "01.0.0", "1.0.0-rc.1", "latest"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_version(bad, [])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = (
        "Update README",
        "fix(cli): exit code on error",
        "docs: clarify install",
        "feat(api)!: remove legacy routes",
        "feat: add export",
        "fix: crash on start",
        "feat(core): new cache\n\nBREAKING CHANGE: cache dir moved",
        "feat(api): pagination",
    )

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes(
            "2.0.0", commits(*self.MESSAGES), date="2026-12-25"
        )
        self.assertEqual(
            notes,
            "## 2.0.0 - 2026-12-25\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** remove legacy routes\n"
            "- **core:** cache dir moved\n"
            "\n"
            "### Features\n"
            "\n"
            "- add export\n"
            "- **api:** pagination\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- crash on start\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- clarify install (docs)\n",
        )

    def test_deterministic_regardless_of_input_order(self) -> None:
        forward = render_release_notes("1.0.0", commits(*self.MESSAGES))
        backward = render_release_notes(
            "1.0.0", commits(*reversed(self.MESSAGES))
        )
        self.assertEqual(forward, backward)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", commits("fix: a"))
        self.assertEqual(notes, "## 1.0.1\n\n### Fixes\n\n- a\n")


class TestBuildRelease(unittest.TestCase):
    def test_build_release_pre_1_0(self) -> None:
        release = build_release(
            "0.9.0", ["feat(ui): theme", "fix!: rename option", "tidy up"]
        )
        self.assertEqual(release.version, "0.10.0")
        self.assertEqual(release.bump, "minor")
        self.assertTrue(release.notes.startswith("## 0.10.0\n"))
        self.assertIn("### Breaking Changes\n\n- rename option\n", release.notes)
        self.assertIn("### Other Changes\n\n- tidy up\n", release.notes)

    def test_build_release_without_releasable_commits(self) -> None:
        release = build_release("1.4.0", ["chore: deps"])
        self.assertEqual(release.version, "1.4.0")
        self.assertIsNone(release.bump)


if __name__ == "__main__":
    unittest.main()
