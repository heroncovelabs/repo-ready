import unittest
from dataclasses import FrozenInstanceError

from repo_ready.changelog_builder_d24a6_002 import (
    MAJOR,
    MINOR,
    PATCH,
    ConventionalCommit,
    build_release,
    bump_kind,
    next_version,
    parse_commit,
    render_release_notes,
)


def _commits(*messages):
    return [parse_commit(message) for message in messages]


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        self.assertEqual(
            parse_commit("feat: add export command"),
            ConventionalCommit(type="feat", scope=None, subject="add export command"),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("fix(parser): handle empty input")
        self.assertEqual(commit.type, "fix")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat(ui): dark mode").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 routes")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = "feat(config): new loader\n\nRewrite the loader.\n\nBREAKING CHANGE: the ini format is gone\nUse TOML instead.\nRefs: #12\n"
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "the ini format is gone Use TOML instead.")
        self.assertEqual(commit.subject, "new loader")

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: tighten checks\n\nBREAKING-CHANGE: rejects blank names")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "rejects blank names")

    def test_breaking_text_in_body_is_not_a_footer(self) -> None:
        commit = parse_commit("fix: typo\n\nThis mentions BREAKING CHANGE: in prose.")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in ("Merge branch 'main'", "feat:missing space", "fix(): empty scope", "", "feat: "):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertEqual(commit.type, "")
                self.assertFalse(commit.breaking)

    def test_non_conventional_keeps_first_line(self) -> None:
        self.assertEqual(parse_commit("Update README\n\nmore words").subject, "Update README")

    def test_commit_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            parse_commit("feat: x").type = "fix"  # type: ignore[misc]


class TestNextVersion(unittest.TestCase):
    def test_bump_kind(self) -> None:
        self.assertEqual(bump_kind(_commits("fix: a", "feat: b", "chore!: c")), MAJOR)
        self.assertEqual(bump_kind(_commits("fix: a", "feat: b")), MINOR)
        self.assertEqual(bump_kind(_commits("docs: a", "fix: b")), PATCH)
        self.assertIsNone(bump_kind(_commits("docs: a", "random message")))
        self.assertIsNone(bump_kind([]))

    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.4.2", _commits("feat!: x")), "2.0.0")
        self.assertEqual(next_version("1.4.2", _commits("feat: x")), "1.5.0")
        self.assertEqual(next_version("1.4.2", _commits("fix: x")), "1.4.3")
        self.assertEqual(next_version("1.4.2", _commits("docs: x", "WIP")), "1.4.2")

    def test_breaking_footer_bumps_major(self) -> None:
        commits = _commits("fix: x\n\nBREAKING CHANGE: behaviour changed")
        self.assertEqual(next_version("2.1.0", commits), "3.0.0")

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.7", _commits("feat(api)!: x")), "0.5.0")
        self.assertEqual(next_version("0.4.7", _commits("fix: x\n\nBREAKING CHANGE: y")), "0.5.0")

    def test_pre_1_0_feature_and_fix(self) -> None:
        self.assertEqual(next_version("0.4.7", _commits("feat: x")), "0.5.0")
        self.assertEqual(next_version("0.4.7", _commits("fix: x")), "0.4.8")
        self.assertEqual(next_version("0.0.3", _commits("fix: x")), "0.0.4")
        self.assertEqual(next_version("0.0.3", _commits("feat!: x")), "0.1.0")

    def test_v_prefix_accepted(self) -> None:
        self.assertEqual(next_version("v1.0.0", _commits("fix: x")), "1.0.1")

    def test_invalid_base_version(self) -> None:
        for base in ("1.0", "1.0.0-rc.1", "01.2.3", "abc", ""):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, [])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = (
        "chore: bump deps",
        "fix(cli): exit code on error",
        "Merge pull request #7",
        "feat(api): add search",
        "feat: add export",
        "docs(readme): clarify install",
        "fix(cli)!: rename --out flag\n\nBREAKING CHANGE: use --output instead",
        "perf(core)!: drop python 3.8",
    )

    def test_grouped_and_ordered(self) -> None:
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **cli:** rename --out flag — use --output instead\n"
            "- **core:** drop python 3.8\n"
            "\n"
            "### Features\n"
            "\n"
            "- add export\n"
            "- **api:** add search\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Merge pull request #7\n"
            "- **chore:** bump deps\n"
            "- **docs(readme):** clarify install\n"
        )
        self.assertEqual(render_release_notes("2.0.0", _commits(*self.MESSAGES)), expected)

    def test_output_independent_of_commit_order(self) -> None:
        forward = render_release_notes("2.0.0", _commits(*self.MESSAGES))
        backward = render_release_notes("2.0.0", _commits(*reversed(self.MESSAGES)))
        self.assertEqual(forward, backward)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", _commits("fix: x"))
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- x\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\nNo changes.\n")


class TestBuildRelease(unittest.TestCase):
    def test_builds_version_and_notes(self) -> None:
        release = build_release("0.9.0", ["feat(ui): theme picker", "not conventional"])
        self.assertEqual(release.version, "0.10.0")
        self.assertEqual(
            release.notes,
            "## 0.10.0\n\n### Features\n\n- **ui:** theme picker\n\n### Other Changes\n\n- not conventional\n",
        )


if __name__ == "__main__":
    unittest.main()
