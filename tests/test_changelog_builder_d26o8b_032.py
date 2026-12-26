import unittest

from repo_ready.changelog_builder_d26o8b_032 import (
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


def _commits(*messages):
    return [parse_commit(message) for message in messages]


class TestParseCommit(unittest.TestCase):
    def test_plain_conventional_header(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertEqual(commit, Commit(subject="handle empty input", type="fix"))
        self.assertTrue(commit.conventional)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support nested lists")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support nested lists")
        self.assertFalse(commit.breaking)

    def test_type_is_lower_cased(self) -> None:
        self.assertEqual(parse_commit("FEAT: shout").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 routes")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = "feat: new config format\n\nLonger body.\n\nBREAKING CHANGE: old keys\nare rejected\n"
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "old keys are rejected")
        self.assertEqual(commit.subject, "new config format")

    def test_hyphenated_breaking_change_footer(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: y changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "y changed")

    def test_lowercase_footer_is_not_breaking(self) -> None:
        self.assertFalse(parse_commit("fix: x\n\nbreaking change: y").breaking)

    def test_non_conventional_commits(self) -> None:
        for message in (
            "Update README",
            "feat:missing space",
            "feat(): empty scope",
            "feat: ",
            "Merge branch 'main'\n\nBREAKING CHANGE: ignored",
            "",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message.splitlines()[0].strip() if message else "")


class TestBumpLevel(unittest.TestCase):
    def test_levels(self) -> None:
        self.assertIsNone(bump_level(_commits("docs: typo", "Update README")))
        self.assertEqual(bump_level(_commits("fix: a", "chore: b")), PATCH)
        self.assertEqual(bump_level(_commits("fix: a", "feat: b", "fix: c")), MINOR)
        self.assertEqual(bump_level(_commits("feat: a", "chore!: b")), MAJOR)
        self.assertEqual(bump_level(_commits("docs: a\n\nBREAKING CHANGE: b")), MAJOR)


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", _commits("fix: a")), "1.2.4")
        self.assertEqual(next_version("1.2.3", _commits("fix: a", "feat: b")), "1.3.0")
        self.assertEqual(next_version("1.2.3", _commits("feat!: a")), "2.0.0")
        self.assertEqual(next_version("v1.2.3", _commits("fix(x): a\n\nBREAKING CHANGE: b")), "2.0.0")

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", _commits("chore: a", "Update README")), "1.2.3")
        self.assertEqual(next_version("0.4.0", []), "0.4.0")

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", _commits("feat!: a")), "0.5.0")
        self.assertEqual(next_version("0.4.2", _commits("feat: a\n\nBREAKING CHANGE: b")), "0.5.0")
        self.assertEqual(next_version("0.4.2", _commits("feat: a")), "0.4.3")
        self.assertEqual(next_version("0.4.2", _commits("fix: a")), "0.4.3")
        self.assertEqual(next_version("0.0.1", _commits("feat(core)!: a")), "0.1.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "1.2.3-rc.1", "x.y.z", ""):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, [])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = (
        "Update README",
        "fix(cli): exit code on error",
        "feat(parser): nested lists",
        "chore: bump deps",
        "feat: dark mode",
        "fix: crash on empty file",
        "feat(api)!: remove v1",
        "perf: faster scan\n\nBREAKING CHANGE: cache format changed",
    )

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("2.0.0", _commits(*self.MESSAGES), date="2026-12-26")
        self.assertEqual(
            notes,
            "## 2.0.0 (2026-12-26)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- faster scan\n"
            "  - cache format changed\n"
            "- **api:** remove v1\n"
            "\n"
            "### Features\n"
            "\n"
            "- dark mode\n"
            "- **parser:** nested lists\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- crash on empty file\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update README\n"
            "- bump deps\n",
        )

    def test_deterministic_regardless_of_order(self) -> None:
        forward = render_release_notes("1.0.0", _commits(*self.MESSAGES))
        backward = render_release_notes("1.0.0", _commits(*reversed(self.MESSAGES)))
        self.assertEqual(forward, backward)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", _commits("fix: a"))
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


class TestBuildRelease(unittest.TestCase):
    def test_end_to_end(self) -> None:
        version, notes = build_release("0.4.0", ["feat(ui): theme picker", "Fix typo"])
        self.assertEqual(version, "0.4.1")
        self.assertEqual(
            notes,
            "## 0.4.1\n\n### Features\n\n- **ui:** theme picker\n\n### Other Changes\n\n- Fix typo\n",
        )


if __name__ == "__main__":
    unittest.main()
