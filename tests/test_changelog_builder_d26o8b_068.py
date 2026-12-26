import unittest

from repo_ready.changelog_builder_d26o8b_068 import (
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


def _parse_all(*messages):
    return [parse_commit(message) for message in messages]


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        self.assertEqual(
            parse_commit("feat: add login"),
            Commit(type="feat", scope=None, subject="add login"),
        )

    def test_scoped_commit(self) -> None:
        commit = parse_commit("fix(parser): handle empty input")
        self.assertEqual(commit.type, "fix")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)

    def test_type_is_lower_cased(self) -> None:
        self.assertEqual(parse_commit("Feat(ui): dark mode").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Rewrites the loader.\n"
            "\n"
            "BREAKING CHANGE: the YAML keys were renamed\n"
            "and old files must be migrated\n"
            "Refs: #12\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_note, "the YAML keys were renamed and old files must be migrated"
        )

    def test_hyphenated_breaking_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output order changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "output order changed")

    def test_footer_text_in_header_is_not_a_footer(self) -> None:
        commit = parse_commit("docs: explain BREAKING CHANGE: usage")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commits(self) -> None:
        for message in ("Update README", "feat add thing", "fix(): empty scope", "feat:missing space", ""):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertEqual(commit.type, "")
                self.assertEqual(commit.subject, message.splitlines()[0] if message else "")

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        commit = parse_commit("Merge branch 'main'\n\nBREAKING CHANGE: nope")
        self.assertFalse(commit.conventional)
        self.assertFalse(commit.breaking)


class TestBumpLevel(unittest.TestCase):
    def test_levels(self) -> None:
        self.assertEqual(bump_level(_parse_all("fix: a", "feat: b", "chore!: c")), MAJOR)
        self.assertEqual(bump_level(_parse_all("fix: a", "feat(x): b")), MINOR)
        self.assertEqual(bump_level(_parse_all("docs: a", "fix: b")), PATCH)

    def test_no_release(self) -> None:
        self.assertIsNone(bump_level(_parse_all("docs: a", "chore: b", "Random message")))
        self.assertIsNone(bump_level([]))


class TestNextVersion(unittest.TestCase):
    def test_post_1_0_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", _parse_all("fix: a")), "1.2.4")
        self.assertEqual(next_version("1.2.3", _parse_all("feat: a")), "1.3.0")
        self.assertEqual(next_version("1.2.3", _parse_all("feat!: a")), "2.0.0")
        self.assertEqual(
            next_version("1.2.3", _parse_all("fix: a\n\nBREAKING CHANGE: b")), "2.0.0"
        )

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", _parse_all("feat!: a")), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", _parse_all("feat: a\n\nBREAKING CHANGE: b")), "0.5.0"
        )
        self.assertEqual(next_version("0.4.2", _parse_all("feat: a")), "0.4.3")
        self.assertEqual(next_version("0.4.2", _parse_all("fix: a")), "0.4.3")
        self.assertEqual(next_version("0.0.1", _parse_all("feat!: a")), "0.1.0")

    def test_no_release_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", _parse_all("docs: a", "WIP")), "1.2.3")

    def test_invalid_base_version(self) -> None:
        for bad in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1", ""):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_version(bad, [])


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = (
        "Update CI image",
        "fix(cli): exit code on error",
        "feat(api): add search",
        "docs(readme): fix typo",
        "feat: initial dashboard",
        "fix: crash on startup",
        "perf(db)!: switch storage engine\n\nBREAKING CHANGE: data must be re-indexed",
        "feat(auth)!: require tokens",
    )

    def test_grouped_and_ordered(self) -> None:
        notes = render_release_notes("2.0.0", _parse_all(*self.MESSAGES), date="2026-12-26")
        self.assertEqual(
            notes,
            "## 2.0.0 (2026-12-26)\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **auth:** require tokens\n"
            "- **db:** switch storage engine\n"
            "  - data must be re-indexed\n"
            "\n"
            "### Features\n"
            "\n"
            "- initial dashboard\n"
            "- **api:** add search\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- crash on startup\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update CI image\n"
            "- **docs(readme):** fix typo\n",
        )

    def test_deterministic_regardless_of_order(self) -> None:
        forward = render_release_notes("2.0.0", _parse_all(*self.MESSAGES))
        backward = render_release_notes("2.0.0", _parse_all(*reversed(self.MESSAGES)))
        self.assertEqual(forward, backward)

    def test_empty_sections_omitted(self) -> None:
        notes = render_release_notes("1.0.1", _parse_all("fix: a"))
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No notable changes._\n")


class TestBuildRelease(unittest.TestCase):
    def test_build_release_pre_1_0(self) -> None:
        release = build_release("0.3.1", ["feat(core): add plugin hooks", "chore: bump deps"])
        self.assertEqual(release.version, "0.3.2")
        self.assertEqual(release.bump, MINOR)
        self.assertTrue(release.notes.startswith("## 0.3.2\n\n### Features\n"))
        self.assertIn("- **chore:** bump deps", release.notes)

    def test_build_release_no_changes(self) -> None:
        release = build_release("1.4.0", ["docs: clarify"])
        self.assertEqual(release.version, "1.4.0")
        self.assertIsNone(release.bump)


if __name__ == "__main__":
    unittest.main()
