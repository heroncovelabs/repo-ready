import unittest

from repo_ready.changelog_builder_d25o4_132 import (
    SECTIONS,
    Commit,
    next_version,
    parse_commit,
    render_release_notes,
)


def _parse_all(*messages):
    return [parse_commit(message) for message in messages]


class ParseCommitTest(unittest.TestCase):
    def test_plain_header(self):
        self.assertEqual(
            parse_commit("feat: add login"),
            Commit(type="feat", scope=None, subject="add login"),
        )

    def test_scoped_header(self):
        commit = parse_commit("fix(parser): handle empty input")
        self.assertEqual(commit.type, "fix")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.conventional)

    def test_type_is_lowercased_and_scope_stripped(self):
        commit = parse_commit("Feat( api ): add endpoint")
        self.assertEqual((commit.type, commit.scope), ("feat", "api"))

    def test_bang_marks_breaking(self):
        commit = parse_commit("refactor(core)!: drop python 3.8")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "core")
        self.assertIsNone(commit.breaking_note)

    def test_breaking_change_footer(self):
        message = (
            "feat: new config format\n"
            "\n"
            "Rewrites the loader.\n"
            "\n"
            "BREAKING CHANGE: the `paths` key is now a list\n"
            "of strings instead of a string.\n"
            "\n"
            "Refs: #12\n"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "the `paths` key is now a list of strings instead of a string.")
        self.assertEqual(commit.subject, "new config format")

    def test_hyphenated_breaking_footer(self):
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "removed flag")

    def test_breaking_text_in_header_or_lowercase_is_not_a_footer(self):
        self.assertFalse(parse_commit("docs: explain BREAKING CHANGE: usage").breaking)
        self.assertFalse(parse_commit("fix: x\n\nbreaking change: nope").breaking)

    def test_non_conventional_messages(self):
        for message in (
            "Merge branch 'main'",
            "update readme",
            "feat:missing space",
            "feat(): empty scope",
            "feat(  ): blank scope",
            "fix: ",
            "(scope): no type",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message.splitlines()[0].strip())

    def test_non_conventional_ignores_breaking_footer(self):
        commit = parse_commit("WIP stuff\n\nBREAKING CHANGE: maybe")
        self.assertFalse(commit.conventional)
        self.assertFalse(commit.breaking)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            parse_commit("   \n ")
        with self.assertRaises(TypeError):
            parse_commit(None)


class NextVersionTest(unittest.TestCase):
    def test_stable_bumps(self):
        cases = [
            (("fix: a",), "1.2.4"),
            (("perf: a",), "1.2.4"),
            (("fix: a", "feat: b"), "1.3.0"),
            (("feat: b", "fix(x)!: c"), "2.0.0"),
            (("fix: a\n\nBREAKING CHANGE: gone",), "2.0.0"),
            (("docs: a", "chore: b", "random message"), "1.2.3"),
            ((), "1.2.3"),
        ]
        for messages, expected in cases:
            with self.subTest(messages=messages):
                self.assertEqual(next_version("1.2.3", _parse_all(*messages)), expected)

    def test_pre_1_0_bumps(self):
        cases = [
            (("fix: a",), "0.4.2"),
            (("feat: a",), "0.5.0"),
            (("feat!: a",), "0.5.0"),
            (("fix: a\n\nBREAKING CHANGE: gone",), "0.5.0"),
            (("chore: a",), "0.4.1"),
        ]
        for messages, expected in cases:
            with self.subTest(messages=messages):
                self.assertEqual(next_version("0.4.1", _parse_all(*messages)), expected)

    def test_zero_zero_breaking_bumps_minor(self):
        self.assertEqual(next_version("0.0.3", _parse_all("feat!: x")), "0.1.0")

    def test_accepts_any_iterable(self):
        commits = iter(_parse_all("feat: a"))
        self.assertEqual(next_version("2.0.0", commits), "2.1.0")

    def test_invalid_base_version(self):
        for base in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1", "", None):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, [])


class RenderReleaseNotesTest(unittest.TestCase):
    MESSAGES = (
        "update readme",
        "fix(cli): exit code on error",
        "feat: add export",
        "chore(deps): bump lib",
        "feat(api)!: remove v1 routes",
        "fix: crash on empty file",
        "feat(api): add pagination",
        "perf: faster scan\n\nBREAKING CHANGE: cache dir moved",
    )

    def test_grouped_and_ordered(self):
        notes = render_release_notes("2.0.0", _parse_all(*self.MESSAGES))
        self.assertEqual(
            notes,
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- faster scan: cache dir moved\n"
            "- **api:** remove v1 routes\n"
            "\n"
            "### Features\n"
            "\n"
            "- add export\n"
            "- **api:** add pagination\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- crash on empty file\n"
            "- **cli:** exit code on error\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- update readme\n"
            "- **deps:** bump lib\n",
        )

    def test_section_order_constant(self):
        self.assertEqual(SECTIONS, ("Breaking Changes", "Features", "Bug Fixes", "Other Changes"))

    def test_deterministic_regardless_of_input_order(self):
        commits = _parse_all(*self.MESSAGES)
        expected = render_release_notes("2.0.0", commits)
        self.assertEqual(render_release_notes("2.0.0", list(reversed(commits))), expected)
        self.assertEqual(render_release_notes("2.0.0", commits), expected)

    def test_empty_sections_omitted(self):
        notes = render_release_notes("1.0.1", _parse_all("fix: a"))
        self.assertEqual(notes, "## 1.0.1\n\n### Bug Fixes\n\n- a\n")

    def test_no_commits(self):
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")


if __name__ == "__main__":
    unittest.main()
