import unittest

from repo_ready.changelog_builder_d26o8a_183 import (
    determine_bump,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_feature(self) -> None:
        parsed = parse_commit("feat: add login")
        self.assertTrue(parsed["conventional"])
        self.assertEqual(parsed["type"], "feat")
        self.assertIsNone(parsed["scope"])
        self.assertFalse(parsed["breaking"])
        self.assertEqual(parsed["subject"], "add login")
        self.assertEqual(parsed["body"], "")
        self.assertIsNone(parsed["breaking_description"])

    def test_scoped_commit(self) -> None:
        parsed = parse_commit("fix(parser): handle empty input")
        self.assertTrue(parsed["conventional"])
        self.assertEqual(parsed["type"], "fix")
        self.assertEqual(parsed["scope"], "parser")
        self.assertFalse(parsed["breaking"])
        self.assertEqual(parsed["subject"], "handle empty input")

    def test_type_is_lower_cased(self) -> None:
        self.assertEqual(parse_commit("FEAT: shout")["type"], "feat")

    def test_bang_marks_breaking(self) -> None:
        parsed = parse_commit("feat(api)!: drop v1 endpoints")
        self.assertTrue(parsed["breaking"])
        self.assertEqual(parsed["scope"], "api")
        self.assertEqual(parsed["subject"], "drop v1 endpoints")
        self.assertIsNone(parsed["breaking_description"])

    def test_breaking_change_footer(self) -> None:
        message = "feat: new config\n\nBody text here.\n\nBREAKING CHANGE: config file moved"
        parsed = parse_commit(message)
        self.assertTrue(parsed["breaking"])
        self.assertEqual(parsed["breaking_description"], "config file moved")
        self.assertEqual(parsed["body"], "Body text here.\n\nBREAKING CHANGE: config file moved")

    def test_breaking_hyphen_footer(self) -> None:
        parsed = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output format changed")
        self.assertTrue(parsed["breaking"])
        self.assertEqual(parsed["breaking_description"], "output format changed")

    def test_breaking_footer_on_plain_fix(self) -> None:
        parsed = parse_commit("fix(core): repair\n\nBREAKING CHANGE: removed flag")
        self.assertEqual(parsed["type"], "fix")
        self.assertTrue(parsed["breaking"])

    def test_breaking_text_outside_footer_is_not_breaking(self) -> None:
        parsed = parse_commit("docs: explain\n\nThis is not a BREAKING CHANGE footer at all.")
        self.assertFalse(parsed["breaking"])

    def test_non_conventional_message(self) -> None:
        parsed = parse_commit("Update the readme\n\nMore details.")
        self.assertFalse(parsed["conventional"])
        self.assertIsNone(parsed["type"])
        self.assertIsNone(parsed["scope"])
        self.assertFalse(parsed["breaking"])
        self.assertEqual(parsed["subject"], "Update the readme")
        self.assertEqual(parsed["body"], "More details.")

    def test_non_conventional_ignores_breaking_footer(self) -> None:
        parsed = parse_commit("misc change\n\nBREAKING CHANGE: something")
        self.assertFalse(parsed["conventional"])
        self.assertFalse(parsed["breaking"])

    def test_missing_space_after_colon_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space")["conventional"])

    def test_empty_subject_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat: ")["conventional"])

    def test_surrounding_whitespace_is_trimmed(self) -> None:
        parsed = parse_commit("  feat(ui): polish  \n")
        self.assertEqual(parsed["scope"], "ui")
        self.assertEqual(parsed["subject"], "polish")

    def test_empty_message_raises(self) -> None:
        for bad in ("", "   \n\t"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_commit(bad)

    def test_non_string_raises(self) -> None:
        for bad in (None, 3, b"feat: x"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_commit(bad)  # type: ignore[arg-type]


class TestParseVersion(unittest.TestCase):
    def test_valid(self) -> None:
        self.assertEqual(parse_version("0.4.0"), (0, 4, 0))
        self.assertEqual(parse_version("12.0.3"), (12, 0, 3))

    def test_invalid(self) -> None:
        for bad in ("", "1.2", "v1.2.3", "1.2.3-rc.1", "01.2.3", "1.2.3.4", " 1.2.3"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_version(bad)

    def test_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_version(None)  # type: ignore[arg-type]


class TestDetermineBump(unittest.TestCase):
    def test_empty_is_none(self) -> None:
        self.assertEqual(determine_bump([]), "none")

    def test_levels(self) -> None:
        self.assertEqual(determine_bump(["chore: tidy"]), "none")
        self.assertEqual(determine_bump(["fix: a"]), "patch")
        self.assertEqual(determine_bump(["fix: a", "feat: b"]), "minor")
        self.assertEqual(determine_bump(["feat: b", "feat!: c"]), "major")

    def test_non_conventional_does_not_bump(self) -> None:
        self.assertEqual(determine_bump(["just words", "WIP"]), "none")

    def test_string_input_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            determine_bump("feat: nope")  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_stable_versions(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["feat: a", "fix: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat!: a"]), "2.0.0")
        self.assertEqual(next_version("1.2.3", ["fix(x)!: a"]), "2.0.0")

    def test_no_release_keeps_base(self) -> None:
        self.assertEqual(next_version("1.2.3", []), "1.2.3")
        self.assertEqual(next_version("1.2.3", ["docs: readme", "ci: cache"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", ["plain text"]), "1.2.3")

    def test_zero_x_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat!: remove api"]), "0.3.0")
        self.assertEqual(next_version("0.2.3", ["fix!: rename"]), "0.3.0")

    def test_zero_x_feature_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat: add thing"]), "0.2.4")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.2.3", ["fix: thing"]), "0.2.4")

    def test_zero_x_mixed_commits(self) -> None:
        self.assertEqual(next_version("0.2.3", ["fix: a", "feat: b"]), "0.2.4")
        self.assertEqual(next_version("0.2.3", ["fix: a", "feat!: b"]), "0.3.0")

    def test_zero_zero_breaking(self) -> None:
        self.assertEqual(next_version("0.0.1", ["feat!: x"]), "0.1.0")

    def test_invalid_base_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_version("v1.0.0", ["fix: a"])


class TestRenderReleaseNotes(unittest.TestCase):
    def test_grouped_order(self) -> None:
        commits = [
            "chore: tidy",
            "fix: crash on start",
            "feat(api): add search",
            "feat!: drop legacy",
            "Plain words",
        ]
        expected = (
            "## 2.0.0\n"
            "\n"
            "### BREAKING CHANGES\n"
            "\n"
            "- drop legacy\n"
            "\n"
            "### Features\n"
            "\n"
            "- **api:** add search\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- crash on start\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- tidy\n"
            "- Plain words\n"
        )
        self.assertEqual(render_release_notes("2.0.0", commits), expected)

    def test_only_present_sections_are_rendered(self) -> None:
        expected = "## 0.1.1\n\n### Bug Fixes\n\n- one\n- two\n"
        self.assertEqual(render_release_notes("0.1.1", ["fix: one", "fix: two"]), expected)

    def test_breaking_footer_listed_once_under_breaking(self) -> None:
        notes = render_release_notes("1.0.0", ["feat: x\n\nBREAKING CHANGE: gone"])
        self.assertEqual(notes, "## 1.0.0\n\n### BREAKING CHANGES\n\n- x\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No notable changes._\n")

    def test_is_deterministic(self) -> None:
        commits = ["fix: b", "feat: a"]
        self.assertEqual(render_release_notes("1.0.0", commits), render_release_notes("1.0.0", commits))

    def test_invalid_version_raises(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("1.0", [])

    def test_string_commits_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_release_notes("1.0.0", "fix: a")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
