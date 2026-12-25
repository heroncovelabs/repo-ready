import unittest

from repo_ready.changelog_builder_d25o6a_044 import (
    determine_bump,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_feature(self) -> None:
        parsed = parse_commit("feat: add export")
        self.assertTrue(parsed["conventional"])
        self.assertEqual(parsed["type"], "feat")
        self.assertIsNone(parsed["scope"])
        self.assertFalse(parsed["breaking"])
        self.assertEqual(parsed["breaking_notes"], [])
        self.assertEqual(parsed["subject"], "add export")
        self.assertEqual(parsed["body"], "")

    def test_scoped_commit(self) -> None:
        parsed = parse_commit("fix(parser): handle empty input")
        self.assertTrue(parsed["conventional"])
        self.assertEqual(parsed["type"], "fix")
        self.assertEqual(parsed["scope"], "parser")
        self.assertFalse(parsed["breaking"])
        self.assertEqual(parsed["subject"], "handle empty input")

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FEAT: loud")["type"], "feat")

    def test_bang_marks_breaking(self) -> None:
        parsed = parse_commit("feat(api)!: drop v1 endpoints")
        self.assertTrue(parsed["breaking"])
        self.assertEqual(parsed["scope"], "api")
        self.assertEqual(parsed["breaking_notes"], [])
        self.assertEqual(parsed["subject"], "drop v1 endpoints")

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config format\n"
            "\n"
            "Some body text.\n"
            "\n"
            "BREAKING CHANGE: config files must be migrated\n"
            "by running the migrate command"
        )
        parsed = parse_commit(message)
        self.assertTrue(parsed["breaking"])
        self.assertEqual(
            parsed["breaking_notes"],
            ["config files must be migrated by running the migrate command"],
        )
        self.assertEqual(parsed["body"], "Some body text.")

    def test_breaking_hyphen_footer_token(self) -> None:
        parsed = parse_commit("fix: x\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(parsed["breaking"])
        self.assertEqual(parsed["breaking_notes"], ["removed flag"])

    def test_footer_without_bang_is_breaking_and_not_scoped(self) -> None:
        parsed = parse_commit("refactor(core): rename module\n\nBREAKING CHANGE: old path gone")
        self.assertTrue(parsed["breaking"])
        self.assertEqual(parsed["type"], "refactor")
        self.assertEqual(parsed["scope"], "core")

    def test_lowercase_breaking_change_is_not_a_footer(self) -> None:
        parsed = parse_commit("fix: x\n\nbreaking change: nope")
        self.assertFalse(parsed["breaking"])

    def test_non_conventional_message(self) -> None:
        parsed = parse_commit("Update the readme")
        self.assertFalse(parsed["conventional"])
        self.assertIsNone(parsed["type"])
        self.assertIsNone(parsed["scope"])
        self.assertFalse(parsed["breaking"])
        self.assertEqual(parsed["subject"], "Update the readme")

    def test_missing_space_after_colon_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space")["conventional"])

    def test_empty_subject_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat: ")["conventional"])

    def test_non_string_raises_type_error(self) -> None:
        for bad in (None, 7, b"feat: x"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_commit(bad)  # type: ignore[arg-type]

    def test_empty_message_raises_value_error(self) -> None:
        for bad in ("", "   ", "\n\n"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_commit(bad)


class TestParseVersion(unittest.TestCase):
    def test_plain_and_prefixed(self) -> None:
        self.assertEqual(parse_version("1.2.3"), (1, 2, 3))
        self.assertEqual(parse_version("v0.10.0"), (0, 10, 0))

    def test_invalid_versions(self) -> None:
        for bad in ("1.2", "1.2.3.4", "01.2.3", "1.2.3-rc.1", "", "a.b.c"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_version(bad)

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_version(None)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")

    def test_feature_bumps_minor_and_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat(x): b"]), "1.3.0")

    def test_breaking_bumps_major_and_resets(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat: a", "fix!: b"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        self.assertEqual(
            next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: gone"]), "2.0.0"
        )

    def test_no_releasable_commits_returns_none(self) -> None:
        self.assertIsNone(next_version("1.2.3", ["docs: typo", "Plain text"]))
        self.assertIsNone(next_version("1.2.3", []))

    def test_v_prefixed_base(self) -> None:
        self.assertEqual(next_version("v1.2.3", ["fix: a"]), "1.2.4")

    def test_invalid_base_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", ["fix: a"])

    def test_string_commits_rejected(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.2.3", "fix: a")  # type: ignore[arg-type]


class TestZeroMajorRules(unittest.TestCase):
    def test_breaking_bumps_minor_before_1_0(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat!: drop api"]), "0.3.0")

    def test_breaking_footer_bumps_minor_before_1_0(self) -> None:
        self.assertEqual(
            next_version("0.2.3", ["fix: x\n\nBREAKING CHANGE: y"]), "0.3.0"
        )

    def test_feature_bumps_patch_before_1_0(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat: add"]), "0.2.4")

    def test_fix_bumps_patch_before_1_0(self) -> None:
        self.assertEqual(next_version("0.2.3", ["fix: add"]), "0.2.4")

    def test_mixed_commits_use_strongest_rule(self) -> None:
        self.assertEqual(
            next_version("0.2.3", ["fix: a", "feat: b", "fix!: c"]), "0.3.0"
        )

    def test_zero_zero_breaking(self) -> None:
        self.assertEqual(next_version("0.0.0", ["feat!: start"]), "0.1.0")

    def test_one_zero_zero_breaking_goes_to_two(self) -> None:
        self.assertEqual(next_version("1.0.0", ["feat!: x"]), "2.0.0")

    def test_determine_bump_labels(self) -> None:
        self.assertEqual(determine_bump(["fix: a"], "0.2.3"), "patch")
        self.assertEqual(determine_bump(["feat: a"], "0.2.3"), "minor")
        self.assertEqual(determine_bump(["feat!: a"], "0.2.3"), "major")
        self.assertIsNone(determine_bump(["chore: a"], "0.2.3"))


class TestRenderReleaseNotes(unittest.TestCase):
    def test_grouped_order(self) -> None:
        commits = [
            "fix: crash on start",
            "docs: typo",
            "feat(cli): add watch mode",
            "feat(api)!: drop v1",
            "Initial thought without convention",
            "fix(io): flush buffers",
        ]
        expected = (
            "## [2.0.0]\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api**: drop v1\n"
            "\n"
            "### Features\n"
            "\n"
            "- **cli**: add watch mode\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- crash on start\n"
            "- **io**: flush buffers\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- typo\n"
            "- Initial thought without convention\n"
        )
        self.assertEqual(render_release_notes("2.0.0", commits), expected)

    def test_empty_sections_are_omitted(self) -> None:
        self.assertEqual(
            render_release_notes("0.1.1", ["fix: a"]),
            "## [0.1.1]\n\n### Fixes\n\n- a\n",
        )

    def test_no_commits_renders_placeholder(self) -> None:
        self.assertEqual(
            render_release_notes("v1.0.0", []),
            "## [1.0.0]\n\n_No changes._\n",
        )

    def test_breaking_commit_listed_only_once(self) -> None:
        notes = render_release_notes("1.0.0", ["feat: x\n\nBREAKING CHANGE: y"])
        self.assertEqual(notes.count("- x"), 1)
        self.assertIn("### Breaking Changes\n\n- x\n", notes)
        self.assertNotIn("### Features", notes)

    def test_invalid_version_raises(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("1.0", ["fix: a"])

    def test_string_commits_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_release_notes("1.0.0", "fix: a")  # type: ignore[arg-type]

    def test_empty_commit_message_raises(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("1.0.0", ["fix: a", "  "])


if __name__ == "__main__":
    unittest.main()
