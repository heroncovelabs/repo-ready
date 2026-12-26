import unittest

from repo_ready.changelog_builder_d26o8b_168 import (
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_full_breaking_commit_with_footer(self) -> None:
        message = (
            "feat(api)!: add export endpoint\n"
            "\n"
            "Body text here.\n"
            "\n"
            "BREAKING CHANGE: the old export route was removed"
        )
        parsed = parse_commit(message)
        self.assertTrue(parsed["conventional"])
        self.assertEqual(parsed["type"], "feat")
        self.assertEqual(parsed["scope"], "api")
        self.assertEqual(parsed["subject"], "add export endpoint")
        self.assertTrue(parsed["breaking"])
        self.assertEqual(
            parsed["breaking_description"], "the old export route was removed"
        )
        self.assertEqual(parsed["body"], "Body text here.")
        self.assertEqual(
            parsed["footers"],
            [("BREAKING CHANGE", "the old export route was removed")],
        )

    def test_breaking_footer_without_bang(self) -> None:
        parsed = parse_commit("fix: handle nulls\n\nBREAKING-CHANGE: config key renamed")
        self.assertTrue(parsed["breaking"])
        self.assertEqual(parsed["breaking_description"], "config key renamed")
        self.assertEqual(parsed["type"], "fix")

    def test_bang_without_footer_is_breaking(self) -> None:
        parsed = parse_commit("refactor!: drop python 3.8")
        self.assertTrue(parsed["breaking"])
        self.assertIsNone(parsed["breaking_description"])
        self.assertIsNone(parsed["body"])
        self.assertEqual(parsed["footers"], [])

    def test_plain_fix_has_no_scope_body_or_footers(self) -> None:
        parsed = parse_commit("fix: correct typo")
        self.assertTrue(parsed["conventional"])
        self.assertEqual(parsed["type"], "fix")
        self.assertIsNone(parsed["scope"])
        self.assertEqual(parsed["subject"], "correct typo")
        self.assertFalse(parsed["breaking"])
        self.assertIsNone(parsed["breaking_description"])
        self.assertIsNone(parsed["body"])
        self.assertEqual(parsed["footers"], [])

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FEAT: shout")["type"], "feat")

    def test_scoped_commit_keeps_scope(self) -> None:
        parsed = parse_commit("docs(readme): explain install")
        self.assertEqual(parsed["scope"], "readme")
        self.assertFalse(parsed["breaking"])

    def test_body_without_footer_is_kept_whole(self) -> None:
        parsed = parse_commit("fix: a\n\nFirst paragraph.\n\nSecond paragraph.")
        self.assertEqual(parsed["body"], "First paragraph.\n\nSecond paragraph.")
        self.assertEqual(parsed["footers"], [])
        self.assertFalse(parsed["breaking"])

    def test_non_footer_last_paragraph_is_body(self) -> None:
        parsed = parse_commit("fix: a\n\nNote this is prose.")
        self.assertEqual(parsed["body"], "Note this is prose.")
        self.assertEqual(parsed["footers"], [])

    def test_ordinary_footers_are_parsed(self) -> None:
        parsed = parse_commit("fix: a\n\nReviewed-by: Zed\nRefs #12")
        self.assertEqual(
            parsed["footers"], [("Reviewed-by", "Zed"), ("Refs", "12")]
        )
        self.assertFalse(parsed["breaking"])

    def test_crlf_line_endings_are_normalized(self) -> None:
        parsed = parse_commit("fix: a\r\n\r\nBREAKING CHANGE: b\r\n")
        self.assertTrue(parsed["breaking"])
        self.assertEqual(parsed["breaking_description"], "b")

    def test_non_conventional_message(self) -> None:
        parsed = parse_commit("Update the build script\n\nMore details.")
        self.assertFalse(parsed["conventional"])
        self.assertIsNone(parsed["type"])
        self.assertIsNone(parsed["scope"])
        self.assertEqual(parsed["subject"], "Update the build script")
        self.assertFalse(parsed["breaking"])
        self.assertEqual(parsed["footers"], [])

    def test_missing_space_after_colon_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space")["conventional"])

    def test_empty_scope_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat(): nothing")["conventional"])

    def test_empty_subject_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat: ")["conventional"])

    def test_non_string_raises_type_error(self) -> None:
        for bad in (None, 3, b"fix: x"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_commit(bad)  # type: ignore[arg-type]

    def test_empty_or_blank_raises_value_error(self) -> None:
        for bad in ("", "   ", "\n\n"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_commit(bad)


class TestParseVersion(unittest.TestCase):
    def test_plain_and_v_prefixed(self) -> None:
        self.assertEqual(parse_version("1.2.3"), (1, 2, 3))
        self.assertEqual(parse_version("v0.10.0"), (0, 10, 0))

    def test_invalid_versions_raise(self) -> None:
        for bad in ("1.2", "1.2.3-rc.1", "01.2.3", "a.b.c", ""):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_version(bad)

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_version(None)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")

    def test_feat_bumps_minor_and_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat: a"]), "1.3.0")

    def test_highest_bump_wins(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b", "fix: c"]), "1.3.0")

    def test_breaking_bang_bumps_major(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat!: a"]), "2.0.0")

    def test_breaking_footer_bumps_major_even_for_fix(self) -> None:
        message = "fix(core): a\n\nBREAKING CHANGE: b"
        self.assertEqual(next_version("1.2.3", [message]), "2.0.0")

    def test_scoped_breaking_bumps_major(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix(x)!: a"]), "2.0.0")

    def test_zero_x_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat!: a"]), "0.3.0")
        self.assertEqual(next_version("0.2.3", ["fix: a\n\nBREAKING CHANGE: b"]), "0.3.0")

    def test_zero_x_feat_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat: a"]), "0.3.0")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.2.3", ["fix: a"]), "0.2.4")

    def test_zero_x_breaking_and_fix_together(self) -> None:
        self.assertEqual(next_version("0.2.3", ["fix: a", "feat!: b"]), "0.3.0")

    def test_one_point_zero_breaking_goes_to_two(self) -> None:
        self.assertEqual(next_version("1.0.0", ["feat!: a"]), "2.0.0")

    def test_no_releasable_commits_keep_base(self) -> None:
        commits = ["chore: tidy", "docs(readme): words", "not conventional at all"]
        self.assertEqual(next_version("0.2.3", commits), "0.2.3")

    def test_empty_commit_list_keeps_base(self) -> None:
        self.assertEqual(next_version("1.0.0", []), "1.0.0")

    def test_v_prefixed_base_returns_plain_version(self) -> None:
        self.assertEqual(next_version("v1.2.3", ["fix: a"]), "1.2.4")

    def test_invalid_base_raises(self) -> None:
        for bad in ("1.2", "1.2.3-rc.1", ""):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_version(bad, ["fix: a"])

    def test_invalid_commits_raise(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", "fix: a")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            next_version("1.0.0", [""])
        with self.assertRaises(TypeError):
            next_version("1.0.0", [None])  # type: ignore[list-item]


class TestRenderReleaseNotes(unittest.TestCase):
    def test_grouped_and_ordered_sections(self) -> None:
        commits = [
            "feat(api): add export",
            "fix: fix crash",
            "feat!: drop legacy route",
            "docs: explain install",
            "update the readme",
        ]
        expected = (
            "## [1.0.0]\n"
            "\n"
            "### Breaking changes\n"
            "\n"
            "- drop legacy route\n"
            "\n"
            "### Features\n"
            "\n"
            "- **api:** add export\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- fix crash\n"
            "\n"
            "### Other changes\n"
            "\n"
            "- explain install\n"
            "- update the readme\n"
        )
        self.assertEqual(render_release_notes("1.0.0", commits), expected)

    def test_breaking_footer_commit_only_in_breaking_section(self) -> None:
        text = render_release_notes(
            "2.0.0", ["fix: a\n\nBREAKING CHANGE: gone"]
        )
        self.assertEqual(
            text, "## [2.0.0]\n\n### Breaking changes\n\n- a\n"
        )

    def test_empty_sections_are_omitted(self) -> None:
        self.assertEqual(
            render_release_notes("0.1.1", ["fix: a"]),
            "## [0.1.1]\n\n### Fixes\n\n- a\n",
        )

    def test_no_commits_renders_heading_only(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## [1.0.0]\n")

    def test_v_prefix_is_stripped_from_heading(self) -> None:
        self.assertEqual(render_release_notes("v1.0.0", []), "## [1.0.0]\n")

    def test_output_is_deterministic(self) -> None:
        commits = ["feat: a", "fix: b", "misc"]
        self.assertEqual(
            render_release_notes("1.0.0", commits),
            render_release_notes("1.0.0", commits),
        )

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("1.0", [])
        with self.assertRaises(TypeError):
            render_release_notes("1.0.0", "fix: a")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            render_release_notes("1.0.0", [" "])


if __name__ == "__main__":
    unittest.main()
