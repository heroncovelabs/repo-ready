import unittest

from repo_ready.changelog_builder_d26o7c_108 import (
    build_release,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        parsed = parse_commit("fix: handle empty input")
        self.assertTrue(parsed["conventional"])
        self.assertEqual(parsed["type"], "fix")
        self.assertIsNone(parsed["scope"])
        self.assertFalse(parsed["breaking"])
        self.assertEqual(parsed["subject"], "handle empty input")
        self.assertEqual(parsed["breaking_notes"], [])

    def test_scoped_commit(self) -> None:
        parsed = parse_commit("feat(parser): add arrays")
        self.assertTrue(parsed["conventional"])
        self.assertEqual(parsed["type"], "feat")
        self.assertEqual(parsed["scope"], "parser")
        self.assertFalse(parsed["breaking"])
        self.assertEqual(parsed["subject"], "add arrays")

    def test_type_is_lower_cased(self) -> None:
        self.assertEqual(parse_commit("FIX: x")["type"], "fix")

    def test_bang_marks_breaking_with_and_without_scope(self) -> None:
        parsed = parse_commit("feat(api)!: drop v1 endpoint")
        self.assertTrue(parsed["breaking"])
        self.assertEqual(parsed["scope"], "api")
        self.assertEqual(parsed["subject"], "drop v1 endpoint")
        self.assertTrue(parse_commit("refactor!: rename")["breaking"])

    def test_breaking_change_footer(self) -> None:
        parsed = parse_commit("feat: new loader\n\nBREAKING CHANGE: config moved")
        self.assertTrue(parsed["breaking"])
        self.assertEqual(parsed["breaking_notes"], ["config moved"])
        self.assertEqual(parsed["subject"], "new loader")

    def test_breaking_change_footer_with_hyphen(self) -> None:
        parsed = parse_commit("fix: x\n\nBREAKING-CHANGE: y")
        self.assertTrue(parsed["breaking"])
        self.assertEqual(parsed["breaking_notes"], ["y"])

    def test_multiline_footer_continuation(self) -> None:
        message = "feat: a\n\nBREAKING CHANGE: first part\nsecond part"
        parsed = parse_commit(message)
        self.assertEqual(parsed["breaking_notes"], ["first part second part"])

    def test_body_is_kept_without_footers(self) -> None:
        parsed = parse_commit("fix: a\n\nline one\nline two")
        self.assertFalse(parsed["breaking"])
        self.assertEqual(parsed["body"], "line one\nline two")

    def test_non_conventional_commit(self) -> None:
        parsed = parse_commit("Update the readme")
        self.assertFalse(parsed["conventional"])
        self.assertIsNone(parsed["type"])
        self.assertIsNone(parsed["scope"])
        self.assertFalse(parsed["breaking"])
        self.assertEqual(parsed["subject"], "Update the readme")

    def test_non_conventional_commit_ignores_breaking_footer(self) -> None:
        parsed = parse_commit("misc change\n\nBREAKING CHANGE: gone")
        self.assertFalse(parsed["conventional"])
        self.assertFalse(parsed["breaking"])

    def test_missing_space_after_colon_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("fix:no space")["conventional"])

    def test_empty_message_raises_value_error(self) -> None:
        for bad in ("", "   \n  "):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_commit(bad)

    def test_non_string_raises_type_error(self) -> None:
        for bad in (None, 3, ["fix: a"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_commit(bad)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_patch_for_fix(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")

    def test_minor_for_feat_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")

    def test_major_for_breaking_footer_resets_lower_parts(self) -> None:
        commits = ["feat: a\n\nBREAKING CHANGE: gone"]
        self.assertEqual(next_version("1.2.3", commits), "2.0.0")

    def test_major_for_bang_outranks_feat_and_fix(self) -> None:
        commits = ["fix: a", "feat: b", "feat(core)!: c"]
        self.assertEqual(next_version("1.2.3", commits), "2.0.0")

    def test_non_releasable_commits_keep_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["chore: tidy", "docs: x"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", ["just words"]), "1.2.3")

    def test_empty_commit_list_keeps_version(self) -> None:
        self.assertEqual(next_version("4.5.6", []), "4.5.6")

    def test_leading_v_is_accepted_and_dropped(self) -> None:
        self.assertEqual(next_version("v1.2.3", ["fix: a"]), "1.2.4")

    def test_zero_x_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat!: drop"]), "0.3.0")
        self.assertEqual(
            next_version("0.2.3", ["fix: a\n\nBREAKING CHANGE: drop"]), "0.3.0"
        )

    def test_zero_x_feat_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat: add"]), "0.3.0")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.2.3", ["fix: a"]), "0.2.4")

    def test_zero_x_never_reaches_major(self) -> None:
        commits = ["feat!: a", "feat!: b"]
        self.assertEqual(next_version("0.9.9", commits), "0.10.0")

    def test_zero_zero_patch(self) -> None:
        self.assertEqual(next_version("0.0.0", ["fix: a"]), "0.0.1")

    def test_invalid_base_version_raises(self) -> None:
        for bad in ("1.2", "1.2.3.4", "a.b.c", "", "1.02.3"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_version(bad, ["fix: a"])

    def test_invalid_base_type_raises(self) -> None:
        with self.assertRaises(TypeError):
            next_version(None, ["fix: a"])  # type: ignore[arg-type]

    def test_commits_must_be_a_list(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", "fix: a")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            next_version("1.0.0", [""])


class TestRenderReleaseNotes(unittest.TestCase):
    def test_grouped_order_and_exact_output(self) -> None:
        commits = [
            "fix: b",
            "feat(ui): add",
            "feat!: drop",
            "docs: readme",
            "bad message",
        ]
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- drop\n"
            "\n"
            "### Features\n"
            "\n"
            "- **ui:** add\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- b\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- readme\n"
            "- bad message\n"
        )
        self.assertEqual(render_release_notes("2.0.0", commits), expected)

    def test_empty_sections_are_omitted(self) -> None:
        expected = "## 1.0.1\n\n### Bug Fixes\n\n- a\n"
        self.assertEqual(render_release_notes("1.0.1", ["fix: a"]), expected)

    def test_no_commits_renders_placeholder(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []),
            "## 1.0.0\n\n_No notable changes._\n",
        )

    def test_version_is_normalized(self) -> None:
        self.assertTrue(render_release_notes("v1.0.0", []).startswith("## 1.0.0\n"))

    def test_breaking_commit_appears_only_once(self) -> None:
        notes = render_release_notes("2.0.0", ["feat!: x"])
        self.assertEqual(notes.count("- x"), 1)
        self.assertNotIn("### Features", notes)

    def test_invalid_version_raises(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("1.0", [])


class TestBuildRelease(unittest.TestCase):
    def test_patch_release(self) -> None:
        result = build_release("1.2.3", ["fix: a"])
        self.assertEqual(result["version"], "1.2.4")
        self.assertEqual(result["bump"], "patch")
        self.assertEqual(
            result["markdown"], "## 1.2.4\n\n### Bug Fixes\n\n- a\n"
        )

    def test_zero_x_breaking_release(self) -> None:
        result = build_release("0.4.0", ["feat!: drop"])
        self.assertEqual(result["version"], "0.5.0")
        self.assertEqual(result["bump"], "minor")

    def test_no_release_keeps_version(self) -> None:
        result = build_release("1.0.0", ["chore: x"])
        self.assertEqual(result["version"], "1.0.0")
        self.assertEqual(result["bump"], "none")


if __name__ == "__main__":
    unittest.main()
