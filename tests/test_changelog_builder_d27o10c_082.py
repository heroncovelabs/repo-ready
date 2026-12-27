import unittest

from repo_ready.changelog_builder_d27o10c_082 import (
    build_release,
    next_version,
    parse_commit,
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
        self.assertEqual(parsed["footers"], [])

    def test_scoped_commit(self) -> None:
        parsed = parse_commit("fix(api): handle empty body")
        self.assertEqual(parsed["type"], "fix")
        self.assertEqual(parsed["scope"], "api")
        self.assertEqual(parsed["subject"], "handle empty body")
        self.assertFalse(parsed["breaking"])

    def test_breaking_marker_in_header(self) -> None:
        parsed = parse_commit("feat(core)!: drop python 3.8")
        self.assertEqual(parsed["type"], "feat")
        self.assertEqual(parsed["scope"], "core")
        self.assertTrue(parsed["breaking"])
        self.assertEqual(parsed["subject"], "drop python 3.8")

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat(parser): new output format\n"
            "\n"
            "Explains the change.\n"
            "\n"
            "BREAKING CHANGE: the output is now JSON"
        )
        parsed = parse_commit(message)
        self.assertTrue(parsed["breaking"])
        self.assertEqual(parsed["body"], "Explains the change.")
        self.assertEqual(
            parsed["footers"], [("BREAKING-CHANGE", "the output is now JSON")]
        )

    def test_breaking_change_footer_with_hyphen(self) -> None:
        parsed = parse_commit("fix: x\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(parsed["breaking"])

    def test_non_breaking_footer_is_not_breaking(self) -> None:
        parsed = parse_commit("fix: x\n\nRefs: #12")
        self.assertFalse(parsed["breaking"])
        self.assertEqual(parsed["footers"], [("Refs", "#12")])

    def test_non_conventional_message(self) -> None:
        parsed = parse_commit("Update the readme\n\nMore detail here.")
        self.assertFalse(parsed["conventional"])
        self.assertIsNone(parsed["type"])
        self.assertIsNone(parsed["scope"])
        self.assertFalse(parsed["breaking"])
        self.assertEqual(parsed["subject"], "Update the readme")
        self.assertEqual(parsed["body"], "More detail here.")

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: x")["type"], "feat")

    def test_crlf_line_endings(self) -> None:
        parsed = parse_commit("fix: a\r\n\r\nBREAKING CHANGE: b\r\n")
        self.assertTrue(parsed["breaking"])
        self.assertEqual(parsed["subject"], "a")

    def test_empty_message_raises(self) -> None:
        for bad in ("", "   ", "\n\n"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_commit(bad)

    def test_non_string_raises(self) -> None:
        for bad in (None, 3, b"fix: x"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_commit(bad)  # type: ignore[arg-type]


class TestNextVersionStable(unittest.TestCase):
    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")

    def test_feat_bumps_minor_and_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat: a", "fix: b"]), "1.3.0")

    def test_breaking_bumps_major_and_resets(self) -> None:
        self.assertEqual(
            next_version("1.2.3", ["feat: a", "fix!: b", "fix: c"]), "2.0.0"
        )

    def test_breaking_footer_bumps_major(self) -> None:
        self.assertEqual(
            next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: gone"]), "2.0.0"
        )

    def test_perf_and_revert_bump_patch(self) -> None:
        self.assertEqual(next_version("1.0.0", ["perf: a"]), "1.0.1")
        self.assertEqual(next_version("1.0.0", ["revert: a"]), "1.0.1")

    def test_scoped_feature_bumps_minor(self) -> None:
        self.assertEqual(next_version("2.0.0", ["feat(ui): button"]), "2.1.0")

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: readme", "chore: x"]), "1.2.3")

    def test_non_conventional_commits_do_not_bump(self) -> None:
        self.assertEqual(next_version("1.2.3", ["Update stuff"]), "1.2.3")

    def test_empty_commit_list_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_invalid_base_version_raises(self) -> None:
        for bad in ("1.2", "v1.2.3", "1.2.3-rc.1", "", "a.b.c"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_version(bad, ["fix: x"])

    def test_non_string_base_version_raises(self) -> None:
        with self.assertRaises(TypeError):
            next_version(None, ["fix: x"])  # type: ignore[arg-type]

    def test_empty_commit_message_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.0.0", ["fix: a", ""])


class TestNextVersionZeroMajor(unittest.TestCase):
    def test_breaking_change_bumps_minor_pre_1_0(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: x"]), "0.5.0")

    def test_breaking_footer_bumps_minor_pre_1_0(self) -> None:
        self.assertEqual(
            next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0"
        )

    def test_feature_bumps_patch_pre_1_0(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.4.3")

    def test_fix_bumps_patch_pre_1_0(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")

    def test_breaking_and_feature_pre_1_0(self) -> None:
        self.assertEqual(next_version("0.1.0", ["feat: a", "feat!: b"]), "0.2.0")

    def test_zero_zero_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.0.1", ["fix!: x"]), "0.1.0")

    def test_one_zero_is_not_pre_1_0(self) -> None:
        self.assertEqual(next_version("1.0.0", ["feat: a"]), "1.1.0")
        self.assertEqual(next_version("1.0.0", ["feat!: a"]), "2.0.0")


class TestRenderReleaseNotes(unittest.TestCase):
    def test_sections_are_ordered(self) -> None:
        commits = [
            "chore: tidy",
            "fix: crash on start",
            "feat(cli): add flag",
            "feat!: remove old api",
            "Random message",
        ]
        notes = render_release_notes("2.0.0", commits)
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- remove old api\n"
            "\n"
            "### Features\n"
            "\n"
            "- **cli:** add flag\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- crash on start\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- tidy\n"
            "- Random message\n"
        )
        self.assertEqual(notes, expected)

    def test_empty_sections_are_omitted(self) -> None:
        self.assertEqual(
            render_release_notes("0.1.1", ["fix: a"]),
            "## 0.1.1\n\n### Fixes\n\n- a\n",
        )

    def test_no_commits_renders_header_only(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n")

    def test_breaking_footer_listed_as_breaking(self) -> None:
        notes = render_release_notes("1.0.0", ["fix: a\n\nBREAKING CHANGE: b"])
        self.assertIn("### Breaking Changes\n\n- a\n", notes)
        self.assertNotIn("### Fixes", notes)

    def test_rendering_is_deterministic(self) -> None:
        commits = ["fix: a", "feat: b"]
        self.assertEqual(
            render_release_notes("1.0.0", commits),
            render_release_notes("1.0.0", commits),
        )

    def test_invalid_version_raises(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("1.0", ["fix: a"])


class TestBuildRelease(unittest.TestCase):
    def test_minor_release(self) -> None:
        result = build_release("1.0.0", ["feat: a"])
        self.assertEqual(result["version"], "1.1.0")
        self.assertEqual(result["previous"], "1.0.0")
        self.assertEqual(result["bump"], "minor")
        self.assertIn("## 1.1.0", result["notes"])

    def test_major_release(self) -> None:
        self.assertEqual(build_release("1.0.0", ["feat!: a"])["bump"], "major")

    def test_patch_release(self) -> None:
        self.assertEqual(build_release("1.0.0", ["fix: a"])["bump"], "patch")

    def test_no_release(self) -> None:
        result = build_release("1.0.0", ["docs: a"])
        self.assertEqual(result["version"], "1.0.0")
        self.assertEqual(result["bump"], "none")

    def test_pre_1_0_breaking_is_minor_bump(self) -> None:
        result = build_release("0.4.0", ["feat!: a"])
        self.assertEqual(result["version"], "0.5.0")
        self.assertEqual(result["bump"], "minor")


class TestEdgeCases(unittest.TestCase):
    def test_empty_commit_list_build_release_is_none(self) -> None:
        result = build_release("2.3.4", [])
        self.assertEqual(result["version"], "2.3.4")
        self.assertEqual(result["bump"], "none")
        self.assertEqual(result["notes"], "## 2.3.4\n")

    def test_breaking_footer_and_fix_in_zero_major(self) -> None:
        self.assertEqual(
            next_version("0.9.9", ["fix: a", "fix: b\n\nBREAKING CHANGE: c"]),
            "0.10.0",
        )

    def test_feat_then_breaking_order_does_not_matter(self) -> None:
        self.assertEqual(next_version("3.1.1", ["feat!: a", "feat: b"]), "4.0.0")
        self.assertEqual(next_version("3.1.1", ["feat: b", "feat!: a"]), "4.0.0")

    def test_first_and_last_commit_of_list_both_count(self) -> None:
        self.assertEqual(
            next_version("1.0.0", ["fix: a", "docs: b", "feat: c"]), "1.1.0"
        )
        self.assertEqual(
            next_version("1.0.0", ["docs: a", "chore: b", "fix: c"]), "1.0.1"
        )

    def test_footer_without_blank_line_is_still_footer(self) -> None:
        parsed = parse_commit("fix: a\nBREAKING CHANGE: gone")
        self.assertTrue(parsed["breaking"])
        self.assertEqual(parsed["subject"], "a")

    def test_empty_scope_is_none_or_blank(self) -> None:
        parsed = parse_commit("feat(): x")
        self.assertIsNotNone(parsed["type"])
        self.assertEqual(parsed["subject"], "x")
