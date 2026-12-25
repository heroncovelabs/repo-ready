import unittest

from repo_ready.changelog_builder_d25o3_096 import (
    build_release_notes,
    next_version,
    parse_commit,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        item = parse_commit("feat: add export")
        self.assertTrue(item["conventional"])
        self.assertEqual(item["type"], "feat")
        self.assertIsNone(item["scope"])
        self.assertFalse(item["breaking"])
        self.assertEqual(item["subject"], "add export")
        self.assertIsNone(item["breaking_description"])
        self.assertEqual(item["footers"], [])

    def test_scope_and_type_is_lowercased(self) -> None:
        item = parse_commit("FIX(parser): handle empty input")
        self.assertEqual(item["type"], "fix")
        self.assertEqual(item["scope"], "parser")
        self.assertEqual(item["subject"], "handle empty input")

    def test_breaking_marker_in_header(self) -> None:
        item = parse_commit("feat(api)!: drop v1 endpoints")
        self.assertTrue(item["conventional"])
        self.assertEqual(item["scope"], "api")
        self.assertTrue(item["breaking"])
        self.assertIsNone(item["breaking_description"])
        self.assertEqual(item["subject"], "drop v1 endpoints")

    def test_breaking_change_footer(self) -> None:
        message = "fix: adjust config\n\nBody text.\n\nBREAKING CHANGE: keys renamed"
        item = parse_commit(message)
        self.assertTrue(item["breaking"])
        self.assertEqual(item["type"], "fix")
        self.assertEqual(item["breaking_description"], "keys renamed")
        self.assertEqual(
            item["footers"],
            [{"token": "BREAKING CHANGE", "value": "keys renamed"}],
        )

    def test_breaking_change_hyphen_footer(self) -> None:
        item = parse_commit("feat: x\n\nBREAKING-CHANGE: new format")
        self.assertTrue(item["breaking"])
        self.assertEqual(item["breaking_description"], "new format")

    def test_other_footers_are_collected_without_breaking(self) -> None:
        item = parse_commit("fix: x\n\nRefs: #12\nReviewed-by: Ann")
        self.assertFalse(item["breaking"])
        self.assertEqual(
            item["footers"],
            [
                {"token": "Refs", "value": "#12"},
                {"token": "Reviewed-by", "value": "Ann"},
            ],
        )

    def test_crlf_line_endings(self) -> None:
        item = parse_commit("feat: a\r\n\r\nBREAKING CHANGE: b")
        self.assertTrue(item["breaking"])
        self.assertEqual(item["breaking_description"], "b")

    def test_non_conventional_message(self) -> None:
        item = parse_commit("  Merge branch 'main'  ")
        self.assertFalse(item["conventional"])
        self.assertIsNone(item["type"])
        self.assertIsNone(item["scope"])
        self.assertFalse(item["breaking"])
        self.assertEqual(item["subject"], "Merge branch 'main'")
        self.assertEqual(item["header"], "Merge branch 'main'")

    def test_empty_scope_is_not_conventional(self) -> None:
        item = parse_commit("feat(): nothing")
        self.assertFalse(item["conventional"])

    def test_missing_space_after_colon_is_not_conventional(self) -> None:
        item = parse_commit("feat:nothing")
        self.assertFalse(item["conventional"])

    def test_non_string_raises_type_error(self) -> None:
        for bad in (None, b"feat: x", 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_commit(bad)  # type: ignore[arg-type]

    def test_empty_or_blank_raises_value_error(self) -> None:
        for bad in ("", "   ", "\n\n"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_commit(bad)


class TestNextVersion(unittest.TestCase):
    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")

    def test_feat_bumps_minor_and_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat: a", "fix: b"]), "1.3.0")

    def test_breaking_bumps_major_and_resets(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat!: x", "feat: y"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        message = "fix: x\n\nBREAKING CHANGE: gone"
        self.assertEqual(next_version("1.2.3", [message]), "2.0.0")

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(
            next_version("1.2.3", ["chore: tidy", "Merge branch 'x'"]), "1.2.3"
        )

    def test_empty_commit_list_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_zero_x_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat!: x"]), "0.3.0")
        self.assertEqual(
            next_version("0.2.3", ["fix: x\n\nBREAKING CHANGE: y"]), "0.3.0"
        )

    def test_zero_x_feat_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat: a"]), "0.3.0")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.2.3", ["fix: a"]), "0.2.4")

    def test_zero_zero_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.0.1", ["feat!: x"]), "0.1.0")

    def test_one_zero_zero_breaking_bumps_major(self) -> None:
        self.assertEqual(next_version("1.0.0", ["fix!: x"]), "2.0.0")

    def test_generic_iterable_is_accepted(self) -> None:
        self.assertEqual(next_version("1.0.0", (m for m in ["feat: a"])), "1.1.0")

    def test_invalid_base_version_raises(self) -> None:
        for bad in ("1.2", "v1.2.3", "1.2.3-rc.1", "01.2.3", "", "a.b.c"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_version(bad, ["fix: a"])

    def test_non_string_base_version_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            next_version(None, ["fix: a"])  # type: ignore[arg-type]

    def test_bad_commit_inputs_raise(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", "fix: a")
        with self.assertRaises(TypeError):
            next_version("1.0.0", [1])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            next_version("1.0.0", ["fix: a", "  "])


class TestBuildReleaseNotes(unittest.TestCase):
    def test_grouped_notes_in_fixed_order(self) -> None:
        commits = [
            "fix(api): handle x",
            "feat!: drop y",
            "feat: add z",
            "chore: tidy",
            "Merge x",
        ]
        expected = (
            "## [2.0.0]\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- drop y\n"
            "\n"
            "### Features\n"
            "\n"
            "- add z\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- **api:** handle x\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- chore: tidy\n"
            "- Merge x\n"
        )
        self.assertEqual(build_release_notes(commits, "2.0.0"), expected)

    def test_breaking_commit_listed_only_under_breaking(self) -> None:
        text = build_release_notes(["feat: a\n\nBREAKING CHANGE: b"], "1.0.0")
        self.assertIn("### Breaking Changes\n\n- a\n", text)
        self.assertNotIn("### Features", text)

    def test_unreleased_heading_when_no_version(self) -> None:
        text = build_release_notes(["fix: a"])
        self.assertEqual(text, "## Unreleased\n\n### Fixes\n\n- a\n")

    def test_no_commits_gives_heading_only(self) -> None:
        self.assertEqual(build_release_notes([], "0.1.0"), "## [0.1.0]\n")

    def test_output_is_deterministic(self) -> None:
        commits = ["fix: b", "feat: a"]
        self.assertEqual(
            build_release_notes(commits, "1.0.0"),
            build_release_notes(commits, "1.0.0"),
        )

    def test_invalid_version_raises(self) -> None:
        with self.assertRaises(ValueError):
            build_release_notes(["fix: a"], "1.0")
        with self.assertRaises(TypeError):
            build_release_notes(["fix: a"], 1)  # type: ignore[arg-type]

    def test_empty_commit_message_raises(self) -> None:
        with self.assertRaises(ValueError):
            build_release_notes(["fix: a", ""])


if __name__ == "__main__":
    unittest.main()
