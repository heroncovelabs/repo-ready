import json
import unittest

from repo_ready.changelog_builder_d25o2_032 import (
    build_release,
    determine_bump,
    next_version,
    parse_commit,
    parse_commits,
    parse_version,
    render_changelog,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_conventional_commit(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)
        self.assertIsNone(commit.breaking_description)

    def test_scoped_commit_and_type_is_lowercased(self) -> None:
        commit = parse_commit("Feat(api): add endpoint")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.subject, "add endpoint")
        self.assertFalse(commit.breaking)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("feat(api)!: drop v1 routes")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_description)
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.subject, "drop v1 routes")

    def test_breaking_change_footer(self) -> None:
        message = "fix: rework parser\n\nBody text.\n\nBREAKING CHANGE: config keys renamed"
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "config keys renamed")
        self.assertEqual(commit.subject, "rework parser")
        self.assertEqual(commit.raw, message)

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("chore: x\n\nBREAKING-CHANGE: moved file")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "moved file")

    def test_non_conventional_commit(self) -> None:
        commit = parse_commit("Update the readme\n\nMore detail.")
        self.assertFalse(commit.conventional)
        self.assertIsNone(commit.type)
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "Update the readme")
        self.assertFalse(commit.breaking)

    def test_missing_space_or_subject_is_non_conventional(self) -> None:
        for message in ("feat:x", "feat:", "feat(): empty scope", "fix(api) no colon"):
            with self.subTest(message=message):
                self.assertFalse(parse_commit(message).conventional)

    def test_empty_and_non_string_inputs_raise(self) -> None:
        for bad in ("", "   \n  "):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_commit(bad)
        for bad in (None, 3, b"fix: x"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_commit(bad)  # type: ignore[arg-type]

    def test_parse_commits_keeps_order(self) -> None:
        parsed = parse_commits(["fix: a", "junk"])
        self.assertEqual([c.conventional for c in parsed], [True, False])
        with self.assertRaises(TypeError):
            parse_commits("fix: a")  # type: ignore[arg-type]


class TestVersionParsing(unittest.TestCase):
    def test_parse_version(self) -> None:
        self.assertEqual(parse_version("1.2.3"), (1, 2, 3))
        self.assertEqual(parse_version("v0.10.0"), (0, 10, 0))

    def test_invalid_versions(self) -> None:
        for bad in ("1.2", "01.2.3", "1.2.3-rc.1", "", "a.b.c"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_version(bad)
        with self.assertRaises(TypeError):
            parse_version(None)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_breaking_footer_bumps_major_after_1x(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: x\n\nBREAKING CHANGE: y"]), "2.0.0")

    def test_bang_bumps_major_after_1x(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat!: y"]), "2.0.0")

    def test_feat_and_fix_after_1x(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat(ui): button"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["fix: crash"]), "1.2.4")

    def test_feat_outranks_fix_in_same_batch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")

    def test_no_bump_returns_base(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: readme", "junk"]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_zero_x_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.3.0", ["feat!: y"]), "0.4.0")
        self.assertEqual(determine_bump("0.3.0", ["fix!: y"]), "minor")

    def test_zero_x_feat_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.3.0", ["feat: x"]), "0.3.1")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.3.0", ["fix: x"]), "0.3.1")

    def test_zero_x_no_bump(self) -> None:
        self.assertEqual(next_version("0.3.0", ["chore: x"]), "0.3.0")

    def test_v_prefixed_base_returns_plain_version(self) -> None:
        self.assertEqual(next_version("v1.0.0", ["fix: a"]), "1.0.1")

    def test_determine_bump_kinds(self) -> None:
        self.assertEqual(determine_bump("1.0.0", ["feat: a"]), "minor")
        self.assertEqual(determine_bump("1.0.0", ["fix: a"]), "patch")
        self.assertEqual(determine_bump("1.0.0", ["chore: a"]), "none")
        self.assertEqual(determine_bump("1.0.0", ["feat!: a"]), "major")

    def test_invalid_base_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.0", ["fix: a"])


class TestRenderChangelog(unittest.TestCase):
    def test_groups_are_ordered_and_scoped(self) -> None:
        notes = render_changelog(
            "2.0.0",
            "2024-05-01",
            [
                "docs: readme",
                "fix: crash",
                "feat(ui): new button",
                "feat!: remove legacy api",
            ],
        )
        expected = (
            "## [2.0.0] - 2024-05-01\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- remove legacy api\n"
            "\n"
            "### Features\n"
            "\n"
            "- **ui**: new button\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- crash\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- readme\n"
        )
        self.assertEqual(notes, expected)

    def test_empty_groups_are_omitted(self) -> None:
        notes = render_changelog("0.1.1", "2024-01-02", ["fix: a"])
        self.assertEqual(
            notes, "## [0.1.1] - 2024-01-02\n\n### Fixes\n\n- a\n"
        )

    def test_non_conventional_commits_go_to_other(self) -> None:
        notes = render_changelog("0.1.0", "2024-01-02", ["Initial import"])
        self.assertIn("### Other Changes\n\n- Initial import\n", notes)
        self.assertNotIn("### Fixes", notes)

    def test_breaking_commit_is_listed_once(self) -> None:
        notes = render_changelog("2.0.0", "2024-01-02", ["feat: a\n\nBREAKING CHANGE: b"])
        self.assertEqual(notes.count("- a"), 1)
        self.assertNotIn("### Features", notes)

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            render_changelog("1.0.0", "2024-02-30", ["fix: a"])
        with self.assertRaises(ValueError):
            render_changelog("1.0.0", "2024-1-01", ["fix: a"])
        with self.assertRaises(TypeError):
            render_changelog("1.0.0", None, ["fix: a"])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            render_changelog("bad", "2024-01-01", ["fix: a"])


class TestBuildRelease(unittest.TestCase):
    def test_build_release_result(self) -> None:
        result = build_release(
            "1.2.3",
            "2024-05-01",
            ["feat(ui): new button", "fix: crash", "feat!: remove legacy api"],
        )
        self.assertEqual(result["version"], "2.0.0")
        self.assertEqual(result["bump"], "major")
        self.assertEqual(result["commits"], 3)
        self.assertEqual(result["breaking"], 1)
        self.assertIn("## [2.0.0] - 2024-05-01\n", result["notes"])
        self.assertEqual(json.loads(json.dumps(result)), result)

    def test_build_release_without_bump(self) -> None:
        result = build_release("0.3.0", "2024-05-01", ["docs: x"])
        self.assertEqual(result["version"], "0.3.0")
        self.assertEqual(result["bump"], "none")
        self.assertEqual(result["breaking"], 0)

    def test_build_release_rejects_string_messages(self) -> None:
        with self.assertRaises(TypeError):
            build_release("1.0.0", "2024-01-01", "fix: a")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
