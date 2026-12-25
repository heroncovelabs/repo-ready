import unittest

from repo_ready.changelog_builder_d25o2_132 import (
    ConventionalCommit,
    build_changelog,
    build_release_notes,
    next_version,
    parse_commit,
    parse_version,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_feat(self) -> None:
        commit = parse_commit("feat: add login")
        self.assertIsInstance(commit, ConventionalCommit)
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "feat")
        self.assertIsNone(commit.scope)
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.subject, "add login")
        self.assertEqual(commit.body, "")
        self.assertEqual(commit.footers, ())
        self.assertFalse(commit.is_breaking)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("fix(parser): handle empty input")
        self.assertEqual(commit.type, "fix")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "handle empty input")

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FEAT: loud").type, "feat")

    def test_breaking_bang_without_scope(self) -> None:
        commit = parse_commit("feat!: drop python 3.8")
        self.assertTrue(commit.breaking)
        self.assertFalse(commit.breaking_footer)
        self.assertTrue(commit.is_breaking)

    def test_breaking_bang_with_scope(self) -> None:
        commit = parse_commit("refactor(api)!: rename endpoint")
        self.assertEqual(commit.scope, "api")
        self.assertTrue(commit.breaking)
        self.assertTrue(commit.is_breaking)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat(core): new engine\n"
            "\n"
            "Explains the engine.\n"
            "\n"
            "BREAKING CHANGE: config file moved\n"
        )
        commit = parse_commit(message)
        self.assertFalse(commit.breaking)
        self.assertTrue(commit.breaking_footer)
        self.assertTrue(commit.is_breaking)
        self.assertEqual(commit.body, "Explains the engine.")
        self.assertEqual(
            commit.footers, (("BREAKING CHANGE", "config file moved"),)
        )

    def test_breaking_change_hyphen_footer_is_normalized(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(commit.breaking_footer)
        self.assertEqual(commit.footers, (("BREAKING CHANGE", "removed flag"),))

    def test_other_footers_are_kept(self) -> None:
        commit = parse_commit("fix: x\n\nReviewed-by: Ann\nRefs: #12")
        self.assertEqual(
            commit.footers, (("Reviewed-by", "Ann"), ("Refs", "#12"))
        )
        self.assertFalse(commit.is_breaking)

    def test_body_and_footer_are_separated(self) -> None:
        message = "fix: x\n\nFirst paragraph.\nSecond line.\n\nRefs: #7"
        commit = parse_commit(message)
        self.assertEqual(commit.body, "First paragraph.\nSecond line.")
        self.assertEqual(commit.footers, (("Refs", "#7"),))

    def test_surrounding_whitespace_is_stripped(self) -> None:
        commit = parse_commit("  \n fix: spaced \n")
        self.assertEqual(commit.raw, "fix: spaced")
        self.assertEqual(commit.subject, "spaced")

    def test_non_conventional_messages(self) -> None:
        for message in (
            "Update readme",
            "just some words",
            "fix missing colon",
            "feat:",
            "feat:   ",
            "(scope): no type",
            "fix(: broken scope",
        ):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertIsNone(commit.subject)
                self.assertFalse(commit.is_breaking)
                self.assertEqual(commit.raw, message.strip())

    def test_empty_message_raises(self) -> None:
        for bad in ("", "   ", "\n\t\n"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_commit(bad)

    def test_non_string_message_raises(self) -> None:
        for bad in (None, b"fix: x", 3, ["fix: x"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_commit(bad)  # type: ignore[arg-type]


class TestParseVersion(unittest.TestCase):
    def test_plain_and_prefixed(self) -> None:
        self.assertEqual(parse_version("1.2.3"), (1, 2, 3))
        self.assertEqual(parse_version("v0.4.0"), (0, 4, 0))

    def test_invalid_versions(self) -> None:
        for bad in ("1.2", "1.2.3.4", "01.2.3", "a.b.c", "1.2.3-rc.1", ""):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_version(bad)

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_version(1)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")

    def test_perf_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["perf: a"]), "1.2.4")

    def test_feat_bumps_minor_and_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")

    def test_breaking_bang_bumps_major(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat!: x", "fix: y"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        message = "fix: x\n\nBREAKING CHANGE: gone"
        self.assertEqual(next_version("1.2.3", [message]), "2.0.0")

    def test_scoped_feat_bumps_minor(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat(ui): button"]), "1.3.0")

    def test_other_types_do_not_bump(self) -> None:
        self.assertEqual(
            next_version("1.2.3", ["docs: a", "chore: b", "ci(x): c"]), "1.2.3"
        )

    def test_non_conventional_commits_do_not_bump(self) -> None:
        self.assertEqual(next_version("1.2.3", ["Update readme"]), "1.2.3")

    def test_empty_commit_list_keeps_version(self) -> None:
        self.assertEqual(next_version("2.0.1", []), "2.0.1")

    def test_zero_x_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: x"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", ["fix: x\n\nBREAKING CHANGE: y"]), "0.5.0"
        )

    def test_zero_x_feat_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: x"]), "0.5.0")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: x"]), "0.4.3")

    def test_major_one_breaking_bumps_major(self) -> None:
        self.assertEqual(next_version("1.0.0", ["feat!: x"]), "2.0.0")

    def test_invalid_base_raises(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", ["fix: x"])

    def test_invalid_commit_list_raises(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", "fix: x")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            next_version("1.0.0", [None])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            next_version("1.0.0", ["  "])


class TestBuildReleaseNotes(unittest.TestCase):
    def test_groups_in_fixed_order(self) -> None:
        notes = build_release_notes(
            [
                "fix: small bug",
                "docs: typo",
                "feat(api): new route",
                "feat!: drop old api",
                "Update readme",
                "perf: faster",
            ],
            "2.0.0",
        )
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking changes\n"
            "\n"
            "- drop old api\n"
            "\n"
            "### Features\n"
            "\n"
            "- api: new route\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- small bug\n"
            "- faster\n"
            "\n"
            "### Other changes\n"
            "\n"
            "- typo\n"
            "- Update readme\n"
        )
        self.assertEqual(notes, expected)

    def test_unreleased_heading_when_no_version(self) -> None:
        self.assertEqual(
            build_release_notes(["fix: a"]),
            "## Unreleased\n\n### Fixes\n\n- a\n",
        )

    def test_empty_sections_are_omitted(self) -> None:
        notes = build_release_notes(["feat: only feature"], "0.1.0")
        self.assertNotIn("Breaking", notes)
        self.assertNotIn("Fixes", notes)
        self.assertNotIn("Other", notes)
        self.assertIn("### Features", notes)

    def test_breaking_footer_goes_to_breaking_group(self) -> None:
        notes = build_release_notes(["fix: x\n\nBREAKING CHANGE: y"], "2.0.0")
        self.assertIn("### Breaking changes\n\n- x\n", notes)
        self.assertNotIn("### Fixes", notes)

    def test_empty_list_renders_heading_only(self) -> None:
        self.assertEqual(build_release_notes([], "1.0.0"), "## 1.0.0\n")

    def test_output_is_deterministic(self) -> None:
        messages = ["fix: b", "feat: a", "chore: c"]
        self.assertEqual(
            build_release_notes(messages, "1.0.0"),
            build_release_notes(messages, "1.0.0"),
        )

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            build_release_notes(["fix: a"], "1.0")
        with self.assertRaises(TypeError):
            build_release_notes("fix: a")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            build_release_notes([""])


class TestBuildChangelog(unittest.TestCase):
    def test_zero_x_breaking_summary(self) -> None:
        summary = build_changelog("0.4.2", ["feat!: x", "fix: y"])
        self.assertEqual(summary.version, "0.5.0")
        self.assertEqual(summary.bump, "minor")
        self.assertEqual(
            summary.markdown,
            "## 0.5.0\n\n### Breaking changes\n\n- x\n\n### Fixes\n\n- y\n",
        )

    def test_major_summary(self) -> None:
        summary = build_changelog("1.4.0", ["feat!: x"])
        self.assertEqual(summary.version, "2.0.0")
        self.assertEqual(summary.bump, "major")

    def test_minor_summary(self) -> None:
        summary = build_changelog("1.4.0", ["feat: x"])
        self.assertEqual((summary.version, summary.bump), ("1.5.0", "minor"))

    def test_patch_summary(self) -> None:
        summary = build_changelog("1.4.0", ["fix: x"])
        self.assertEqual((summary.version, summary.bump), ("1.4.1", "patch"))

    def test_no_bump_summary(self) -> None:
        summary = build_changelog("1.4.0", ["docs: x"])
        self.assertEqual(summary.version, "1.4.0")
        self.assertEqual(summary.bump, "none")
        self.assertEqual(summary.markdown, "## 1.4.0\n\n### Other changes\n\n- x\n")


if __name__ == "__main__":
    unittest.main()
