import unittest

from repo_ready.changelog_builder_d24e1_102 import (
    BREAKING_HEADING,
    FEATURE_HEADING,
    FIX_HEADING,
    OTHER_HEADING,
    bump_level,
    build_release,
    next_version,
    parse_commit,
    render_release_notes,
)


class ParseCommitTests(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        c = parse_commit("feat: add export")
        self.assertEqual(c.type, "feat")
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "add export")
        self.assertFalse(c.breaking)
        self.assertTrue(c.conventional)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FIX: x").type, "fix")

    def test_scope_is_parsed(self) -> None:
        c = parse_commit("fix(parser): handle tabs")
        self.assertEqual(c.type, "fix")
        self.assertEqual(c.scope, "parser")
        self.assertEqual(c.subject, "handle tabs")

    def test_bang_marks_breaking_without_footer(self) -> None:
        c = parse_commit("feat(api)!: drop v1 routes")
        self.assertTrue(c.breaking)
        self.assertEqual(c.scope, "api")
        self.assertEqual(c.breaking_notes, ())

    def test_breaking_change_footer_is_detected(self) -> None:
        c = parse_commit("feat: new auth\n\nBody text.\n\nBREAKING CHANGE: tokens expire daily")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_notes, ("tokens expire daily",))
        self.assertEqual(c.body, "Body text.\n\nBREAKING CHANGE: tokens expire daily")

    def test_breaking_hyphen_footer_is_detected(self) -> None:
        c = parse_commit("fix: thing\n\nBREAKING-CHANGE: config key renamed")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_notes, ("config key renamed",))

    def test_lowercase_breaking_change_is_not_a_footer(self) -> None:
        c = parse_commit("fix: thing\n\nbreaking change: not a footer")
        self.assertFalse(c.breaking)
        self.assertEqual(c.breaking_notes, ())

    def test_only_first_line_is_subject(self) -> None:
        c = parse_commit("fix: first line\nsecond line")
        self.assertEqual(c.subject, "first line")

    def test_non_conventional_message_is_kept_verbatim(self) -> None:
        c = parse_commit("Merge branch 'main' into dev")
        self.assertIsNone(c.type)
        self.assertIsNone(c.scope)
        self.assertFalse(c.conventional)
        self.assertFalse(c.breaking)
        self.assertEqual(c.subject, "Merge branch 'main' into dev")

    def test_missing_space_after_colon_is_not_conventional(self) -> None:
        self.assertIsNone(parse_commit("feat:no space").type)

    def test_empty_description_is_not_conventional(self) -> None:
        self.assertIsNone(parse_commit("feat: ").type)

    def test_empty_message_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("   \n ")


class NextVersionTests(unittest.TestCase):
    def test_fix_bumps_patch_on_1x(self) -> None:
        self.assertEqual(next_version("1.2.3", [parse_commit("fix: a")]), "1.2.4")

    def test_feat_bumps_minor_and_resets_patch_on_1x(self) -> None:
        self.assertEqual(next_version("1.2.3", [parse_commit("feat: a")]), "1.3.0")

    def test_breaking_bang_bumps_major_on_1x(self) -> None:
        self.assertEqual(next_version("1.2.3", [parse_commit("fix!: a")]), "2.0.0")

    def test_breaking_footer_bumps_major_on_1x(self) -> None:
        commits = [parse_commit("fix: a\n\nBREAKING CHANGE: b")]
        self.assertEqual(next_version("1.2.3", commits), "2.0.0")

    def test_strongest_level_wins(self) -> None:
        commits = [parse_commit("fix: a"), parse_commit("feat: b"), parse_commit("fix: c")]
        self.assertEqual(next_version("1.2.3", commits), "1.3.0")

    def test_scoped_commit_bumps_like_unscoped(self) -> None:
        self.assertEqual(next_version("1.2.3", [parse_commit("feat(ui): x")]), "1.3.0")
        self.assertEqual(next_version("1.2.3", [parse_commit("fix(ui): x")]), "1.2.4")

    def test_non_conventional_commits_do_not_bump(self) -> None:
        commits = [parse_commit("wip stuff"), parse_commit("docs: readme"), parse_commit("chore: deps")]
        self.assertEqual(next_version("1.2.3", commits), "1.2.3")
        self.assertIsNone(bump_level(commits))

    def test_no_commits_keeps_base(self) -> None:
        self.assertEqual(next_version("v1.2.3", []), "1.2.3")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", [parse_commit("fix: a")]), "0.4.3")

    def test_zero_x_feat_bumps_minor_not_major(self) -> None:
        self.assertEqual(next_version("0.4.2", [parse_commit("feat: a")]), "0.5.0")

    def test_zero_x_breaking_bang_bumps_minor_not_major(self) -> None:
        self.assertEqual(next_version("0.4.2", [parse_commit("feat!: a")]), "0.5.0")

    def test_zero_x_breaking_footer_bumps_minor_not_major(self) -> None:
        commits = [parse_commit("fix: a\n\nBREAKING CHANGE: b")]
        self.assertEqual(next_version("0.4.2", commits), "0.5.0")

    def test_zero_x_breaking_and_fix_bumps_minor_and_resets_patch(self) -> None:
        commits = [parse_commit("fix: a"), parse_commit("feat!: b")]
        self.assertEqual(next_version("0.4.2", commits), "0.5.0")

    def test_zero_x_never_jumps_to_one(self) -> None:
        self.assertEqual(next_version("0.9.9", [parse_commit("feat!: a")]), "0.10.0")

    def test_invalid_base_version_raises(self) -> None:
        for bad in ("1.2", "1.2.3-rc1", "one.two.three", "01.2.3"):
            with self.subTest(base=bad):
                with self.assertRaises(ValueError):
                    next_version(bad, [])


class RenderTests(unittest.TestCase):
    def test_groups_in_fixed_order(self) -> None:
        commits = [
            parse_commit("fix: f1"),
            parse_commit("chore: c1"),
            parse_commit("feat: n1"),
            parse_commit("feat(x)!: b1"),
            parse_commit("random text"),
        ]
        text = render_release_notes("2.0.0", "2024-05-01", commits)
        expected = (
            "## [2.0.0] - 2024-05-01\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **x:** b1\n"
            "\n"
            "### Features\n"
            "\n"
            "- n1\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- f1\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- c1\n"
            "- random text\n"
        )
        self.assertEqual(text, expected)

    def test_breaking_commit_appears_only_once(self) -> None:
        text = render_release_notes("1.0.0", "2024-01-01", [parse_commit("feat!: x")])
        self.assertEqual(text.count("x"), 1)
        self.assertNotIn(f"### {FEATURE_HEADING}", text)

    def test_empty_groups_are_omitted(self) -> None:
        text = render_release_notes("0.1.1", "2024-01-01", [parse_commit("fix: a")])
        self.assertNotIn(BREAKING_HEADING, text)
        self.assertNotIn(FEATURE_HEADING, text)
        self.assertIn(f"### {FIX_HEADING}", text)
        self.assertNotIn(OTHER_HEADING, text)

    def test_no_commits_renders_placeholder(self) -> None:
        text = render_release_notes("0.1.0", "2024-01-01", [])
        self.assertEqual(text, "## [0.1.0] - 2024-01-01\n\n_No changes._\n")

    def test_rendering_is_deterministic(self) -> None:
        messages = ["fix: a", "feat(s): b", "junk"]
        first = render_release_notes("1.0.0", "2024-01-01", [parse_commit(m) for m in messages])
        second = render_release_notes("1.0.0", "2024-01-01", [parse_commit(m) for m in messages])
        self.assertEqual(first, second)

    def test_invalid_date_raises(self) -> None:
        for bad in ("2024-13-01", "2024/01/01", "yesterday"):
            with self.subTest(date=bad):
                with self.assertRaises(ValueError):
                    render_release_notes("1.0.0", bad, [])


class BuildReleaseTests(unittest.TestCase):
    def test_zero_x_release_end_to_end(self) -> None:
        release = build_release(
            "0.2.0",
            "2024-03-10",
            ["feat(core)!: rewrite config\n\nBREAKING CHANGE: yaml only", "fix: typo"],
        )
        self.assertEqual(release.version, "0.3.0")
        self.assertEqual(release.bump, "major")
        self.assertIn("### Breaking Changes\n\n- **core:** rewrite config\n", release.notes)
        self.assertTrue(release.notes.startswith("## [0.3.0] - 2024-03-10\n"))


if __name__ == "__main__":
    unittest.main()
