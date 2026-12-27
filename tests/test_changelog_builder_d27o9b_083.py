import unittest

from repo_ready.changelog_builder_d27o9b_083 import (
    ConventionalCommit,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_type_and_subject(self) -> None:
        c = parse_commit("fix: handle empty input")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "fix")
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "handle empty input")
        self.assertFalse(c.breaking)
        self.assertIsNone(c.breaking_description)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: Add thing").type, "feat")

    def test_scope_is_captured(self) -> None:
        c = parse_commit("feat(parser): support footers")
        self.assertEqual(c.type, "feat")
        self.assertEqual(c.scope, "parser")
        self.assertEqual(c.subject, "support footers")

    def test_empty_scope_is_treated_as_no_scope(self) -> None:
        c = parse_commit("fix(): tidy")
        self.assertEqual(c.scope, "")
        self.assertEqual(c.subject, "tidy")

    def test_bang_marks_breaking_with_subject_as_description(self) -> None:
        c = parse_commit("feat(api)!: drop v1 endpoints")
        self.assertTrue(c.breaking)
        self.assertEqual(c.scope, "api")
        self.assertIsNone(c.breaking_description)

    def test_breaking_change_footer_marks_breaking(self) -> None:
        msg = "feat: new config\n\nBody text.\n\nBREAKING CHANGE: config keys renamed"
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "config keys renamed")
        self.assertEqual(c.body, "Body text.")
        self.assertEqual(c.footers, (("BREAKING CHANGE", "config keys renamed"),))

    def test_breaking_hyphen_footer_marks_breaking(self) -> None:
        c = parse_commit("fix: x\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "removed flag")

    def test_breaking_footer_continuation_lines_are_joined(self) -> None:
        msg = "feat: x\n\nBREAKING CHANGE: first part\n  second part"
        c = parse_commit(msg)
        self.assertEqual(c.breaking_description, "first part second part")

    def test_non_breaking_footer_is_kept_but_not_breaking(self) -> None:
        c = parse_commit("fix: x\n\nRefs: #123")
        self.assertFalse(c.breaking)
        self.assertEqual(c.footers, (("Refs", "#123"),))

    def test_non_conventional_message_is_not_raised(self) -> None:
        c = parse_commit("Merge branch 'main'\n\nsome details")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "Merge branch 'main'")
        self.assertEqual(c.body, "some details")
        self.assertFalse(c.breaking)

    def test_non_conventional_with_bang_text_is_not_breaking(self) -> None:
        c = parse_commit("oops! something: happened")
        self.assertFalse(c.conventional)
        self.assertFalse(c.breaking)

    def test_missing_space_after_colon_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("fix:no space").conventional)

    def test_crlf_messages_are_normalised(self) -> None:
        c = parse_commit("fix(core): a\r\n\r\nBREAKING CHANGE: b\r\n")
        self.assertEqual(c.scope, "core")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "b")

    def test_non_string_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class TestParseVersion(unittest.TestCase):
    def test_parses_plain_and_v_prefixed(self) -> None:
        self.assertEqual(parse_version("1.2.3"), (1, 2, 3))
        self.assertEqual(parse_version("v0.4.0"), (0, 4, 0))

    def test_rejects_non_semver(self) -> None:
        for bad in ("1.2", "1.2.3-rc1", "01.2.3", "a.b.c"):
            with self.subTest(version=bad), self.assertRaises(ValueError):
                parse_version(bad)


class TestNextVersion(unittest.TestCase):
    def c(self, msg: str) -> ConventionalCommit:
        return parse_commit(msg)

    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", [self.c("fix: x")]), "1.2.4")

    def test_feat_bumps_minor_and_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", [self.c("feat: x")]), "1.3.0")

    def test_breaking_footer_bumps_major_on_stable(self) -> None:
        msg = "fix: x\n\nBREAKING CHANGE: gone"
        self.assertEqual(next_version("1.2.3", [self.c(msg)]), "2.0.0")

    def test_bang_bumps_major_on_stable(self) -> None:
        self.assertEqual(next_version("1.2.3", [self.c("refactor(core)!: x")]), "2.0.0")

    def test_largest_bump_wins(self) -> None:
        commits = [self.c("fix: a"), self.c("feat: b"), self.c("fix: c")]
        self.assertEqual(next_version("1.2.3", commits), "1.3.0")
        commits.append(self.c("feat!: d"))
        self.assertEqual(next_version("1.2.3", commits), "2.0.0")

    def test_no_bumping_commits_keeps_base(self) -> None:
        commits = [self.c("docs: readme"), self.c("chore: deps"), self.c("random text")]
        self.assertEqual(next_version("1.2.3", commits), "1.2.3")

    def test_empty_commit_list_keeps_base(self) -> None:
        self.assertEqual(next_version("0.4.0", []), "0.4.0")

    def test_zero_x_breaking_bumps_minor_not_major(self) -> None:
        self.assertEqual(next_version("0.4.2", [self.c("feat!: x")]), "0.5.0")
        self.assertEqual(next_version("0.4.2", [self.c("fix: x\n\nBREAKING CHANGE: y")]), "0.5.0")

    def test_zero_x_feat_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", [self.c("feat(ui): x")]), "0.5.0")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", [self.c("fix: x")]), "0.4.3")

    def test_zero_x_breaking_outranks_feat(self) -> None:
        commits = [self.c("feat: a"), self.c("feat!: b")]
        self.assertEqual(next_version("0.4.2", commits), "0.5.0")

    def test_non_conventional_commit_does_not_bump(self) -> None:
        self.assertEqual(next_version("0.4.2", [self.c("update stuff")]), "0.4.2")

    def test_v_prefixed_base_returns_plain_version(self) -> None:
        self.assertEqual(next_version("v1.0.0", [self.c("fix: x")]), "1.0.1")

    def test_invalid_base_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.0", [])


class TestRenderReleaseNotes(unittest.TestCase):
    def test_section_order_is_fixed(self) -> None:
        commits = [
            parse_commit("docs: other thing"),
            parse_commit("fix: a bug"),
            parse_commit("feat: a feature"),
            parse_commit("feat!: breaking feature"),
        ]
        out = render_release_notes("1.3.0", commits)
        order = [
            out.index("### Breaking Changes"),
            out.index("### Features"),
            out.index("### Bug Fixes"),
            out.index("### Other Changes"),
        ]
        self.assertEqual(order, sorted(order))

    def test_exact_output(self) -> None:
        commits = [
            parse_commit("feat(api): add export"),
            parse_commit("fix: correct total"),
            parse_commit("Update readme"),
        ]
        expected = (
            "## 1.3.0\n"
            "\n"
            "### Features\n"
            "\n"
            "- **api:** add export\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- correct total\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- Update readme\n"
        )
        self.assertEqual(render_release_notes("1.3.0", commits), expected)

    def test_breaking_entries_use_footer_text_and_only_appear_once(self) -> None:
        commits = [
            parse_commit("feat(core): new thing\n\nBREAKING CHANGE: old API removed"),
            parse_commit("feat!: other"),
        ]
        out = render_release_notes("2.0.0", commits, date="2024-05-01")
        self.assertTrue(out.startswith("## 2.0.0 (2024-05-01)\n"))
        self.assertIn("### Breaking Changes\n\n- **core:** old API removed\n- other\n", out)
        self.assertNotIn("### Features", out)

    def test_empty_sections_are_omitted(self) -> None:
        out = render_release_notes("0.1.1", [parse_commit("fix: x")])
        self.assertNotIn("Breaking", out)
        self.assertNotIn("Features", out)
        self.assertNotIn("Other Changes", out)
        self.assertIn("### Bug Fixes", out)

    def test_deterministic_for_same_input(self) -> None:
        commits = [parse_commit("fix: b"), parse_commit("fix: a")]
        first = render_release_notes("1.0.1", commits)
        self.assertEqual(first, render_release_notes("1.0.1", list(commits)))
        self.assertLess(first.index("- b"), first.index("- a"))

    def test_zero_x_breaking_release_notes(self) -> None:
        out = render_release_notes("0.5.0", [parse_commit("feat!: drop flag")])
        self.assertIn("## 0.5.0", out)
        self.assertIn("### Breaking Changes\n\n- drop flag\n", out)

    def test_invalid_version_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("v", [])


if __name__ == "__main__":
    unittest.main()
