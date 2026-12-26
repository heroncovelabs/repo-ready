import unittest

from repo_ready.changelog_builder_d26o7b_120 import (
    bump_level,
    group_commits,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_type_scope_and_subject(self) -> None:
        c = parse_commit("feat(parser): add token streaming")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "feat")
        self.assertEqual(c.scope, "parser")
        self.assertEqual(c.subject, "add token streaming")
        self.assertFalse(c.breaking)
        self.assertIsNone(c.breaking_description)

    def test_type_is_lowercased_and_scope_optional(self) -> None:
        c = parse_commit("FIX: handle empty input")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "fix")
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "handle empty input")

    def test_body_is_separated_from_header(self) -> None:
        c = parse_commit("fix: crash\n\nLonger explanation\nover two lines.\n")
        self.assertEqual(c.subject, "crash")
        self.assertEqual(c.body, "Longer explanation\nover two lines.")

    def test_breaking_bang_marker(self) -> None:
        c = parse_commit("feat(api)!: drop v1 endpoints")
        self.assertTrue(c.conventional)
        self.assertTrue(c.breaking)
        self.assertEqual(c.scope, "api")
        self.assertIsNone(c.breaking_description)

    def test_breaking_change_footer_with_colon(self) -> None:
        c = parse_commit(
            "feat: new config format\n\nBREAKING CHANGE: config.yaml is no longer read"
        )
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "config.yaml is no longer read")
        self.assertEqual(c.type, "feat")

    def test_breaking_change_footer_hyphenated_token(self) -> None:
        c = parse_commit("fix: rename\n\nBREAKING-CHANGE: foo() renamed to bar()")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "foo() renamed to bar()")

    def test_breaking_footer_must_be_at_line_start(self) -> None:
        c = parse_commit("fix: thing\n\nnot a BREAKING CHANGE: just prose")
        self.assertFalse(c.breaking)
        self.assertIsNone(c.breaking_description)

    def test_breaking_text_in_subject_is_not_a_footer(self) -> None:
        c = parse_commit("docs: explain BREAKING CHANGE: footers")
        self.assertTrue(c.conventional)
        self.assertFalse(c.breaking)

    def test_non_conventional_message_is_kept_as_other(self) -> None:
        c = parse_commit("Update the readme\n\nmore detail")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "Update the readme")
        self.assertFalse(c.breaking)
        self.assertEqual(c.body, "more detail")

    def test_non_conventional_message_with_breaking_footer_is_breaking(self) -> None:
        c = parse_commit("reworked things\n\nBREAKING CHANGE: API removed")
        self.assertFalse(c.conventional)
        self.assertTrue(c.breaking)

    def test_empty_scope_or_empty_subject_is_not_conventional(self) -> None:
        self.assertFalse(parse_commit("feat(): nothing").conventional)
        self.assertFalse(parse_commit("feat:   ").conventional)
        self.assertFalse(parse_commit("feat missing colon").conventional)

    def test_empty_message_does_not_raise(self) -> None:
        c = parse_commit("")
        self.assertFalse(c.conventional)
        self.assertEqual(c.subject, "")


class TestParseVersion(unittest.TestCase):
    def test_parses_plain_and_v_prefixed(self) -> None:
        self.assertEqual(str(parse_version("1.2.3")), "1.2.3")
        self.assertEqual(str(parse_version("v0.4.0")), "0.4.0")

    def test_rejects_prerelease_and_garbage(self) -> None:
        for bad in ("1.2", "1.2.3-rc.1", "01.2.3", "a.b.c"):
            with self.subTest(version=bad):
                with self.assertRaises(ValueError):
                    parse_version(bad)


class TestNextVersionStable(unittest.TestCase):
    def test_fix_bumps_patch(self) -> None:
        commits = [parse_commit("fix: a")]
        self.assertEqual(next_version("1.2.3", commits), "1.2.4")

    def test_feat_bumps_minor_and_resets_patch(self) -> None:
        commits = [parse_commit("fix: a"), parse_commit("feat(ui): b")]
        self.assertEqual(next_version("1.2.3", commits), "1.3.0")

    def test_breaking_bumps_major_and_resets_lower_parts(self) -> None:
        commits = [parse_commit("feat: a"), parse_commit("refactor!: b")]
        self.assertEqual(next_version("1.2.3", commits), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        commits = [parse_commit("fix: x\n\nBREAKING CHANGE: y")]
        self.assertEqual(next_version("3.4.5", commits), "4.0.0")

    def test_no_releasable_commits_keeps_base(self) -> None:
        commits = [parse_commit("docs: readme"), parse_commit("chore: ci")]
        self.assertEqual(next_version("1.2.3", commits), "1.2.3")
        self.assertIsNone(bump_level(commits, parse_version("1.2.3")))

    def test_non_conventional_commits_do_not_release(self) -> None:
        commits = [parse_commit("tweaks everywhere")]
        self.assertEqual(next_version("1.2.3", commits), "1.2.3")

    def test_empty_commit_list(self) -> None:
        self.assertEqual(next_version("1.2.3", []), "1.2.3")


class TestNextVersionPre1(unittest.TestCase):
    def test_breaking_bumps_minor_for_0x(self) -> None:
        commits = [parse_commit("feat!: drop thing")]
        self.assertEqual(next_version("0.4.2", commits), "0.5.0")

    def test_breaking_footer_bumps_minor_for_0x(self) -> None:
        commits = [parse_commit("fix: y\n\nBREAKING CHANGE: gone")]
        self.assertEqual(next_version("0.4.2", commits), "0.5.0")

    def test_feat_bumps_patch_for_0x(self) -> None:
        commits = [parse_commit("feat(cli): new flag")]
        self.assertEqual(next_version("0.4.2", commits), "0.4.3")

    def test_fix_bumps_patch_for_0x(self) -> None:
        commits = [parse_commit("fix: edge case")]
        self.assertEqual(next_version("0.4.2", commits), "0.4.3")

    def test_breaking_and_feat_together_for_0x_bump_minor_only(self) -> None:
        commits = [parse_commit("feat: a"), parse_commit("feat!: b")]
        self.assertEqual(next_version("0.4.2", commits), "0.5.0")

    def test_no_releasable_commits_for_0x_keeps_base(self) -> None:
        self.assertEqual(next_version("0.4.2", [parse_commit("ci: x")]), "0.4.2")

    def test_one_x_breaking_still_major(self) -> None:
        commits = [parse_commit("feat!: drop")]
        self.assertEqual(next_version("1.0.0", commits), "2.0.0")


class TestGroupingAndRendering(unittest.TestCase):
    def test_groups_are_in_fixed_order(self) -> None:
        commits = [
            parse_commit("docs: d"),
            parse_commit("fix: f"),
            parse_commit("feat: a"),
            parse_commit("feat!: big"),
            parse_commit("random text"),
        ]
        names = [name for name, _ in group_commits(commits)]
        self.assertEqual(names, ["Breaking Changes", "Features", "Fixes", "Other Changes"])

    def test_breaking_commit_listed_only_under_breaking(self) -> None:
        commits = [parse_commit("feat(x)!: big")]
        groups = dict(group_commits(commits))
        self.assertEqual(list(groups), ["Breaking Changes"])
        self.assertEqual(len(groups["Breaking Changes"]), 1)

    def test_render_full_document(self) -> None:
        commits = [
            parse_commit("docs: readme"),
            parse_commit("fix(core): null pointer"),
            parse_commit("feat(api): add list endpoint"),
            parse_commit("feat!: remove legacy auth\n\nBREAKING CHANGE: use tokens"),
            parse_commit("misc change"),
        ]
        expected = (
            "## [2.0.0] - 2024-05-01\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- remove legacy auth (use tokens)\n"
            "\n"
            "### Features\n"
            "\n"
            "- **api**: add list endpoint\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- **core**: null pointer\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- readme\n"
            "- misc change\n"
        )
        self.assertEqual(render_release_notes("2.0.0", commits, date="2024-05-01"), expected)

    def test_render_is_deterministic(self) -> None:
        commits = [parse_commit("fix: a"), parse_commit("feat: b")]
        self.assertEqual(
            render_release_notes("1.0.0", commits),
            render_release_notes("1.0.0", list(commits)),
        )

    def test_render_without_date_and_skips_empty_sections(self) -> None:
        notes = render_release_notes("0.1.1", [parse_commit("fix: a")])
        self.assertEqual(notes, "## [0.1.1]\n\n### Fixes\n\n- a\n")
        self.assertNotIn("Breaking Changes", notes)
        self.assertNotIn("Features", notes)

    def test_render_empty_commit_list_has_only_heading(self) -> None:
        self.assertEqual(render_release_notes("0.1.0", [], date="2024-01-02"), "## [0.1.0] - 2024-01-02\n")


if __name__ == "__main__":
    unittest.main()
