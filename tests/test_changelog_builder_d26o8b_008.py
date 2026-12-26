import unittest

from repo_ready.changelog_builder_d26o8b_008 import (
    ConventionalCommit,
    build_release,
    compute_next_version,
    parse_commit,
    parse_commits,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_feature(self) -> None:
        commit = parse_commit("feat: add login")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "feat")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "add login")
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.footers, ())

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FIX: crash").type, "fix")

    def test_scoped_commit(self) -> None:
        commit = parse_commit("fix(parser): handle empty input")
        self.assertEqual(commit.type, "fix")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)

    def test_bang_marks_breaking_with_subject_description(self) -> None:
        commit = parse_commit("feat(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.breaking_description, "drop v1 endpoints")

    def test_breaking_change_footer(self) -> None:
        message = (
            "refactor: rework config\n"
            "\n"
            "Longer explanation.\n"
            "\n"
            "BREAKING CHANGE: config file moved to config/app.toml"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(
            commit.breaking_description, "config file moved to config/app.toml"
        )
        self.assertEqual(commit.subject, "rework config")
        self.assertEqual(
            commit.footers,
            (("BREAKING CHANGE", "config file moved to config/app.toml"),),
        )

    def test_breaking_change_hyphen_footer_and_other_footers(self) -> None:
        message = (
            "feat: new thing\n"
            "\n"
            "Reviewed-by: Ann\n"
            "BREAKING-CHANGE: removed old flag"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "removed old flag")
        self.assertIn(("Reviewed-by", "Ann"), commit.footers)

    def test_body_text_is_not_a_breaking_footer(self) -> None:
        commit = parse_commit("fix: thing\n\nThis is not BREAKING CHANGE: at all")
        self.assertFalse(commit.breaking)

    def test_non_conventional_message_is_kept(self) -> None:
        commit = parse_commit("Update the readme\n\nmore detail")
        self.assertFalse(commit.conventional)
        self.assertEqual(commit.type, "")
        self.assertEqual(commit.subject, "Update the readme")
        self.assertEqual(commit.body, "more detail")
        self.assertFalse(commit.breaking)

    def test_missing_subject_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:").conventional)
        self.assertFalse(parse_commit("feat:   ").conventional)

    def test_missing_colon_space_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat add login").conventional)

    def test_empty_scope_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("fix(): thing").conventional)

    def test_crlf_message_is_parsed(self) -> None:
        commit = parse_commit("fix: a\r\n\r\nBREAKING CHANGE: b\r\n")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_description, "b")

    def test_raw_is_preserved(self) -> None:
        message = "feat: x\n"
        self.assertEqual(parse_commit(message).raw, message)

    def test_non_string_raises_type_error(self) -> None:
        for bad in (None, 1, b"feat: x"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_commit(bad)  # type: ignore[arg-type]

    def test_empty_message_raises_value_error(self) -> None:
        for bad in ("", "   ", "\n\n"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_commit(bad)

    def test_parse_commits_keeps_order(self) -> None:
        commits = parse_commits(["fix: a", "feat: b"])
        self.assertEqual([c.type for c in commits], ["fix", "feat"])

    def test_parse_commits_rejects_bare_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_commits("fix: a")


def _c(message: str) -> ConventionalCommit:
    return parse_commit(message)


class TestNextVersion(unittest.TestCase):
    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(compute_next_version("1.2.3", [_c("fix: a")]), "1.2.4")

    def test_perf_bumps_patch(self) -> None:
        self.assertEqual(compute_next_version("1.2.3", [_c("perf: a")]), "1.2.4")

    def test_feat_bumps_minor_and_resets_patch(self) -> None:
        commits = [_c("fix: a"), _c("feat(ui): b")]
        self.assertEqual(compute_next_version("1.2.3", commits), "1.3.0")

    def test_breaking_bang_bumps_major(self) -> None:
        self.assertEqual(
            compute_next_version("1.2.3", [_c("feat!: gone")]), "2.0.0"
        )

    def test_breaking_footer_bumps_major(self) -> None:
        commit = _c("fix: a\n\nBREAKING CHANGE: b")
        self.assertEqual(compute_next_version("1.2.3", [commit]), "2.0.0")

    def test_no_releasable_commits_keeps_version(self) -> None:
        commits = [_c("docs: readme"), _c("chore: ci"), _c("random text")]
        self.assertEqual(compute_next_version("1.2.3", commits), "1.2.3")

    def test_empty_commit_list_keeps_version(self) -> None:
        self.assertEqual(compute_next_version("0.4.0", []), "0.4.0")

    def test_zero_x_breaking_bumps_minor(self) -> None:
        self.assertEqual(
            compute_next_version("0.4.2", [_c("feat!: gone")]), "0.5.0"
        )

    def test_zero_x_feat_bumps_patch(self) -> None:
        self.assertEqual(compute_next_version("0.4.2", [_c("feat: a")]), "0.4.3")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(compute_next_version("0.4.2", [_c("fix: a")]), "0.4.3")

    def test_one_point_zero_is_not_pre_release_rule(self) -> None:
        self.assertEqual(compute_next_version("1.0.0", [_c("feat: a")]), "1.1.0")
        self.assertEqual(
            compute_next_version("1.0.0", [_c("feat!: a")]), "2.0.0"
        )

    def test_highest_bump_wins_in_0x(self) -> None:
        commits = [_c("fix: a"), _c("feat: b"), _c("feat!: c")]
        self.assertEqual(compute_next_version("0.9.9", commits), "0.10.0")

    def test_non_conventional_commits_do_not_bump(self) -> None:
        self.assertEqual(
            compute_next_version("2.0.0", [_c("Initial work")]), "2.0.0"
        )

    def test_v_prefixed_base_is_accepted(self) -> None:
        self.assertEqual(compute_next_version("v1.0.0", [_c("fix: a")]), "1.0.1")

    def test_invalid_base_version_raises(self) -> None:
        for bad in ("1.0", "1.0.0-rc.1", "a.b.c", "", "01.0.0"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                compute_next_version(bad, [])

    def test_non_string_base_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            compute_next_version(None, [])  # type: ignore[arg-type]

    def test_non_commit_items_raise_type_error(self) -> None:
        with self.assertRaises(TypeError):
            compute_next_version("1.0.0", ["fix: a"])  # type: ignore[list-item]


class TestRenderReleaseNotes(unittest.TestCase):
    def test_sections_are_ordered(self) -> None:
        commits = [
            _c("chore: tidy"),
            _c("fix: crash"),
            _c("feat: login"),
            _c("feat!: remove old api"),
        ]
        notes = render_release_notes(commits, "2.0.0")
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- remove old api\n"
            "\n"
            "### Features\n"
            "\n"
            "- login\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- crash\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- tidy\n"
        )
        self.assertEqual(notes, expected)

    def test_scope_is_bolded(self) -> None:
        notes = render_release_notes([_c("fix(core): a")])
        self.assertIn("- **core:** a", notes)

    def test_breaking_footer_description_is_listed(self) -> None:
        notes = render_release_notes([_c("feat: a\n\nBREAKING CHANGE: b")])
        self.assertIn("### Breaking Changes", notes)
        self.assertIn("- a (b)", notes)
        self.assertNotIn("### Features", notes)

    def test_non_conventional_goes_to_other(self) -> None:
        notes = render_release_notes([_c("Plain message")])
        self.assertEqual(notes, "### Other Changes\n\n- Plain message\n")

    def test_empty_sections_are_omitted(self) -> None:
        notes = render_release_notes([_c("fix: a")], "1.0.1")
        self.assertNotIn("Features", notes)
        self.assertNotIn("Breaking", notes)
        self.assertEqual(notes, "## 1.0.1\n\n### Fixes\n\n- a\n")

    def test_no_commits_and_no_version_is_empty(self) -> None:
        self.assertEqual(render_release_notes([]), "")

    def test_no_commits_with_version_only_heading(self) -> None:
        self.assertEqual(render_release_notes([], "1.0.0"), "## 1.0.0\n")

    def test_input_order_is_kept_within_section(self) -> None:
        notes = render_release_notes([_c("fix: b"), _c("fix: a")])
        self.assertLess(notes.index("- b"), notes.index("- a"))

    def test_rendering_is_deterministic(self) -> None:
        commits = [_c("feat: a"), _c("fix: b")]
        self.assertEqual(render_release_notes(commits, "1.0.0"),
                         render_release_notes(commits, "1.0.0"))

    def test_invalid_version_arguments(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes([], "  ")
        with self.assertRaises(TypeError):
            render_release_notes([], 3)  # type: ignore[arg-type]

    def test_non_commit_items_raise_type_error(self) -> None:
        with self.assertRaises(TypeError):
            render_release_notes(["fix: a"])  # type: ignore[list-item]


class TestBuildRelease(unittest.TestCase):
    def test_full_release_result(self) -> None:
        result = build_release(
            "0.4.0", ["feat: login", "fix(db): timeout", "docs: readme"]
        )
        self.assertEqual(result["version"], "0.4.1")
        self.assertEqual(result["bump"], "patch")
        self.assertEqual(len(result["commits"]), 3)
        self.assertTrue(result["notes"].startswith("## 0.4.1\n"))

    def test_major_bump_result(self) -> None:
        result = build_release("1.4.0", ["feat!: break"])
        self.assertEqual(result["version"], "2.0.0")
        self.assertEqual(result["bump"], "major")

    def test_no_release_result(self) -> None:
        result = build_release("1.4.0", ["docs: a"])
        self.assertEqual(result["version"], "1.4.0")
        self.assertEqual(result["bump"], "none")
        self.assertEqual(result["notes"], "## 1.4.0\n\n### Other Changes\n\n- a\n")

    def test_heading_override(self) -> None:
        result = build_release("1.0.0", ["fix: a"], version="1.0.1-rc.1")
        self.assertEqual(result["version"], "1.0.1")
        self.assertTrue(result["notes"].startswith("## 1.0.1-rc.1\n"))

    def test_invalid_message_raises(self) -> None:
        with self.assertRaises(ValueError):
            build_release("1.0.0", ["fix: a", ""])


if __name__ == "__main__":
    unittest.main()
