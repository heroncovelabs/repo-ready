import unittest

from repo_ready.changelog_builder_d27o10c_118 import (
    Commit,
    build_release,
    next_version,
    parse_commit,
    parse_semver,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_type_scope_subject(self) -> None:
        commit = parse_commit("feat(cli): add --json flag")
        self.assertEqual(
            commit,
            Commit(type="feat", subject="add --json flag", scope="cli", conventional=True),
        )

    def test_type_without_scope_is_lowercased(self) -> None:
        commit = parse_commit("FIX: handle empty lockfile")
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)
        self.assertFalse(commit.breaking)

    def test_blank_scope_is_none(self) -> None:
        self.assertIsNone(parse_commit("fix(): blank scope").scope)

    def test_only_subject_line_used_for_header(self) -> None:
        commit = parse_commit("fix: subject\r\n\r\nBody text here")
        self.assertEqual(commit.subject, "subject")
        self.assertIsNone(commit.breaking_note)
        self.assertFalse(commit.breaking)

    def test_rejects_non_string_and_blank(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            parse_commit("   \n")

    def test_breaking_bang_marker(self) -> None:
        commit = parse_commit("refactor(api)!: drop legacy endpoint")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_note)
        self.assertEqual(commit.group, "Breaking Changes")

    def test_breaking_change_footer(self) -> None:
        message = "feat(auth): switch to tokens\n\nBody.\n\nBREAKING CHANGE: cookies are gone"
        commit = parse_commit(message)
        self.assertEqual(commit.type, "feat")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "cookies are gone")
        self.assertEqual(commit.group, "Breaking Changes")

    def test_breaking_change_footer_hyphenated_form(self) -> None:
        commit = parse_commit("fix: thing\n\nBREAKING-CHANGE: config key renamed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "config key renamed")

    def test_breaking_footer_is_case_sensitive(self) -> None:
        commit = parse_commit("fix: thing\n\nbreaking change: not a footer")
        self.assertFalse(commit.breaking)
        self.assertIsNone(commit.breaking_note)

    def test_breaking_footer_without_note(self) -> None:
        commit = parse_commit("fix: thing\n\nBREAKING CHANGE:")
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.breaking_note)

    def test_non_conventional_message(self) -> None:
        commit = parse_commit("Merge pull request #20 from org/branch")
        self.assertEqual(
            commit,
            Commit(
                type=None,
                subject="Merge pull request #20 from org/branch",
                conventional=False,
            ),
        )
        self.assertEqual(commit.group, "Other Changes")

    def test_malformed_headers_are_non_conventional(self) -> None:
        for message in ["feat add thing", "feat:", "feat:no space", "(scope): x", "feat(a(b)): x"]:
            with self.subTest(message=message):
                self.assertFalse(parse_commit(message).conventional)

    def test_non_conventional_breaking_footer_still_breaks(self) -> None:
        commit = parse_commit("Rewrite everything\n\nBREAKING CHANGE: new API")
        self.assertFalse(commit.conventional)
        self.assertTrue(commit.breaking)
        self.assertEqual(next_version("1.4.2", [commit]), "2.0.0")

    def test_scoped_commit_renders_scope_in_notes(self) -> None:
        notes = render_release_notes("1.0.1", "2024-02-03", [parse_commit("fix(scan): cache walk")])
        self.assertIn("- **scan:** cache walk", notes)

    def test_group_for_types(self) -> None:
        self.assertEqual(parse_commit("feat: x").group, "Features")
        self.assertEqual(parse_commit("fix: x").group, "Fixes")
        self.assertEqual(parse_commit("perf(db): x").group, "Fixes")
        self.assertEqual(parse_commit("chore: x").group, "Other Changes")
        self.assertEqual(parse_commit("docs: x").group, "Other Changes")


class TestParseSemver(unittest.TestCase):
    def test_accepts_v_prefix_and_metadata(self) -> None:
        self.assertEqual(parse_semver("v1.2.3-rc.1+build.5"), (1, 2, 3))

    def test_rejects_invalid(self) -> None:
        for version in ["1.2", "01.2.3", "a.b.c", "", None]:
            with self.subTest(version=version), self.assertRaises(ValueError):
                parse_semver(version)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_patch_for_fix_and_other(self) -> None:
        commits = [parse_commit("fix: a"), parse_commit("chore: b"), parse_commit("bogus")]
        self.assertEqual(next_version("1.2.3", commits), "1.2.4")

    def test_minor_for_feature(self) -> None:
        commits = [parse_commit("fix: a"), parse_commit("feat(ui): b")]
        self.assertEqual(next_version("1.2.3", commits), "1.3.0")

    def test_major_for_breaking_bang(self) -> None:
        commits = [parse_commit("feat: a"), parse_commit("refactor!: b")]
        self.assertEqual(next_version("1.2.3", commits), "2.0.0")

    def test_major_for_breaking_footer(self) -> None:
        commits = [parse_commit("fix: a\n\nBREAKING CHANGE: gone")]
        self.assertEqual(next_version("1.2.3", commits), "2.0.0")

    def test_no_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("v3.1.4+meta", []), "3.1.4")

    def test_rejects_non_commit_items(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["fix: a"])  # type: ignore[list-item]

    def test_zero_x_breaking_bumps_minor(self) -> None:
        commits = [parse_commit("fix: a"), parse_commit("refactor(api)!: drop endpoint")]
        self.assertEqual(next_version("0.4.7", commits), "0.5.0")

    def test_zero_x_breaking_footer_bumps_minor(self) -> None:
        commits = [parse_commit("feat: a\n\nBREAKING-CHANGE: moved module")]
        self.assertEqual(next_version("0.4.7", commits), "0.5.0")

    def test_zero_x_feature_bumps_patch_not_minor(self) -> None:
        commits = [parse_commit("feat(cli): new flag"), parse_commit("fix: a")]
        self.assertEqual(next_version("0.4.7", commits), "0.4.8")

    def test_zero_x_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.0.9", [parse_commit("fix: a")]), "0.0.10")

    def test_zero_x_never_reaches_major_one(self) -> None:
        commits = [parse_commit("feat!: everything changed")]
        self.assertEqual(next_version("0.9.9", commits), "0.10.0")

    def test_one_x_feature_still_bumps_minor(self) -> None:
        self.assertEqual(next_version("1.0.0", [parse_commit("feat: a")]), "1.1.0")


class TestRenderReleaseNotes(unittest.TestCase):
    def test_groups_are_ordered_breaking_features_fixes_other(self) -> None:
        commits = [
            parse_commit("chore: tooling"),
            parse_commit("fix: first fix"),
            parse_commit("feat: a feature"),
            parse_commit("refactor(api)!: drop endpoint"),
            parse_commit("plain text commit"),
            parse_commit("perf(db): faster"),
        ]
        expected = (
            "## [2.0.0] - 2024-05-01\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** drop endpoint\n"
            "\n"
            "### Features\n"
            "\n"
            "- a feature\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- first fix\n"
            "- **db:** faster\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- tooling\n"
            "- plain text commit\n"
        )
        self.assertEqual(render_release_notes("2.0.0", "2024-05-01", commits), expected)

    def test_breaking_footer_note_rendered_under_entry(self) -> None:
        commit = parse_commit("feat(auth): tokens\n\nBREAKING CHANGE: cookies removed")
        notes = render_release_notes("2.0.0", "2024-05-01", [commit])
        self.assertIn("### Breaking Changes\n\n- **auth:** tokens\n  - BREAKING CHANGE: cookies removed\n", notes)
        self.assertNotIn("### Features", notes)

    def test_breaking_commit_listed_once(self) -> None:
        notes = render_release_notes("2.0.0", "2024-05-01", [parse_commit("feat!: x")])
        self.assertEqual(notes.count("- x"), 1)

    def test_is_deterministic_and_keeps_input_order(self) -> None:
        commits = [parse_commit("fix: b"), parse_commit("fix: a")]
        first = render_release_notes("1.0.1", "2024-01-01", commits)
        self.assertEqual(first, render_release_notes("1.0.1", "2024-01-01", list(commits)))
        self.assertLess(first.index("- b"), first.index("- a"))

    def test_empty_release(self) -> None:
        self.assertEqual(
            render_release_notes("0.1.1", "2024-01-01", []),
            "## [0.1.1] - 2024-01-01\n\n_No changes._\n",
        )

    def test_rejects_bad_date_and_version(self) -> None:
        for date in ["2024-13-01", "2024-02-30", "01-02-2024", "", None]:
            with self.subTest(date=date), self.assertRaises(ValueError):
                render_release_notes("1.0.0", date, [])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            render_release_notes("  ", "2024-01-01", [])

    def test_rejects_non_commit_items(self) -> None:
        with self.assertRaises(TypeError):
            render_release_notes("1.0.0", "2024-01-01", ["fix: a"])  # type: ignore[list-item]


class TestBuildRelease(unittest.TestCase):
    def test_zero_x_build(self) -> None:
        version, notes = build_release(
            "0.4.0",
            "2024-06-01",
            ["feat(cli): json output", "fix: crash", "feat!: new config\n\nBREAKING CHANGE: yaml gone"],
        )
        self.assertEqual(version, "0.5.0")
        self.assertTrue(notes.startswith("## [0.5.0] - 2024-06-01\n\n### Breaking Changes\n"))
        self.assertIn("### Fixes\n\n- crash\n", notes)


if __name__ == "__main__":
    unittest.main()
