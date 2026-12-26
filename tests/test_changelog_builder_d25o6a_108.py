import unittest

from repo_ready.changelog_builder_d25o6a_108 import (
    ParsedCommit,
    SemverVersion,
    build_changelog,
    next_version,
    parse_commit,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_type_and_subject(self) -> None:
        parsed = parse_commit("feat: add login")
        self.assertTrue(parsed.conventional)
        self.assertEqual(parsed.type, "feat")
        self.assertIsNone(parsed.scope)
        self.assertEqual(parsed.subject, "add login")
        self.assertFalse(parsed.breaking)
        self.assertEqual(parsed.body, "")
        self.assertEqual(parsed.footers, ())

    def test_scope_is_parsed(self) -> None:
        parsed = parse_commit("fix(parser): handle empty input")
        self.assertEqual(parsed.type, "fix")
        self.assertEqual(parsed.scope, "parser")
        self.assertEqual(parsed.subject, "handle empty input")

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: x").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        parsed = parse_commit("refactor(api)!: drop v1 routes")
        self.assertTrue(parsed.breaking)
        self.assertEqual(parsed.scope, "api")
        self.assertEqual(parsed.type, "refactor")

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat(core): new loader\n"
            "\n"
            "Explains the loader.\n"
            "\n"
            "BREAKING CHANGE: config files must be renamed"
        )
        parsed = parse_commit(message)
        self.assertTrue(parsed.breaking)
        self.assertEqual(parsed.body, "Explains the loader.")
        self.assertEqual(
            parsed.footers,
            (("BREAKING CHANGE", "config files must be renamed"),),
        )
        self.assertEqual(
            parsed.breaking_footers, ("config files must be renamed",)
        )

    def test_hyphenated_breaking_change_footer(self) -> None:
        parsed = parse_commit("fix: x\n\nBREAKING-CHANGE: moved option")
        self.assertTrue(parsed.breaking)
        self.assertEqual(parsed.breaking_footers, ("moved option",))

    def test_non_breaking_footer_is_kept_but_not_breaking(self) -> None:
        parsed = parse_commit("fix: x\n\nReviewed-by: Ann")
        self.assertFalse(parsed.breaking)
        self.assertEqual(parsed.footers, (("Reviewed-by", "Ann"),))

    def test_non_conventional_messages(self) -> None:
        for message in (
            "Update readme",
            "feat add login",
            "feat:",
            "feat:   ",
            "(scope): thing",
            "fix(scope: missing close",
        ):
            with self.subTest(message=message):
                parsed = parse_commit(message)
                self.assertFalse(parsed.conventional)
                self.assertIsNone(parsed.type)
                self.assertIsNone(parsed.subject)
                self.assertFalse(parsed.breaking)
                self.assertEqual(parsed.raw_subject, message)

    def test_empty_message_is_non_conventional(self) -> None:
        for message in ("", "   ", "\n"):
            with self.subTest(message=repr(message)):
                self.assertFalse(parse_commit(message).conventional)

    def test_crlf_messages_are_normalised(self) -> None:
        parsed = parse_commit("fix: a\r\n\r\nBREAKING CHANGE: b\r\n")
        self.assertTrue(parsed.breaking)
        self.assertEqual(parsed.raw_subject, "fix: a")

    def test_non_string_raises_type_error(self) -> None:
        for bad in (None, b"fix: x", 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_commit(bad)  # type: ignore[arg-type]


class TestParseVersion(unittest.TestCase):
    def test_valid_versions(self) -> None:
        self.assertEqual(parse_version("1.2.3"), SemverVersion(1, 2, 3))
        self.assertEqual(parse_version("v0.4.0"), SemverVersion(0, 4, 0))
        self.assertEqual(str(SemverVersion(0, 4, 0)), "0.4.0")

    def test_invalid_versions(self) -> None:
        for bad in ("1.2", "1.2.3.4", "01.0.0", "a.b.c", "", "1.2.3-rc.1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_version(bad)

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_version(None)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), SemverVersion(1, 2, 4))

    def test_feat_bumps_minor_and_resets_patch(self) -> None:
        self.assertEqual(
            next_version("1.2.3", ["fix: a", "feat(x): b"]), SemverVersion(1, 3, 0)
        )

    def test_breaking_bumps_major_and_resets(self) -> None:
        self.assertEqual(
            next_version("1.2.3", ["feat: a", "fix!: b"]), SemverVersion(2, 0, 0)
        )

    def test_breaking_footer_bumps_major(self) -> None:
        self.assertEqual(
            next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: gone"]),
            SemverVersion(2, 0, 0),
        )

    def test_no_bumping_commits_keeps_base(self) -> None:
        self.assertEqual(
            next_version("1.2.3", ["docs: x", "Random message", "chore(ci): y"]),
            SemverVersion(1, 2, 3),
        )

    def test_empty_commit_list_keeps_base(self) -> None:
        self.assertEqual(next_version("0.4.0", []), SemverVersion(0, 4, 0))

    def test_pre_1_0_breaking_bumps_minor(self) -> None:
        self.assertEqual(
            next_version("0.2.3", ["feat!: remove old api"]), SemverVersion(0, 3, 0)
        )

    def test_pre_1_0_breaking_footer_bumps_minor(self) -> None:
        self.assertEqual(
            next_version("0.2.3", ["fix: a\n\nBREAKING CHANGE: b"]),
            SemverVersion(0, 3, 0),
        )

    def test_pre_1_0_feat_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.2.3", ["feat: a"]), SemverVersion(0, 3, 0))

    def test_pre_1_0_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.2.3", ["fix: a"]), SemverVersion(0, 2, 4))

    def test_accepts_parsed_commits(self) -> None:
        parsed = [parse_commit("feat: a"), parse_commit("fix: b")]
        self.assertEqual(next_version("1.0.0", parsed), SemverVersion(1, 1, 0))

    def test_accepts_v_prefixed_base(self) -> None:
        self.assertEqual(next_version("v1.0.0", ["fix: a"]), SemverVersion(1, 0, 1))

    def test_invalid_base_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.0", ["fix: a"])

    def test_bad_inputs_raise_type_error(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", "fix: a")
        with self.assertRaises(TypeError):
            next_version("1.0.0", [42])
        with self.assertRaises(TypeError):
            next_version(None, [])  # type: ignore[arg-type]


class TestRenderReleaseNotes(unittest.TestCase):
    def test_grouped_order_is_breaking_features_fixes_other(self) -> None:
        commits = [
            "docs: readme",
            "fix(io): close handle",
            "feat: new thing",
            "chore!: drop py3.8",
            "Misc note",
        ]
        expected = (
            "## Unreleased\n"
            "\n"
            "### Breaking changes\n"
            "\n"
            "- drop py3.8\n"
            "\n"
            "### Features\n"
            "\n"
            "- new thing\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- **io:** close handle\n"
            "\n"
            "### Other changes\n"
            "\n"
            "- readme\n"
            "- Misc note\n"
        )
        self.assertEqual(render_release_notes(commits), expected)

    def test_empty_sections_are_omitted(self) -> None:
        self.assertEqual(
            render_release_notes(["fix: a"], "1.0.1"),
            "## 1.0.1\n\n### Fixes\n\n- a\n",
        )

    def test_no_commits_renders_heading_only(self) -> None:
        self.assertEqual(render_release_notes([]), "## Unreleased\n")

    def test_breaking_entry_not_repeated(self) -> None:
        notes = render_release_notes(["feat!: a"])
        self.assertEqual(notes.count("- a"), 1)
        self.assertNotIn("### Features", notes)

    def test_breaking_footer_commit_goes_to_breaking_section(self) -> None:
        notes = render_release_notes(
            ["feat(core): loader\n\nBREAKING CHANGE: rename config"]
        )
        self.assertEqual(
            notes,
            "## Unreleased\n\n### Breaking changes\n\n- **core:** loader\n",
        )

    def test_is_deterministic(self) -> None:
        commits = ["fix: a", "feat: b"]
        self.assertEqual(
            render_release_notes(commits), render_release_notes(list(commits))
        )

    def test_bad_inputs_raise_type_error(self) -> None:
        with self.assertRaises(TypeError):
            render_release_notes(["fix: a"], version=3)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_release_notes("fix: a")


class TestBuildChangelog(unittest.TestCase):
    def test_build_returns_version_and_notes(self) -> None:
        result = build_changelog("0.4.0", ["feat!: drop api", "fix: typo"])
        self.assertEqual(result["version"], SemverVersion(0, 5, 0))
        self.assertEqual(result["version_str"], "0.5.0")
        self.assertEqual(
            result["notes"],
            "## 0.5.0\n\n### Breaking changes\n\n- drop api\n\n### Fixes\n\n- typo\n",
        )

    def test_parsed_commit_type_is_exposed(self) -> None:
        self.assertIsInstance(parse_commit("fix: a"), ParsedCommit)


if __name__ == "__main__":
    unittest.main()
