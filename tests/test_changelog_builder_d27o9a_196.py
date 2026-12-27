import unittest

from repo_ready.changelog_builder_d27o9a_196 import (
    build_release,
    next_version,
    parse_commit,
    parse_commits,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_feature(self) -> None:
        c = parse_commit("feat: add export")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "feat")
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "add export")
        self.assertFalse(c.breaking)
        self.assertEqual(c.breaking_description, "")

    def test_scope_and_type_is_lowercased(self) -> None:
        c = parse_commit("Fix(parser): handle empty input")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "fix")
        self.assertEqual(c.scope, "parser")
        self.assertEqual(c.subject, "handle empty input")

    def test_breaking_bang_without_footer(self) -> None:
        c = parse_commit("feat(api)!: drop v1 endpoints")
        self.assertTrue(c.conventional)
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "")
        self.assertEqual(c.scope, "api")

    def test_breaking_change_footer(self) -> None:
        msg = "fix: change defaults\n\nSome body text.\n\nBREAKING CHANGE: timeouts are now seconds"
        c = parse_commit(msg)
        self.assertTrue(c.conventional)
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "timeouts are now seconds")
        self.assertEqual(c.body, "Some body text.\n\nBREAKING CHANGE: timeouts are now seconds")

    def test_breaking_hyphen_footer(self) -> None:
        c = parse_commit("chore: x\n\nBREAKING-CHANGE: removed flag")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "removed flag")

    def test_non_conventional_message(self) -> None:
        c = parse_commit("Update the readme\n\nmore detail")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "Update the readme")
        self.assertFalse(c.breaking)

    def test_missing_space_or_empty_subject_is_not_conventional(self) -> None:
        for msg in ("feat:add", "feat:", "feat(): x", "feat(scope)!:   ", "just words: here"):
            with self.subTest(msg=msg):
                self.assertFalse(parse_commit(msg).conventional)

    def test_crlf_messages_are_normalized(self) -> None:
        c = parse_commit("feat: a\r\n\r\nBREAKING CHANGE: b\r\n")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "b")

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]
        for empty in ("", "   \n  "):
            with self.subTest(empty=empty), self.assertRaises(ValueError):
                parse_commit(empty)

    def test_parse_commits_keeps_order(self) -> None:
        result = parse_commits(["fix: a", "feat: b"])
        self.assertEqual([c.type for c in result], ["fix", "feat"])

    def test_parse_commits_rejects_plain_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_commits("fix: a")  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_no_bumping_commits(self) -> None:
        r = next_version("1.2.3", ["docs: x", "chore: y", "random text"])
        self.assertEqual((r.previous, r.version, r.bump), ("1.2.3", "1.2.3", "none"))

    def test_empty_commit_list(self) -> None:
        r = next_version("2.0.0", [])
        self.assertEqual((r.version, r.bump), ("2.0.0", "none"))

    def test_patch_from_fix(self) -> None:
        r = next_version("1.2.3", ["fix: a", "fix(core): b"])
        self.assertEqual((r.version, r.bump), ("1.2.4", "patch"))

    def test_minor_from_feature(self) -> None:
        r = next_version("1.2.3", ["fix: a", "feat: b"])
        self.assertEqual((r.version, r.bump), ("1.3.0", "minor"))

    def test_major_from_breaking_footer(self) -> None:
        r = next_version("1.2.3", ["feat: b", "fix: c\n\nBREAKING CHANGE: gone"])
        self.assertEqual((r.version, r.bump), ("2.0.0", "major"))

    def test_major_from_bang(self) -> None:
        r = next_version("1.2.3", ["refactor!: rewrite"])
        self.assertEqual((r.version, r.bump), ("2.0.0", "major"))

    def test_zero_x_breaking_bumps_minor(self) -> None:
        r = next_version("0.4.2", ["feat!: drop thing"])
        self.assertEqual((r.version, r.bump), ("0.5.0", "minor"))

    def test_zero_x_breaking_footer_bumps_minor(self) -> None:
        r = next_version("0.4.2", ["fix: x\n\nBREAKING CHANGE: y"])
        self.assertEqual((r.version, r.bump), ("0.5.0", "minor"))

    def test_zero_x_feature_bumps_patch(self) -> None:
        r = next_version("0.4.2", ["feat: new"])
        self.assertEqual((r.version, r.bump), ("0.4.3", "patch"))

    def test_zero_x_fix_bumps_patch(self) -> None:
        r = next_version("0.0.9", ["fix: small"])
        self.assertEqual((r.version, r.bump), ("0.0.10", "patch"))

    def test_zero_x_breaking_and_feature_pick_minor(self) -> None:
        r = next_version("0.4.2", ["feat: a", "feat!: b", "fix: c"])
        self.assertEqual((r.version, r.bump), ("0.5.0", "minor"))

    def test_non_conventional_commits_do_not_bump(self) -> None:
        r = next_version("1.0.0", ["Update stuff", "WIP"])
        self.assertEqual((r.version, r.bump), ("1.0.0", "none"))

    def test_accepts_parsed_commits_and_v_prefix(self) -> None:
        r = next_version("v1.0.0", [parse_commit("feat: a")])
        self.assertEqual((r.previous, r.version), ("1.0.0", "1.1.0"))

    def test_invalid_base_versions(self) -> None:
        for base in ("1.0", "1.0.0-rc.1", "01.0.0", "", "a.b.c"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, [])
        with self.assertRaises(TypeError):
            next_version(None, [])  # type: ignore[arg-type]

    def test_invalid_commit_inputs(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", "fix: a")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            next_version("1.0.0", [42])  # type: ignore[list-item]


class TestRenderReleaseNotes(unittest.TestCase):
    def test_sections_are_ordered(self) -> None:
        commits = [
            "docs: readme",
            "fix: a bug",
            "feat: new thing",
            "feat!: breaking feature",
            "Plain message",
        ]
        notes = render_release_notes("2.0.0", commits)
        expected = (
            "## 2.0.0\n"
            "\n"
            "### Breaking changes\n"
            "\n"
            "- breaking feature\n"
            "\n"
            "### Features\n"
            "\n"
            "- new thing\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- a bug\n"
            "\n"
            "### Other changes\n"
            "\n"
            "- readme\n"
            "- Plain message\n"
        )
        self.assertEqual(notes, expected)

    def test_scope_and_breaking_description(self) -> None:
        notes = render_release_notes(
            "1.0.0", ["fix(db): migrate\n\nBREAKING CHANGE: schema moved"]
        )
        self.assertIn("- **db:** migrate (schema moved)", notes)
        self.assertNotIn("### Fixes", notes)

    def test_empty_sections_are_omitted(self) -> None:
        notes = render_release_notes("0.1.0", ["feat: only"])
        self.assertNotIn("Breaking changes", notes)
        self.assertNotIn("Fixes", notes)
        self.assertIn("### Features", notes)

    def test_no_commits_renders_placeholder(self) -> None:
        self.assertEqual(render_release_notes("0.1.1", []), "## 0.1.1\n\nNo notable changes.\n")

    def test_rendering_is_deterministic(self) -> None:
        commits = ["fix: a", "feat: b"]
        self.assertEqual(
            render_release_notes("1.0.0", commits),
            render_release_notes("1.0.0", commits),
        )

    def test_invalid_version_argument(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("  ", [])
        with self.assertRaises(TypeError):
            render_release_notes(None, [])  # type: ignore[arg-type]


class TestBuildRelease(unittest.TestCase):
    def test_build_release_zero_x(self) -> None:
        result = build_release("0.4.2", ["feat!: remove old api", "fix: typo"])
        self.assertEqual(result["previous"], "0.4.2")
        self.assertEqual(result["version"], "0.5.0")
        self.assertEqual(result["bump"], "minor")
        self.assertTrue(result["notes"].startswith("## 0.5.0\n"))
        self.assertIn("- remove old api", result["notes"])

    def test_build_release_with_explicit_heading(self) -> None:
        result = build_release("1.0.0", ["fix: a"], version="1.0.1-rc.1")
        self.assertEqual(result["version"], "1.0.1")
        self.assertTrue(result["notes"].startswith("## 1.0.1-rc.1\n"))


class TestAwkwardInputs(unittest.TestCase):
    def test_two_breaking_commits_bump_major_once(self) -> None:
        r = next_version("1.4.0", ["feat!: a", "fix: b\n\nBREAKING CHANGE: c"])
        self.assertEqual((r.version, r.bump), ("2.0.0", "major"))

    def test_two_breaking_commits_on_zero_x_bump_minor_once(self) -> None:
        r = next_version("0.4.2", ["feat!: a", "feat!: b"])
        self.assertEqual((r.version, r.bump), ("0.5.0", "minor"))

    def test_empty_item_inside_commit_list_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_commits(["fix: a", "   ", "feat: b"])
        with self.assertRaises(ValueError):
            next_version("1.0.0", ["fix: a", ""])

    def test_non_conventional_commit_between_bumps_is_skipped(self) -> None:
        r = next_version("1.0.0", ["feat: a", "not conventional", "fix: b"])
        self.assertEqual((r.version, r.bump), ("1.1.0", "minor"))

    def test_generator_input_is_accepted(self) -> None:
        r = next_version("1.0.0", (m for m in ["fix: a"]))
        self.assertEqual((r.version, r.bump), ("1.0.1", "patch"))

    def test_breaking_footer_with_empty_value(self) -> None:
        c = parse_commit("fix: a\n\nBREAKING CHANGE:")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_description, "")

    def test_footer_text_in_non_conventional_message_is_not_breaking(self) -> None:
        c = parse_commit("Update docs\n\nBREAKING CHANGE: none really")
        self.assertFalse(c.conventional)
        self.assertFalse(c.breaking)

    def test_build_release_without_commits(self) -> None:
        result = build_release("3.1.4", [])
        self.assertEqual((result["version"], result["bump"]), ("3.1.4", "none"))
        self.assertEqual(result["notes"], "## 3.1.4\n\nNo notable changes.\n")

    def test_breaking_commit_listed_only_once_in_notes(self) -> None:
        notes = render_release_notes("2.0.0", ["feat!: a", "fix: b"])
        self.assertEqual(notes.count("- a"), 1)
        self.assertNotIn("### Features", notes)


if __name__ == "__main__":
    unittest.main()
