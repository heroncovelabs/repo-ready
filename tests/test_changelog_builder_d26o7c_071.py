import unittest

from repo_ready.changelog_builder_d26o7c_071 import (
    ParsedCommit,
    bump_level,
    next_version,
    parse_commit,
    parse_commits,
    parse_version,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_feat(self) -> None:
        c = parse_commit("feat: add login")
        self.assertTrue(c.conventional)
        self.assertEqual(c.type, "feat")
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "add login")
        self.assertFalse(c.breaking)
        self.assertEqual(c.breaking_notes, ())
        self.assertEqual(c.footers, ())
        self.assertEqual(c.body, "")

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FIX: crash").type, "fix")

    def test_scoped_commit(self) -> None:
        c = parse_commit("fix(parser): handle empty input")
        self.assertEqual(c.type, "fix")
        self.assertEqual(c.scope, "parser")
        self.assertEqual(c.subject, "handle empty input")
        self.assertFalse(c.breaking)

    def test_bang_marks_breaking(self) -> None:
        c = parse_commit("feat(api)!: drop v1 endpoints")
        self.assertTrue(c.breaking)
        self.assertEqual(c.scope, "api")
        self.assertEqual(c.breaking_notes, ())

    def test_breaking_change_footer(self) -> None:
        msg = (
            "feat: new config format\n"
            "\n"
            "Longer body text.\n"
            "\n"
            "BREAKING CHANGE: config files must be migrated"
        )
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_notes, ("config files must be migrated",))
        self.assertEqual(c.body, "Longer body text.")
        self.assertEqual(
            c.footers,
            (("BREAKING CHANGE", "config files must be migrated"),),
        )

    def test_hyphenated_breaking_footer_and_continuation(self) -> None:
        msg = (
            "refactor: rework store\n"
            "\n"
            "BREAKING-CHANGE: store path moved\n"
            "to ./data\n"
            "Reviewed-by: Z"
        )
        c = parse_commit(msg)
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_notes, ("store path moved\nto ./data",))
        self.assertEqual(
            c.footers,
            (
                ("BREAKING CHANGE", "store path moved\nto ./data"),
                ("Reviewed-by", "Z"),
            ),
        )

    def test_non_breaking_footer_is_not_breaking(self) -> None:
        msg = "fix: typo\n\nRefs: #12"
        c = parse_commit(msg)
        self.assertFalse(c.breaking)
        self.assertEqual(c.footers, (("Refs", "#12"),))

    def test_crlf_message(self) -> None:
        c = parse_commit("feat: a\r\n\r\nBREAKING CHANGE: b\r\n")
        self.assertTrue(c.breaking)
        self.assertEqual(c.breaking_notes, ("b",))

    def test_non_conventional_commit(self) -> None:
        c = parse_commit("  Update the readme  \n\nmore text")
        self.assertFalse(c.conventional)
        self.assertIsNone(c.type)
        self.assertIsNone(c.scope)
        self.assertEqual(c.subject, "Update the readme")
        self.assertFalse(c.breaking)
        self.assertEqual(c.footers, ())

    def test_non_conventional_with_breaking_text_is_not_breaking(self) -> None:
        c = parse_commit("misc change\n\nBREAKING CHANGE: nope")
        self.assertFalse(c.conventional)
        self.assertFalse(c.breaking)
        self.assertEqual(c.breaking_notes, ())

    def test_missing_space_after_colon_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat:no space").conventional)

    def test_empty_scope_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat(): x").conventional)

    def test_empty_subject_is_non_conventional(self) -> None:
        self.assertFalse(parse_commit("feat: ").conventional)

    def test_raw_is_preserved(self) -> None:
        msg = "fix: a\n"
        self.assertEqual(parse_commit(msg).raw, msg)

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]
        for empty in ("", "   \n\t"):
            with self.subTest(empty=empty), self.assertRaises(ValueError):
                parse_commit(empty)


class TestParseCommits(unittest.TestCase):
    def test_keeps_order(self) -> None:
        result = parse_commits(["fix: a", "feat: b"])
        self.assertEqual([c.type for c in result], ["fix", "feat"])

    def test_rejects_bad_container_and_items(self) -> None:
        with self.assertRaises(TypeError):
            parse_commits("fix: a")
        with self.assertRaises(TypeError):
            parse_commits(None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            parse_commits(["fix: a", ""])


class TestParseVersion(unittest.TestCase):
    def test_valid(self) -> None:
        self.assertEqual(parse_version("1.2.3"), (1, 2, 3))
        self.assertEqual(parse_version("0.0.0"), (0, 0, 0))

    def test_invalid(self) -> None:
        for bad in ("1.2", "v1.2.3", "01.2.3", "1.2.3-rc.1", "", "a.b.c"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_version(bad)
        with self.assertRaises(TypeError):
            parse_version(None)  # type: ignore[arg-type]


class TestBumpLevel(unittest.TestCase):
    def test_levels(self) -> None:
        self.assertEqual(bump_level([parse_commit("feat!: x")]), "major")
        self.assertEqual(bump_level([parse_commit("feat: x")]), "minor")
        self.assertEqual(bump_level([parse_commit("fix: x")]), "patch")
        self.assertEqual(bump_level([parse_commit("docs: x")]), "none")

    def test_highest_wins_and_empty_is_none(self) -> None:
        commits = [parse_commit("fix: a"), parse_commit("feat: b")]
        self.assertEqual(bump_level(commits), "minor")
        self.assertEqual(bump_level([]), "none")

    def test_non_conventional_is_ignored(self) -> None:
        self.assertEqual(bump_level([parse_commit("random")]), "none")

    def test_rejects_non_commits(self) -> None:
        with self.assertRaises(TypeError):
            bump_level(["fix: a"])  # type: ignore[list-item]


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", [parse_commit("fix: a")]), "1.2.4")
        self.assertEqual(next_version("1.2.3", [parse_commit("feat: a")]), "1.3.0")
        self.assertEqual(
            next_version("1.2.3", [parse_commit("feat(x)!: a")]), "2.0.0"
        )
        self.assertEqual(
            next_version(
                "1.2.3",
                [parse_commit("fix: a"), parse_commit("feat: b")],
            ),
            "1.3.0",
        )

    def test_no_bump_returns_base(self) -> None:
        self.assertEqual(next_version("1.2.3", [parse_commit("docs: a")]), "1.2.3")
        self.assertEqual(next_version("1.2.3", []), "1.2.3")

    def test_pre_1_breaking_bumps_minor(self) -> None:
        self.assertEqual(
            next_version("0.2.3", [parse_commit("feat!: drop")]), "0.3.0"
        )
        self.assertEqual(
            next_version("0.2.3", [parse_commit("fix: a\n\nBREAKING CHANGE: b")]),
            "0.3.0",
        )

    def test_pre_1_feat_and_fix_bump_patch(self) -> None:
        self.assertEqual(next_version("0.2.3", [parse_commit("feat: a")]), "0.2.4")
        self.assertEqual(next_version("0.2.3", [parse_commit("fix: a")]), "0.2.4")

    def test_pre_1_no_bump_returns_base(self) -> None:
        self.assertEqual(next_version("0.2.3", [parse_commit("chore: a")]), "0.2.3")

    def test_zero_zero_boundaries(self) -> None:
        self.assertEqual(next_version("0.0.0", [parse_commit("fix: a")]), "0.0.1")
        self.assertEqual(next_version("0.0.9", [parse_commit("feat: a")]), "0.0.10")
        self.assertEqual(next_version("0.0.9", [parse_commit("feat!: a")]), "0.1.0")

    def test_invalid_base_version(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2", [parse_commit("fix: a")])


class TestRenderReleaseNotes(unittest.TestCase):
    def test_grouped_and_ordered(self) -> None:
        commits = [
            parse_commit("docs: update guide"),
            parse_commit("fix(core): null check"),
            parse_commit("feat: add export"),
            parse_commit("feat(api)!: remove legacy route"),
            parse_commit("fix: race"),
            parse_commit("plain message"),
        ]
        expected = (
            "## [2.0.0]\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** remove legacy route\n"
            "\n"
            "### Features\n"
            "\n"
            "- add export\n"
            "\n"
            "### Bug Fixes\n"
            "\n"
            "- **core:** null check\n"
            "- race\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- update guide\n"
            "- plain message\n"
        )
        self.assertEqual(render_release_notes("2.0.0", commits), expected)

    def test_only_present_sections_are_rendered(self) -> None:
        text = render_release_notes("0.1.1", [parse_commit("fix: a")])
        self.assertEqual(
            text, "## [0.1.1]\n\n### Bug Fixes\n\n- a\n"
        )

    def test_breaking_commit_not_repeated(self) -> None:
        text = render_release_notes("1.0.0", [parse_commit("feat!: a")])
        self.assertEqual(
            text, "## [1.0.0]\n\n### Breaking Changes\n\n- a\n"
        )

    def test_empty_commit_list(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []),
            "## [1.0.0]\n\n_No notable changes._\n",
        )

    def test_deterministic(self) -> None:
        commits = [parse_commit("fix: a"), parse_commit("feat: b")]
        self.assertEqual(
            render_release_notes("1.0.0", commits),
            render_release_notes("1.0.0", commits),
        )

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("v1.0.0", [])
        with self.assertRaises(TypeError):
            render_release_notes("1.0.0", ["fix: a"])  # type: ignore[list-item]


class TestParsedCommitType(unittest.TestCase):
    def test_returns_dataclass(self) -> None:
        self.assertIsInstance(parse_commit("fix: a"), ParsedCommit)


if __name__ == "__main__":
    unittest.main()
