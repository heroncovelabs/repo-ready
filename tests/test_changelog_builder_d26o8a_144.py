import unittest

from repo_ready.changelog_builder_d26o8a_144 import (
    ConventionalCommit,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_plain_feat(self) -> None:
        commit = parse_commit("feat: add export")
        self.assertEqual(
            commit,
            ConventionalCommit(
                type="feat",
                scope=None,
                subject="add export",
                body="",
                breaking=False,
                breaking_notes=(),
                footers=(),
            ),
        )

    def test_scope_and_type_is_lowercased(self) -> None:
        commit = parse_commit("FIX(parser): handle tabs")
        self.assertIsNotNone(commit)
        assert commit is not None
        self.assertEqual(commit.type, "fix")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "handle tabs")
        self.assertFalse(commit.breaking)

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("feat(api)!: drop v1 endpoints")
        assert commit is not None
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.breaking_notes, ())

    def test_bang_without_scope(self) -> None:
        commit = parse_commit("refactor!: rename core")
        assert commit is not None
        self.assertTrue(commit.breaking)
        self.assertIsNone(commit.scope)

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat(core): new loader\n"
            "\n"
            "Longer description of the loader.\n"
            "\n"
            "BREAKING CHANGE: config files must be YAML now\n"
            "Reviewed-by: Z\n"
        )
        commit = parse_commit(message)
        assert commit is not None
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("config files must be YAML now",))
        self.assertEqual(commit.body, "Longer description of the loader.")
        self.assertEqual(
            commit.footers,
            (
                ("BREAKING CHANGE", "config files must be YAML now"),
                ("Reviewed-by", "Z"),
            ),
        )

    def test_breaking_dash_footer_token(self) -> None:
        commit = parse_commit("fix: x\n\nBREAKING-CHANGE: changed exit code")
        assert commit is not None
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("changed exit code",))

    def test_non_breaking_footer_is_kept_but_not_breaking(self) -> None:
        commit = parse_commit("fix: x\n\nRefs: #12")
        assert commit is not None
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.footers, (("Refs", "#12"),))

    def test_non_conventional_messages_return_none(self) -> None:
        for message in (
            "Update readme",
            "fixed a bug",
            "feat add thing",
            "feat:missing space",
            "feat(): empty scope",
            "feat(scope)!:",
            ": no type",
        ):
            with self.subTest(message=message):
                self.assertIsNone(parse_commit(message))

    def test_empty_and_non_string_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit("")
        with self.assertRaises(ValueError):
            parse_commit("   \n  ")
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")

    def test_feat_bumps_minor_and_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")

    def test_breaking_bumps_major(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat!: gone"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        commits = ["feat: a", "fix: b\n\nBREAKING CHANGE: removed x"]
        self.assertEqual(next_version("1.2.3", commits), "2.0.0")

    def test_scoped_commits_bump_like_unscoped(self) -> None:
        self.assertEqual(next_version("2.0.0", ["fix(ui): spacing"]), "2.0.1")
        self.assertEqual(next_version("2.0.0", ["feat(ui): theme"]), "2.1.0")

    def test_non_conventional_commits_are_ignored(self) -> None:
        self.assertEqual(next_version("1.0.0", ["misc cleanup", "fix: x"]), "1.0.1")
        self.assertIsNone(next_version("1.0.0", ["misc cleanup", "docs: y"]))

    def test_no_releasable_commits_returns_none(self) -> None:
        self.assertIsNone(next_version("1.0.0", []))
        self.assertIsNone(next_version("1.0.0", ["chore: tidy", "docs: x"]))

    def test_perf_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.0.0", ["perf: faster"]), "1.0.1")

    def test_v_prefix_is_accepted(self) -> None:
        self.assertEqual(next_version("v1.0.0", ["fix: x"]), "1.0.1")

    def test_pre_1_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: break"]), "0.5.0")
        self.assertEqual(
            next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0"
        )

    def test_pre_1_feat_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: new"]), "0.4.3")

    def test_pre_1_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: new"]), "0.4.3")

    def test_pre_1_breaking_outranks_feat(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: a", "feat!: b"]), "0.5.0")

    def test_zero_zero_breaking_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.0.9", ["feat!: x"]), "0.1.0")

    def test_invalid_base_raises(self) -> None:
        for base in ("1.2", "1.2.3.4", "a.b.c", "", "01.2.3", "1.2.3-rc.1"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: x"])
        with self.assertRaises(TypeError):
            next_version(None, ["fix: x"])  # type: ignore[arg-type]

    def test_bad_commit_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.0.0", ["   "])
        with self.assertRaises(TypeError):
            next_version("1.0.0", [None])  # type: ignore[list-item]


class TestRenderReleaseNotes(unittest.TestCase):
    def test_groups_in_fixed_order(self) -> None:
        commits = [
            "fix: crash on empty input",
            "chore: bump tooling",
            "feat(cli): add --json",
            "feat!: drop python 3.9",
            "misc work",
        ]
        expected = (
            "## [2.0.0] - 2026-01-05\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- drop python 3.9\n"
            "\n"
            "### Features\n"
            "\n"
            "- **cli:** add --json\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- crash on empty input\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- bump tooling\n"
            "- misc work\n"
        )
        self.assertEqual(
            render_release_notes("2.0.0", commits, date="2026-01-05"), expected
        )

    def test_breaking_footer_listed_only_under_breaking(self) -> None:
        text = render_release_notes(
            "1.0.0", ["fix: a\n\nBREAKING CHANGE: gone"]
        )
        self.assertEqual(
            text,
            "## [1.0.0]\n\n### Breaking Changes\n\n- a\n",
        )

    def test_empty_commit_list_renders_placeholder(self) -> None:
        self.assertEqual(
            render_release_notes("0.1.0", []),
            "## [0.1.0]\n\n_No notable changes._\n",
        )

    def test_rendering_is_deterministic(self) -> None:
        commits = ["feat: b", "fix: a"]
        self.assertEqual(
            render_release_notes("1.0.0", commits),
            render_release_notes("1.0.0", commits),
        )

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("1.0", ["fix: x"])
        with self.assertRaises(ValueError):
            render_release_notes("1.0.0", ["fix: x"], date="2024-02-30")
        with self.assertRaises(ValueError):
            render_release_notes("1.0.0", ["fix: x"], date="01/02/2024")
        with self.assertRaises(ValueError):
            render_release_notes("1.0.0", [""])
        with self.assertRaises(TypeError):
            render_release_notes("1.0.0", ["fix: x"], date=20240101)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
