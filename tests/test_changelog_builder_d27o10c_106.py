import unittest

from repo_ready.changelog_builder_d27o10c_106 import (
    MAJOR,
    MINOR,
    PATCH,
    build_release,
    bump_kind,
    next_version,
    parse_commit,
    render_release_notes,
)


class TestParseCommit(unittest.TestCase):
    def test_simple_commit(self) -> None:
        commit = parse_commit("fix: handle empty input")
        self.assertTrue(commit.conventional)
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.subject, "handle empty input")
        self.assertFalse(commit.breaking)
        self.assertIsNone(commit.breaking_note)

    def test_scoped_commit(self) -> None:
        commit = parse_commit("feat(parser): support arrays\n\nLonger body text.")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "parser")
        self.assertEqual(commit.subject, "support arrays")
        self.assertEqual(commit.body, "Longer body text.")
        self.assertEqual(commit.footers, ())

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("Feat: add thing").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        commit = parse_commit("refactor(api)!: drop v1 endpoints")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.scope, "api")
        self.assertEqual(commit.breaking_note, "drop v1 endpoints")

    def test_breaking_change_footer(self) -> None:
        message = (
            "feat: new config loader\n"
            "\n"
            "Rewrites the loader.\n"
            "\n"
            "Refs #12\n"
            "BREAKING CHANGE: config files must be YAML\n"
            "  and live in the repo root\n"
            "Reviewed-by: Sam"
        )
        commit = parse_commit(message)
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.body, "Rewrites the loader.")
        self.assertEqual(
            commit.breaking_note,
            "config files must be YAML\nand live in the repo root",
        )
        self.assertEqual(
            commit.footers,
            (
                ("Refs", "12"),
                ("BREAKING CHANGE", "config files must be YAML\nand live in the repo root"),
                ("Reviewed-by", "Sam"),
            ),
        )

    def test_breaking_change_hyphen_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nBREAKING-CHANGE: output format changed")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_note, "output format changed")

    def test_breaking_text_in_body_is_not_a_footer(self) -> None:
        commit = parse_commit("fix: tweak\n\nThis mentions BREAKING CHANGE: inline.\nMore text.")
        self.assertFalse(commit.breaking)

    def test_non_conventional_commit(self) -> None:
        for message in ("Update README", "feat:missing space", "fix(): empty scope", ""):
            with self.subTest(message=message):
                commit = parse_commit(message)
                self.assertFalse(commit.conventional)
                self.assertIsNone(commit.type)
                self.assertIsNone(commit.scope)
                self.assertFalse(commit.breaking)
                self.assertEqual(commit.subject, message)

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class TestNextVersion(unittest.TestCase):
    def test_bump_kind(self) -> None:
        self.assertEqual(bump_kind(["fix: a", "feat: b", "chore!: c"]), MAJOR)
        self.assertEqual(bump_kind(["fix: a", "feat(x): b"]), MINOR)
        self.assertEqual(bump_kind(["perf: a", "docs: b"]), PATCH)
        self.assertIsNone(bump_kind(["docs: a", "Merge branch main"]))

    def test_post_1_0_bumps(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_version("1.2.3", ["feat: b\n\nBREAKING CHANGE: x"]), "2.0.0")

    def test_pre_1_0_bumps(self) -> None:
        self.assertEqual(next_version("0.4.2", ["fix: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat: a"]), "0.4.3")
        self.assertEqual(next_version("0.4.2", ["feat!: a"]), "0.5.0")
        self.assertEqual(next_version("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"]), "0.5.0")

    def test_no_releasable_commits_keeps_version(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a", "Initial import"]), "1.2.3")
        self.assertEqual(next_version("0.1.0", []), "0.1.0")

    def test_v_prefix_preserved(self) -> None:
        self.assertEqual(next_version("v1.9.0", ["feat: a"]), "v1.10.0")

    def test_invalid_base_version(self) -> None:
        for base in ("1.2", "1.2.3-rc.1", "01.2.3", "latest"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                next_version(base, ["fix: a"])


class TestReleaseNotes(unittest.TestCase):
    COMMITS = [
        "fix(cli): exit code on error",
        "Update README",
        "feat(api): add search",
        "docs: clarify install",
        "feat: dark mode",
        "refactor(core)!: remove legacy hooks",
        "fix: typo in help\n\nBREAKING CHANGE: --verbose flag renamed to --debug",
    ]

    EXPECTED = (
        "## 2.0.0 (2026-01-02)\n"
        "\n"
        "### Breaking Changes\n"
        "\n"
        "- --verbose flag renamed to --debug\n"
        "- **core:** remove legacy hooks\n"
        "\n"
        "### Features\n"
        "\n"
        "- dark mode\n"
        "- **api:** add search\n"
        "\n"
        "### Bug Fixes\n"
        "\n"
        "- **cli:** exit code on error\n"
        "\n"
        "### Other Changes\n"
        "\n"
        "- Update README\n"
        "- docs: clarify install\n"
    )

    def test_grouped_markdown(self) -> None:
        self.assertEqual(render_release_notes("2.0.0", self.COMMITS, "2026-01-02"), self.EXPECTED)

    def test_order_independent(self) -> None:
        self.assertEqual(
            render_release_notes("2.0.0", list(reversed(self.COMMITS)), "2026-01-02"),
            self.EXPECTED,
        )

    def test_empty_sections_omitted(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.1", ["fix: a"]),
            "## 1.0.1\n\n### Bug Fixes\n\n- a\n",
        )

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No changes._\n")

    def test_build_release(self) -> None:
        release = build_release("0.4.0", ["feat(ui): add theme", "chore: bump deps"])
        self.assertEqual(release.version, "0.4.1")
        self.assertEqual(release.bump, PATCH)
        self.assertEqual(
            release.notes,
            "## 0.4.1\n\n### Features\n\n- **ui:** add theme\n\n### Other Changes\n\n- chore: bump deps\n",
        )

    def test_build_release_pre_1_0_breaking(self) -> None:
        release = build_release("0.4.0", ["feat!: new API"])
        self.assertEqual(release.version, "0.5.0")
        self.assertEqual(release.bump, MINOR)


if __name__ == "__main__":
    unittest.main()
