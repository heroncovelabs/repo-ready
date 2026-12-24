import unittest

from repo_ready.changelog_builder_d24a6_150 import (
    Commit,
    Release,
    build_release,
    next_version,
    parse_commit,
    parse_commits,
    render_release_notes,
)

MESSAGES = [
    "docs: update README",
    "fix(lock): handle empty file",
    "Merge branch 'main'",
    "feat: support workspaces",
    "refactor(api)!: drop legacy endpoint",
    "feat(cli): add --json flag",
    "fix: rename key\n\nBREAKING CHANGE: `foo` is now `bar`\nRefs: #12",
]


class TestParseCommit(unittest.TestCase):
    def test_plain_and_scoped_headers(self) -> None:
        self.assertEqual(parse_commit("feat: add x"), Commit("feat", "add x"))
        self.assertEqual(parse_commit("fix(core/io): a: b"), Commit("fix", "a: b", "core/io"))

    def test_bang_marks_breaking(self) -> None:
        self.assertEqual(parse_commit("feat!: x"), Commit("feat", "x", breaking=True))
        self.assertEqual(parse_commit("feat(api)!: x"), Commit("feat", "x", "api", breaking=True))

    def test_normalizes_case_whitespace_and_blank_scope(self) -> None:
        self.assertEqual(parse_commit("\n FEAT( ui ):  shiny \n"), Commit("feat", "shiny", "ui"))
        self.assertEqual(parse_commit("fix(): x"), Commit("fix", "x"))

    def test_breaking_footer(self) -> None:
        for token in ("BREAKING CHANGE", "BREAKING-CHANGE"):
            for newline in ("\n", "\r\n"):
                with self.subTest(token=token, newline=newline):
                    message = newline.join(["fix(api): x", "", "Body.", "", f"{token}: new key"])
                    self.assertEqual(
                        parse_commit(message),
                        Commit("fix", "x", "api", breaking=True, breaking_notes=("new key",)),
                    )

    def test_breaking_footer_continues_until_next_footer(self) -> None:
        commit = parse_commit(
            "feat: x\n\nBREAKING CHANGE: first\n  continued\n\nmore\n"
            "Reviewed-by: Z\nBREAKING CHANGE: second\nCloses #4\nignored"
        )
        self.assertEqual(commit.breaking_notes, ("first continued more", "second"))

    def test_breaking_footer_text_on_next_line_or_missing(self) -> None:
        self.assertEqual(parse_commit("fix: x\n\nBREAKING CHANGE:\nnote").breaking_notes, ("note",))
        commit = parse_commit("fix: x\n\nBREAKING CHANGE:")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ())

    def test_breaking_text_that_is_not_a_footer(self) -> None:
        for body in ("breaking change: x", "This is no BREAKING CHANGE: really", "BREAKING CHANGE"):
            with self.subTest(body=body):
                self.assertFalse(parse_commit(f"fix: x\n\n{body}").breaking)

    def test_non_conventional(self) -> None:
        for header in (
            "Merge pull request #20 from org/branch",
            "feat add thing",
            "feat:",
            "feat:no space",
            "(scope): missing type",
            "feat(a(b)): nested",
        ):
            with self.subTest(header=header):
                self.assertEqual(parse_commit(f"{header}\n\nBody"), Commit(None, header))

    def test_non_conventional_with_breaking_footer(self) -> None:
        self.assertEqual(
            parse_commit("Drop py2\n\nBREAKING CHANGE: needs py3"),
            Commit(None, "Drop py2", breaking=True, breaking_notes=("needs py3",)),
        )

    def test_invalid_messages(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit(" \n ")
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]

    def test_parse_commits(self) -> None:
        parsed = Commit("fix", "b")
        self.assertEqual(parse_commits(["feat: a", " ", parsed]), [Commit("feat", "a"), parsed])
        for bad in ("feat: a", [None]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_commits(bad)  # type: ignore[list-item]


class TestNextVersion(unittest.TestCase):
    def assert_bumps(self, cases: list[tuple[str, list[str], str]]) -> None:
        for base, messages, expected in cases:
            with self.subTest(base=base, messages=messages):
                self.assertEqual(next_version(base, messages), expected)

    def test_stable_versions(self) -> None:
        self.assert_bumps(
            [
                ("1.4.2", ["fix: a", "feat: b", "feat!: c"], "2.0.0"),
                ("1.4.2", ["fix: a\n\nBREAKING CHANGE: b"], "2.0.0"),
                ("1.4.2", ["feat: b", "fix: a"], "1.5.0"),
                ("1.4.2", ["fix: a"], "1.4.3"),
                ("1.4.2", ["docs: a"], "1.4.3"),
                ("1.4.2", ["Update things"], "1.4.3"),
                ("v1.4.2+build.5", ["fix: a"], "1.4.3"),
            ]
        )

    def test_pre_1_0_versions(self) -> None:
        self.assert_bumps(
            [
                ("0.4.2", ["feat!: a"], "0.5.0"),
                ("0.4.2", ["fix: a\n\nBREAKING CHANGE: b"], "0.5.0"),
                ("0.9.9", ["feat: a"], "0.10.0"),
                ("0.4.2", ["fix: a"], "0.4.3"),
                ("0.0.3", ["fix!: a"], "0.1.0"),
                ("0.0.0", ["chore: a"], "0.0.1"),
            ]
        )

    def test_prerelease_base(self) -> None:
        self.assert_bumps(
            [
                ("2.0.0-rc.1", ["feat!: a"], "2.0.0"),
                ("2.1.0-rc.1", ["feat!: a"], "3.0.0"),
                ("2.1.0-rc.1", ["feat: a"], "2.1.0"),
                ("2.1.1-rc.1", ["feat: a"], "2.2.0"),
                ("2.1.1-rc.1", ["fix: a"], "2.1.1"),
                ("0.5.0-beta", ["feat!: a"], "0.5.0"),
            ]
        )

    def test_no_commits_keeps_version(self) -> None:
        self.assert_bumps([("v1.4.2", [], "1.4.2"), ("1.0.0-rc.1", [""], "1.0.0-rc.1")])

    def test_invalid_versions(self) -> None:
        for bad in ("", "1.2", "1.2.3.4", "01.2.3", "1.2.3-", "1.2.3-01", "1.2.3-a..b", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_version(bad, [])  # type: ignore[arg-type]


class TestRenderReleaseNotes(unittest.TestCase):
    def test_sections_in_order(self) -> None:
        self.assertEqual(
            render_release_notes("2.0.0", MESSAGES),
            "## 2.0.0\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** drop legacy endpoint\n"
            "- rename key\n"
            "  - `foo` is now `bar`\n"
            "\n"
            "### Features\n"
            "\n"
            "- support workspaces\n"
            "- **cli:** add --json flag\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- **lock:** handle empty file\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- update README\n"
            "- Merge branch 'main'\n",
        )

    def test_empty_sections_are_omitted(self) -> None:
        self.assertEqual(
            render_release_notes("v1.0.1", ["fix: a"]), "## 1.0.1\n\n### Fixes\n\n- a\n"
        )

    def test_no_commits(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []), "## 1.0.0\n\n_No notable changes._\n"
        )

    def test_invalid_version(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("next", [])


class TestBuildRelease(unittest.TestCase):
    def test_combines_version_and_notes(self) -> None:
        expected = Release("0.5.0", render_release_notes("0.5.0", MESSAGES))
        self.assertEqual(build_release("0.4.0", MESSAGES), expected)
        self.assertEqual(build_release("0.4.0", iter(MESSAGES)), expected)


if __name__ == "__main__":
    unittest.main()
