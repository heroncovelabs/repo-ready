import unittest

from repo_ready.changelog_builder_d24e1_062 import (
    Changelog,
    Commit,
    build_changelog,
    next_version,
    parse_commit,
    parse_commits,
    render_release_notes,
    required_bump,
)

FIX = Commit("a", type="fix")
FEAT = Commit("b", type="feat")
DOCS = Commit("c", type="docs")
PLAIN = Commit("Update stuff")
BREAKING = Commit("d", type="fix", breaking=True)


class TestParseCommit(unittest.TestCase):
    def test_simple_and_scoped_headers(self) -> None:
        self.assertEqual(parse_commit("feat: add x"), Commit("add x", type="feat"))
        self.assertEqual(
            parse_commit("fix(cli/args): handle a: b"),
            Commit("handle a: b", type="fix", scope="cli/args"),
        )

    def test_bang_marks_breaking(self) -> None:
        self.assertEqual(parse_commit("feat!: x"), Commit("x", type="feat", breaking=True))
        self.assertEqual(
            parse_commit("refactor(api)!: x"),
            Commit("x", type="refactor", scope="api", breaking=True),
        )

    def test_normalizes_case_whitespace_and_blank_scope(self) -> None:
        self.assertEqual(
            parse_commit("\n FEAT( ui ):  shiny \r\n"), Commit("shiny", type="feat", scope="ui")
        )
        self.assertEqual(parse_commit("fix(): x"), Commit("x", type="fix"))

    def test_breaking_footer_with_body_and_other_footers(self) -> None:
        commit = parse_commit(
            "feat(api): new auth\r\n\r\nFirst paragraph.\r\n\r\nSecond one.\r\n\r\n"
            "Reviewed-by: Z\r\nBREAKING CHANGE: tokens expire\r\n  after a day\r\nRefs #12\r\n"
        )
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.body, "First paragraph.\n\nSecond one.")
        self.assertEqual(
            commit.footers,
            (
                ("Reviewed-by", "Z"),
                ("BREAKING CHANGE", "tokens expire\n  after a day"),
                ("Refs", "#12"),
            ),
        )
        self.assertEqual(commit.breaking_notes, ("tokens expire\n  after a day",))

    def test_breaking_footer_variants(self) -> None:
        for text, notes in (
            ("BREAKING-CHANGE: gone", ("gone",)),
            ("BREAKING CHANGE:\ngone", ("gone",)),
            ("BREAKING CHANGE: gone\n\nmore", ("gone\n\nmore",)),
            ("BREAKING CHANGE: a\nBREAKING CHANGE: b", ("a", "b")),
            ("Body text\nBREAKING CHANGE: gone", ("gone",)),
            ("BREAKING CHANGE #7", ("#7",)),
            ("BREAKING CHANGE:", ()),
        ):
            with self.subTest(text=text):
                commit = parse_commit(f"fix: x\n\n{text}")
                self.assertTrue(commit.breaking)
                self.assertEqual(commit.breaking_notes, notes)

    def test_breaking_mentions_that_are_not_footers(self) -> None:
        for text in ("breaking change: x", "This is no BREAKING CHANGE: x", "BREAKING CHANGES: x"):
            with self.subTest(text=text):
                self.assertFalse(parse_commit(f"fix: x\n\n{text}").breaking)

    def test_token_paragraph_before_prose_stays_in_body(self) -> None:
        commit = parse_commit("fix: x\n\nNote: careful\n\nMore prose.\n\nRefs: #1")
        self.assertEqual(commit.body, "Note: careful\n\nMore prose.")
        self.assertEqual(commit.footers, (("Refs", "#1"),))

    def test_non_conventional_commits(self) -> None:
        for text in (
            "Merge pull request #20 from org/branch",
            "feat add thing",
            "feat:",
            "feat:no space",
            "(scope): missing type",
            "feat(a(b)): nested scope",
        ):
            with self.subTest(text=text):
                self.assertEqual(parse_commit(text), Commit(text))

    def test_non_conventional_commit_with_breaking_footer(self) -> None:
        commit = parse_commit("Drop py2\n\nBREAKING CHANGE: py3 only")
        self.assertIsNone(commit.type)
        self.assertEqual(commit.group, "Breaking Changes")

    def test_invalid_input(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit(" \n ")
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_commits("feat: x")

    def test_parse_commits_keeps_order_and_skips_blank(self) -> None:
        self.assertEqual(parse_commits(["fix: a", "", "\n", "feat: b"]), [FIX, FEAT])


class TestNextVersion(unittest.TestCase):
    def check(self, cases: list[tuple[str, list[Commit], str]]) -> None:
        for base, commits, expected in cases:
            with self.subTest(base=base, commits=commits):
                self.assertEqual(next_version(base, commits), expected)

    def test_stable_versions(self) -> None:
        self.check(
            [
                ("1.4.2", [FIX, BREAKING, FEAT], "2.0.0"),
                ("1.4.2", [FIX, FEAT], "1.5.0"),
                ("1.4.2", [FIX], "1.4.3"),
                ("1.4.2", [DOCS], "1.4.3"),
                ("1.4.2", [PLAIN], "1.4.3"),
                ("v1.4.2+build.5", [FIX], "1.4.3"),
            ]
        )

    def test_pre_1_0_versions(self) -> None:
        self.check(
            [
                ("0.4.2", [BREAKING], "0.5.0"),
                ("0.4.2", [FEAT], "0.5.0"),
                ("0.4.2", [FIX], "0.4.3"),
                ("0.0.3", [BREAKING], "0.1.0"),
                ("0.9.9", [FEAT, BREAKING], "0.10.0"),
            ]
        )

    def test_prerelease_base(self) -> None:
        self.check(
            [
                ("2.0.0-rc.1", [BREAKING], "2.0.0"),
                ("1.3.0-rc.1", [FEAT], "1.3.0"),
                ("1.3.1-rc.1", [FIX], "1.3.1"),
                ("1.3.1-rc.1", [FEAT], "1.4.0"),
                ("1.3.0-rc.1", [BREAKING], "2.0.0"),
                ("0.2.0-alpha", [BREAKING], "0.2.0"),
            ]
        )

    def test_no_commits_keeps_version(self) -> None:
        self.check([("v1.4.2", [], "1.4.2"), ("1.0.0-rc.1", [], "1.0.0-rc.1")])

    def test_required_bump(self) -> None:
        self.assertEqual(required_bump("1.0.0", [BREAKING]), "major")
        self.assertEqual(required_bump("0.1.0", [BREAKING]), "minor")
        self.assertEqual(required_bump("1.0.0", [FEAT]), "minor")
        self.assertEqual(required_bump("1.0.0", [PLAIN]), "patch")
        self.assertIsNone(required_bump("1.0.0", []))

    def test_invalid_input(self) -> None:
        for bad in ("", "1.2", "1.2.3.4", "01.2.3", "1.2.3-", "1.2.3-01", "1.2.3-a..b", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_version(bad, [])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["feat: a"])  # type: ignore[list-item]


class TestRenderReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "docs: update README",
        "fix(lock): handle empty file",
        "Tidy up",
        "feat: support workspaces",
        "feat(api)!: drop v1\n\nBREAKING CHANGE: use v2\ninstead",
        "feat(cli): add --json",
    ]

    def test_build_groups_in_order(self) -> None:
        expected = Changelog(
            "2.0.0",
            "## 2.0.0 - 2026-12-24\n"
            "\n"
            "### Breaking Changes\n"
            "\n"
            "- **api:** drop v1\n"
            "  - use v2 instead\n"
            "\n"
            "### Features\n"
            "\n"
            "- support workspaces\n"
            "- **cli:** add --json\n"
            "\n"
            "### Fixes\n"
            "\n"
            "- **lock:** handle empty file\n"
            "\n"
            "### Other Changes\n"
            "\n"
            "- update README\n"
            "- Tidy up\n",
        )
        self.assertEqual(build_changelog("1.2.3", self.MESSAGES, "2026-12-24"), expected)
        self.assertEqual(build_changelog("1.2.3", iter(self.MESSAGES), "2026-12-24"), expected)

    def test_empty_groups_and_date_are_omitted(self) -> None:
        self.assertEqual(render_release_notes("v1.0.1", [FIX]), "## 1.0.1\n\n### Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(render_release_notes("1.0.0", []), "## 1.0.0\n\n_No notable changes._\n")

    def test_invalid_input(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("next", [])
        for bad in ("", "2026-02-30", "20260102", "yesterday"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                render_release_notes("1.0.0", [], bad)
        with self.assertRaises(TypeError):
            render_release_notes("1.0.0", ["feat: a"])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
