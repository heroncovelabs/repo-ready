import unittest

from repo_ready.changelog_builder_d25o1_027 import (
    Changelog,
    Commit,
    build_changelog,
    next_version,
    parse_commit,
    parse_commits,
    render_release_notes,
)

FEAT = Commit("feat", "a")
FIX = Commit("fix", "a")
CHORE = Commit("chore", "a")
BREAKING = Commit("fix", "a", breaking=True)
PLAIN = Commit(None, "Update things")


class TestParseCommit(unittest.TestCase):
    def test_headers(self) -> None:
        cases = {
            "feat: add flag": Commit("feat", "add flag"),
            "fix(cli): handle: colon": Commit("fix", "handle: colon", "cli"),
            "feat!: drop api": Commit("feat", "drop api", breaking=True),
            "refactor(api/v1)!: drop": Commit("refactor", "drop", "api/v1", breaking=True),
            "  FEAT( ui ):  shiny  ": Commit("feat", "shiny", "ui"),
            "fix(): blank scope": Commit("fix", "blank scope"),
        }
        for message, expected in cases.items():
            with self.subTest(message=message):
                self.assertEqual(parse_commit(message), expected)

    def test_non_conventional(self) -> None:
        for message in (
            "Merge pull request #20 from org/branch",
            "feat add thing",
            "feat:",
            "feat:no space",
            "feat(a(b)): nested",
            "feat !: space",
            "(scope): missing type",
        ):
            with self.subTest(message=message):
                self.assertEqual(parse_commit(message + "\n\nBody"), Commit(None, message))

    def test_breaking_footers(self) -> None:
        for token in ("BREAKING CHANGE", "BREAKING-CHANGE"):
            with self.subTest(token=token):
                self.assertEqual(
                    parse_commit(f"feat(api): new\r\n\r\nBody.\r\n\r\n{token}: old is gone"),
                    Commit("feat", "new", "api", True, ("old is gone",)),
                )

    def test_multiline_and_repeated_breaking_footers(self) -> None:
        commit = parse_commit(
            "fix: x\n\nReviewed-by: Z\nBREAKING CHANGE: first\n  continued\n\nmore\n"
            "Refs #12\nignored\nBREAKING CHANGE: second\nSigned-off-by: Z"
        )
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.breaking_notes, ("first continued more", "second"))

    def test_bang_with_footer(self) -> None:
        self.assertEqual(
            parse_commit("feat!: x\n\nBREAKING CHANGE: y"),
            Commit("feat", "x", breaking=True, breaking_notes=("y",)),
        )

    def test_footer_without_description_is_still_breaking(self) -> None:
        self.assertEqual(
            parse_commit("feat: x\n\nBREAKING CHANGE:"), Commit("feat", "x", breaking=True)
        )

    def test_breaking_footer_on_non_conventional_commit(self) -> None:
        self.assertEqual(
            parse_commit("Drop it\n\nBREAKING CHANGE: gone"),
            Commit(None, "Drop it", breaking=True, breaking_notes=("gone",)),
        )

    def test_breaking_token_as_first_line(self) -> None:
        for token in ("BREAKING CHANGE", "BREAKING-CHANGE"):
            with self.subTest(token=token):
                commit = parse_commit(f"{token}: gone")
                self.assertTrue(commit.breaking)
                self.assertEqual(commit.breaking_notes, ("gone",))

    def test_similar_text_is_not_breaking(self) -> None:
        for body in ("breaking change: x", "This is no BREAKING CHANGE: x", "BREAKING CHANGE x"):
            with self.subTest(body=body):
                self.assertFalse(parse_commit(f"fix: a\n\n{body}").breaking)

    def test_invalid_messages(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit(" \n ")
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]

    def test_parse_commits_keeps_order_and_skips_blank(self) -> None:
        self.assertEqual(parse_commits(["fix: a", "", "\n", "Update things"]), [FIX, PLAIN])
        with self.assertRaises(TypeError):
            parse_commits([None])  # type: ignore[list-item]


class TestNextVersion(unittest.TestCase):
    def check(self, cases: list[tuple[str, list[Commit], str]]) -> None:
        for base, commits, expected in cases:
            with self.subTest(base=base, commits=commits):
                self.assertEqual(next_version(base, commits), expected)

    def test_stable(self) -> None:
        self.check(
            [
                ("1.4.2", [FIX, FEAT, BREAKING], "2.0.0"),
                ("1.4.2", [FEAT, FIX], "1.5.0"),
                ("1.4.2", [FIX], "1.4.3"),
                ("1.4.2", [CHORE], "1.4.3"),
                ("1.4.2", [PLAIN], "1.4.3"),
                ("v1.4.2+build.5", [FIX], "1.4.3"),
            ]
        )

    def test_pre_one_zero(self) -> None:
        self.check(
            [
                ("0.4.2", [BREAKING, FIX], "0.5.0"),
                ("0.4.2", [FEAT], "0.5.0"),
                ("0.4.2", [FIX], "0.4.3"),
                ("0.4.2", [PLAIN], "0.4.3"),
                ("0.0.3", [BREAKING], "0.1.0"),
                ("0.9.9", [BREAKING], "0.10.0"),
            ]
        )

    def test_no_commits(self) -> None:
        self.check([("1.4.2", [], "1.4.2"), ("v1.0.0-rc.1", [], "1.0.0-rc.1")])

    def test_prerelease_base(self) -> None:
        self.check(
            [
                ("2.0.0-rc.1", [BREAKING], "2.0.0"),
                ("2.1.0-rc.1", [BREAKING], "3.0.0"),
                ("1.0.0-rc.1", [FEAT], "1.0.0"),
                ("1.0.1-rc.1", [FEAT], "1.1.0"),
                ("1.0.1-rc.1", [FIX], "1.0.1"),
                ("0.2.0-alpha", [BREAKING], "0.2.0"),
            ]
        )

    def test_invalid_input(self) -> None:
        for bad in ("", "1.2", "1.2.3.4", "01.2.3", "1.2.3-", "1.2.3-01", "1.2.3-a..b", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_version(bad, [])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["feat: a"])  # type: ignore[list-item]


class TestReleaseNotes(unittest.TestCase):
    MESSAGES = [
        "Update things",
        "docs(readme): explain",
        "fix(cli): crash",
        "feat: shiny",
        "feat(api): new\n\nBREAKING CHANGE: old is gone",
        "fix: another",
        "chore!: drop py3.10",
    ]

    def test_build_groups_in_order(self) -> None:
        expected = Changelog(
            "2.0.0",
            "## 2.0.0 - 2026-01-02\n\n"
            "### Breaking Changes\n\n"
            "- **api:** new\n"
            "  - old is gone\n"
            "- drop py3.10\n\n"
            "### Features\n\n"
            "- shiny\n\n"
            "### Fixes\n\n"
            "- **cli:** crash\n"
            "- another\n\n"
            "### Other Changes\n\n"
            "- Update things\n"
            "- **readme:** explain\n",
        )
        self.assertEqual(build_changelog("1.2.3", self.MESSAGES, "2026-01-02"), expected)
        self.assertEqual(build_changelog("1.2.3", iter(self.MESSAGES), "2026-01-02"), expected)

    def test_empty_groups_and_date_are_omitted(self) -> None:
        self.assertEqual(render_release_notes("v1.0.1", [FIX]), "## 1.0.1\n\n### Fixes\n\n- a\n")

    def test_no_commits(self) -> None:
        self.assertEqual(
            render_release_notes("1.0.0", []), "## 1.0.0\n\n_No notable changes._\n"
        )

    def test_invalid_input(self) -> None:
        with self.assertRaises(ValueError):
            render_release_notes("next", [])
        for bad in ("", "20260102", "2026-02-30", 5):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                render_release_notes("1.0.0", [], bad)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_release_notes("1.0.0", ["feat: a"])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
