import unittest

from repo_ready.d29a_semver_bump_224 import (
    Bump,
    Commit,
    ParsedCommit,
    SemverBumpError,
    Version,
    classify_commits,
    highest_bump,
    next_version,
    parse_commit_title,
    parse_version,
)

BREAKING_BODY = "BREAKING CHANGE: the old flag is gone"


class TestParseVersion(unittest.TestCase):
    def test_plain_version(self) -> None:
        self.assertEqual(parse_version("1.2.3"), Version(1, 2, 3))

    def test_zero_version(self) -> None:
        self.assertEqual(parse_version("0.0.0"), Version(0, 0, 0))

    def test_prerelease_identifiers_are_kept(self) -> None:
        self.assertEqual(parse_version("1.0.0-rc.1").prerelease, ("rc", "1"))

    def test_build_metadata_is_dropped(self) -> None:
        self.assertEqual(str(parse_version("1.0.0+build.5")), "1.0.0")

    def test_large_numbers_are_exact(self) -> None:
        big = 10**30
        self.assertEqual(parse_version(f"{big}.0.0").major, big)

    def test_rejects_leading_zero(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("01.2.3")

    def test_rejects_leading_zero_in_numeric_prerelease(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("1.0.0-01")

    def test_rejects_v_prefix(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("v1.2.3")

    def test_rejects_missing_component(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("1.2")

    def test_rejects_empty_prerelease_identifier(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("1.0.0-rc..1")

    def test_rejects_surrounding_whitespace(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version(" 1.0.0")

    def test_rejects_trailing_newline(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("1.0.0\n")

    def test_rejects_non_string(self) -> None:
        for bad in (None, 1, b"1.0.0", ["1.0.0"], 1.0):
            with self.subTest(bad=bad), self.assertRaises(SemverBumpError):
                parse_version(bad)


class TestVersionDataclass(unittest.TestCase):
    def test_str_formats_prerelease(self) -> None:
        self.assertEqual(str(Version(2, 0, 1, ("beta", "3"))), "2.0.1-beta.3")

    def test_rejects_bool_component(self) -> None:
        with self.assertRaises(SemverBumpError):
            Version(True, 0, 0)

    def test_rejects_float_component(self) -> None:
        with self.assertRaises(SemverBumpError):
            Version(1.0, 0, 0)

    def test_rejects_negative_component(self) -> None:
        with self.assertRaises(SemverBumpError):
            Version(0, -1, 0)

    def test_rejects_list_prerelease(self) -> None:
        with self.assertRaises(SemverBumpError):
            Version(1, 0, 0, ["rc"])

    def test_rejects_invalid_prerelease_identifier(self) -> None:
        with self.assertRaises(SemverBumpError):
            Version(1, 0, 0, ("rc+1",))

    def test_rejects_identifier_with_trailing_newline(self) -> None:
        with self.assertRaises(SemverBumpError):
            Version(1, 0, 0, ("rc\n",))

    def test_rejects_non_string_identifier(self) -> None:
        with self.assertRaises(SemverBumpError):
            Version(1, 0, 0, (1,))


class TestParseCommitTitle(unittest.TestCase):
    def test_feat_is_minor(self) -> None:
        parsed = parse_commit_title("feat: add export")
        self.assertEqual(parsed, ParsedCommit("feat", None, "add export", Bump.MINOR, False))

    def test_fix_is_patch(self) -> None:
        self.assertIs(parse_commit_title("fix: crash on empty input").bump, Bump.PATCH)

    def test_perf_is_patch(self) -> None:
        self.assertIs(parse_commit_title("perf: cache lookups").bump, Bump.PATCH)

    def test_non_release_types_are_none(self) -> None:
        for kind in ("build", "chore", "ci", "docs", "refactor", "revert", "style", "test"):
            with self.subTest(kind=kind):
                self.assertIs(parse_commit_title(f"{kind}: something").bump, Bump.NONE)

    def test_scope_is_captured(self) -> None:
        self.assertEqual(parse_commit_title("fix(parser): x").scope, "parser")

    def test_bang_marks_breaking(self) -> None:
        parsed = parse_commit_title("refactor(api)!: rename")
        self.assertTrue(parsed.breaking)
        self.assertIs(parsed.bump, Bump.MAJOR)

    def test_breaking_footer_in_body(self) -> None:
        parsed = parse_commit_title("fix: change default", BREAKING_BODY)
        self.assertTrue(parsed.breaking)
        self.assertIs(parsed.bump, Bump.MAJOR)

    def test_breaking_hyphen_footer_in_body(self) -> None:
        self.assertTrue(parse_commit_title("feat: x", "BREAKING-CHANGE: gone").breaking)

    def test_breaking_footer_must_start_a_line(self) -> None:
        self.assertFalse(parse_commit_title("feat: x", "see BREAKING CHANGE: gone").breaking)

    def test_breaking_footer_needs_text(self) -> None:
        self.assertFalse(parse_commit_title("feat: x", "BREAKING CHANGE:   ").breaking)

    def test_non_breaking_body_is_ignored(self) -> None:
        parsed = parse_commit_title("feat: x", "Plain body text")
        self.assertFalse(parsed.breaking)
        self.assertIs(parsed.bump, Bump.MINOR)

    def test_rejects_unknown_type(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title("wip: stuff")

    def test_rejects_uppercase_type(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title("Feat: stuff")

    def test_rejects_missing_colon_space(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title("feat:stuff")

    def test_rejects_empty_description(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title("feat: ")

    def test_rejects_empty_scope(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title("feat(): x")

    def test_rejects_empty_title(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title("")

    def test_rejects_surrounding_whitespace(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title("feat: x ")

    def test_rejects_multiline_title(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title("feat: x\nfix: y")

    def test_rejects_non_string_title(self) -> None:
        for bad in (None, 3, ["feat: x"], b"feat: x"):
            with self.subTest(bad=bad), self.assertRaises(SemverBumpError):
                parse_commit_title(bad)

    def test_rejects_non_string_body(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title("feat: x", None)


class TestCommitRecord(unittest.TestCase):
    def test_body_defaults_to_empty(self) -> None:
        self.assertEqual(Commit("fix: x").body, "")

    def test_rejects_non_string_title(self) -> None:
        with self.assertRaises(SemverBumpError):
            Commit(42)

    def test_rejects_non_string_body(self) -> None:
        with self.assertRaises(SemverBumpError):
            Commit("fix: x", ["BREAKING CHANGE: x"])


class TestClassifyAndHighestBump(unittest.TestCase):
    def test_empty_is_none(self) -> None:
        self.assertIs(highest_bump([]), Bump.NONE)

    def test_classify_keeps_input_order(self) -> None:
        result = classify_commits(["fix: a", "feat: b"])
        self.assertEqual([item.type for item in result], ["fix", "feat"])

    def test_classify_returns_tuple(self) -> None:
        self.assertIsInstance(classify_commits(["fix: a"]), tuple)

    def test_accepts_commit_records(self) -> None:
        self.assertIs(highest_bump([Commit("fix: a", BREAKING_BODY)]), Bump.MAJOR)

    def test_highest_wins_regardless_of_order(self) -> None:
        titles = ["fix: a", "feat: b", "docs: c"]
        self.assertIs(highest_bump(titles), Bump.MINOR)
        self.assertIs(highest_bump(list(reversed(titles))), Bump.MINOR)

    def test_bump_ordering(self) -> None:
        self.assertLess(Bump.NONE, Bump.PATCH)
        self.assertLess(Bump.PATCH, Bump.MINOR)
        self.assertLess(Bump.MINOR, Bump.MAJOR)

    def test_string_is_not_a_commit_list(self) -> None:
        with self.assertRaises(SemverBumpError):
            highest_bump("fix: a")

    def test_single_commit_record_is_not_a_list(self) -> None:
        with self.assertRaises(SemverBumpError):
            classify_commits(Commit("fix: a"))

    def test_none_is_not_a_list(self) -> None:
        with self.assertRaises(SemverBumpError):
            highest_bump(None)

    def test_malformed_record_in_list_raises(self) -> None:
        with self.assertRaises(SemverBumpError):
            highest_bump(["fix: a", ["feat: b"]])

    def test_non_string_non_commit_item_raises(self) -> None:
        with self.assertRaises(SemverBumpError):
            highest_bump([None])

    def test_malformed_title_raises(self) -> None:
        with self.assertRaises(SemverBumpError):
            classify_commits(["fix: ok", "not conventional"])


class TestNextVersion(unittest.TestCase):
    def test_patch_bump(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")

    def test_minor_bump_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")

    def test_major_bump_resets_minor_and_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat: a", "fix!: b"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        self.assertEqual(next_version("1.2.3", [Commit("feat: a", BREAKING_BODY)]), "2.0.0")

    def test_no_release_when_only_non_release_types(self) -> None:
        self.assertIsNone(next_version("1.2.3", ["docs: a", "chore: b"]))

    def test_no_release_for_empty_commits(self) -> None:
        self.assertIsNone(next_version("1.2.3", []))

    def test_zero_version_feat(self) -> None:
        self.assertEqual(next_version("0.0.0", ["feat: a"]), "0.1.0")

    def test_zero_version_breaking(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: a"]), "1.0.0")

    def test_accepts_version_object(self) -> None:
        self.assertEqual(next_version(Version(3, 1, 4), ["fix: a"]), "3.1.5")

    def test_build_metadata_on_current_is_ignored(self) -> None:
        self.assertEqual(next_version("1.2.3+meta", ["fix: a"]), "1.2.4")

    def test_large_version_boundary(self) -> None:
        big = 10**20
        self.assertEqual(next_version(f"{big}.9.9", ["fix!: a"]), f"{big + 1}.0.0")

    def test_prerelease_argument_is_appended(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat: a"], prerelease="rc.1"), "1.3.0-rc.1")

    def test_prerelease_argument_with_no_release_is_none(self) -> None:
        self.assertIsNone(next_version("1.2.3", ["docs: a"], prerelease="rc.1"))

    def test_prerelease_current_patch_finalizes(self) -> None:
        self.assertEqual(next_version("1.2.3-rc.1", ["fix: a"]), "1.2.3")

    def test_prerelease_current_minor_over_patch_base(self) -> None:
        self.assertEqual(next_version("1.2.3-rc.1", ["feat: a"]), "1.3.0")

    def test_prerelease_current_minor_over_minor_base_finalizes(self) -> None:
        self.assertEqual(next_version("1.3.0-rc.1", ["feat: a"]), "1.3.0")

    def test_prerelease_current_major_over_major_base_finalizes(self) -> None:
        self.assertEqual(next_version("2.0.0-beta.2", ["fix!: a"]), "2.0.0")

    def test_prerelease_current_major_over_minor_base(self) -> None:
        self.assertEqual(next_version("2.1.0-rc.1", ["feat!: a"]), "3.0.0")

    def test_prerelease_current_new_prerelease_suffix(self) -> None:
        self.assertEqual(next_version("1.0.0-rc.1", ["fix: a"], prerelease="rc.2"), "1.0.0-rc.2")

    def test_order_independent(self) -> None:
        a = next_version("1.0.0", ["fix: a", "feat: b"])
        b = next_version("1.0.0", ["feat: b", "fix: a"])
        self.assertEqual(a, b)

    def test_rejects_invalid_current(self) -> None:
        for bad in ("1.2", "v1.2.3", None, 1, ["1.2.3"]):
            with self.subTest(bad=bad), self.assertRaises(SemverBumpError):
                next_version(bad, ["fix: a"])

    def test_rejects_invalid_commits_even_without_release_type(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["docs: fine", "garbage"])

    def test_rejects_prerelease_with_trailing_newline(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["fix: a"], prerelease="rc.1\n")

    def test_rejects_non_string_prerelease(self) -> None:
        for bad in (1, ["rc"], b"rc"):
            with self.subTest(bad=bad), self.assertRaises(SemverBumpError):
                next_version("1.0.0", ["fix: a"], prerelease=bad)

    def test_rejects_invalid_prerelease_string(self) -> None:
        for bad in ("", "rc..1", "rc+1", "01", " rc"):
            with self.subTest(bad=bad), self.assertRaises(SemverBumpError):
                next_version("1.0.0", ["fix: a"], prerelease=bad)

    def test_rejects_string_commits(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", "fix: a")


if __name__ == "__main__":
    unittest.main()
