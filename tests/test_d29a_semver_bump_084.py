import unittest

from repo_ready.d29a_semver_bump_084 import (
    BUMP_LEVELS,
    CommitParseError,
    ConventionalCommit,
    SemVer,
    SemVerError,
    compare_versions,
    determine_bump,
    next_version,
    parse_commit,
    parse_version,
    releasable_commits,
)

HUGE = "9" * 5000


class TestParseVersion(unittest.TestCase):
    def test_core_version(self) -> None:
        self.assertEqual(parse_version("1.2.3"), SemVer(1, 2, 3))

    def test_prerelease_and_build(self) -> None:
        v = parse_version("1.0.0-alpha.1+exp.sha.5114f85")
        self.assertEqual(v.prerelease, ("alpha", "1"))
        self.assertEqual(v.build, ("exp", "sha", "5114f85"))

    def test_zero_is_allowed(self) -> None:
        self.assertEqual(parse_version("0.0.0").base, (0, 0, 0))

    def test_round_trip_str(self) -> None:
        for text in ("0.0.1", "2.0.0-rc.1", "2.0.0-x-y.1+b1.b2"):
            self.assertEqual(str(parse_version(text)), text)

    def test_rejects_leading_zero(self) -> None:
        with self.assertRaises(SemVerError):
            parse_version("01.2.3")

    def test_rejects_leading_zero_prerelease_numeric(self) -> None:
        with self.assertRaises(SemVerError):
            parse_version("1.0.0-01")

    def test_rejects_missing_patch(self) -> None:
        with self.assertRaises(SemVerError):
            parse_version("1.2")

    def test_rejects_v_prefix(self) -> None:
        with self.assertRaises(SemVerError):
            parse_version("v1.2.3")

    def test_rejects_trailing_newline(self) -> None:
        with self.assertRaises(SemVerError):
            parse_version("1.2.3\n")

    def test_rejects_empty_string(self) -> None:
        with self.assertRaises(SemVerError):
            parse_version("")

    def test_rejects_unicode_digits(self) -> None:
        with self.assertRaises(SemVerError):
            parse_version("\u0661.0.0")

    def test_rejects_oversized_core_as_semver_error(self) -> None:
        with self.assertRaises(SemVerError):
            parse_version(f"{HUGE}.0.0")

    def test_rejects_non_string(self) -> None:
        for bad in (None, 1, 1.0, ["1.0.0"], b"1.0.0"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_version(bad)


class TestSemVerDataclass(unittest.TestCase):
    def test_negative_component_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SemVer(-1, 0, 0)

    def test_bool_component_rejected(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(True, 0, 0)

    def test_float_component_rejected(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1, 0, 0.0)  # type: ignore[arg-type]

    def test_prerelease_must_be_tuple(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1, 0, 0, ["rc"])  # type: ignore[arg-type]

    def test_prerelease_identifier_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1, 0, 0, (1,))  # type: ignore[arg-type]

    def test_invalid_prerelease_identifier(self) -> None:
        with self.assertRaises(SemVerError):
            SemVer(1, 0, 0, ("rc.1",))

    def test_invalid_build_identifier(self) -> None:
        with self.assertRaises(SemVerError):
            SemVer(1, 0, 0, (), ("",))


class TestCompareVersions(unittest.TestCase):
    def test_numeric_ordering(self) -> None:
        self.assertEqual(compare_versions("1.2.3", "1.10.0"), -1)
        self.assertEqual(compare_versions("2.0.0", "1.99.99"), 1)

    def test_equal(self) -> None:
        self.assertEqual(compare_versions("1.0.0", "1.0.0"), 0)

    def test_build_metadata_ignored(self) -> None:
        self.assertEqual(compare_versions("1.0.0+a", "1.0.0+b"), 0)

    def test_prerelease_lower_than_release(self) -> None:
        self.assertEqual(compare_versions("1.0.0-rc.1", "1.0.0"), -1)

    def test_spec_example_chain(self) -> None:
        chain = [
            "1.0.0-alpha",
            "1.0.0-alpha.1",
            "1.0.0-alpha.beta",
            "1.0.0-beta",
            "1.0.0-beta.2",
            "1.0.0-beta.11",
            "1.0.0-rc.1",
            "1.0.0",
        ]
        for lower, higher in zip(chain, chain[1:]):
            with self.subTest(lower=lower, higher=higher):
                self.assertEqual(compare_versions(lower, higher), -1)

    def test_numeric_identifiers_compare_numerically(self) -> None:
        self.assertEqual(compare_versions("1.0.0-2", "1.0.0-10"), -1)

    def test_numeric_lower_than_alphanumeric(self) -> None:
        self.assertEqual(compare_versions("1.0.0-99", "1.0.0-a"), -1)

    def test_accepts_semver_objects(self) -> None:
        self.assertEqual(compare_versions(SemVer(1, 0, 0), "1.0.0"), 0)

    def test_rejects_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            compare_versions(None, "1.0.0")
        with self.assertRaises(TypeError):
            compare_versions("1.0.0", 1)

    def test_rejects_malformed(self) -> None:
        with self.assertRaises(SemVerError):
            compare_versions("1.0", "1.0.0")


class TestParseCommit(unittest.TestCase):
    def test_feat(self) -> None:
        c = parse_commit("feat: add exporter")
        self.assertEqual((c.type, c.scope, c.description, c.breaking), ("feat", None, "add exporter", False))
        self.assertEqual(c.level, "minor")

    def test_scope(self) -> None:
        self.assertEqual(parse_commit("fix(api): handle empty").scope, "api")

    def test_type_lowercased(self) -> None:
        self.assertEqual(parse_commit("FEAT: x").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        c = parse_commit("refactor(core)!: drop v1 api")
        self.assertTrue(c.breaking)
        self.assertEqual(c.level, "major")

    def test_breaking_footer_in_body(self) -> None:
        c = parse_commit("fix: tweak", "Details.\n\nBREAKING CHANGE: config keys renamed")
        self.assertTrue(c.breaking)
        self.assertEqual(c.level, "major")

    def test_breaking_hyphen_footer(self) -> None:
        self.assertTrue(parse_commit("fix: t", "BREAKING-CHANGE: gone").breaking)

    def test_breaking_footer_must_start_line(self) -> None:
        self.assertFalse(parse_commit("fix: t", "see BREAKING CHANGE: nope").breaking)

    def test_no_release_type(self) -> None:
        self.assertIsNone(parse_commit("docs: readme").level)

    def test_rejects_non_conventional(self) -> None:
        for bad in ("Merge branch 'x'", "fix:missing space", "feat(): empty scope", "feat: ", "feat:  two"):
            with self.subTest(bad=bad), self.assertRaises(CommitParseError):
                parse_commit(bad)

    def test_rejects_multiline_title(self) -> None:
        with self.assertRaises(CommitParseError):
            parse_commit("feat: a\nb")

    def test_rejects_wrong_types(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_commit("feat: x", None)  # type: ignore[arg-type]


class TestConventionalCommitValidation(unittest.TestCase):
    def test_valid_direct_construction(self) -> None:
        self.assertEqual(ConventionalCommit("fix", "x").level, "patch")

    def test_perf_is_patch(self) -> None:
        self.assertEqual(ConventionalCommit("perf", "x").level, "patch")

    def test_breaking_flag_wins_for_any_type(self) -> None:
        self.assertEqual(ConventionalCommit("docs", "x", breaking=True).level, "major")

    def test_rejects_bad_type(self) -> None:
        with self.assertRaises(CommitParseError):
            ConventionalCommit("fix-it", "x")

    def test_rejects_whitespace_description(self) -> None:
        with self.assertRaises(CommitParseError):
            ConventionalCommit("fix", " x")

    def test_rejects_empty_scope(self) -> None:
        with self.assertRaises(CommitParseError):
            ConventionalCommit("fix", "x", scope="")

    def test_rejects_non_bool_breaking(self) -> None:
        with self.assertRaises(TypeError):
            ConventionalCommit("fix", "x", breaking=1)  # type: ignore[arg-type]

    def test_rejects_non_str_type(self) -> None:
        with self.assertRaises(TypeError):
            ConventionalCommit(1, "x")  # type: ignore[arg-type]


class TestDetermineBump(unittest.TestCase):
    def test_empty_is_none(self) -> None:
        self.assertIsNone(determine_bump([]))

    def test_no_release_commits(self) -> None:
        self.assertIsNone(determine_bump(["docs: a", "chore: b"]))

    def test_highest_level_wins(self) -> None:
        self.assertEqual(determine_bump(["fix: a", "feat: b"]), "minor")
        self.assertEqual(determine_bump(["feat: b", "fix!: c"]), "major")

    def test_order_independent(self) -> None:
        titles = ["fix: a", "feat: b", "docs: c"]
        self.assertEqual(determine_bump(titles), determine_bump(list(reversed(titles))))

    def test_accepts_tuple_and_objects(self) -> None:
        self.assertEqual(determine_bump((ConventionalCommit("fix", "a"),)), "patch")

    def test_levels_constant(self) -> None:
        self.assertEqual(BUMP_LEVELS, ("major", "minor", "patch"))

    def test_rejects_string_as_commits(self) -> None:
        with self.assertRaises(TypeError):
            determine_bump("feat: a")

    def test_rejects_non_sequence(self) -> None:
        with self.assertRaises(TypeError):
            determine_bump(None)
        with self.assertRaises(TypeError):
            determine_bump({"feat: a"})

    def test_rejects_non_commit_item(self) -> None:
        with self.assertRaises(TypeError):
            determine_bump(["feat: a", 3])
        with self.assertRaises(TypeError):
            determine_bump([["feat: a"]])

    def test_malformed_title_raises(self) -> None:
        with self.assertRaises(CommitParseError):
            determine_bump(["feat: a", "Merge branch 'x'"])


class TestReleasableCommits(unittest.TestCase):
    def test_filters_non_release(self) -> None:
        result = releasable_commits(["docs: a", "fix: b"])
        self.assertEqual([c.description for c in result], ["b"])

    def test_deterministic_order(self) -> None:
        titles = ["fix(b): z", "feat: y", "fix(a): x", "feat!: w", "fix: v"]
        expected = releasable_commits(titles)
        self.assertEqual(expected, releasable_commits(list(reversed(titles))))
        self.assertEqual([c.level for c in expected], ["major", "minor", "patch", "patch", "patch"])

    def test_scope_absent_sorts_first(self) -> None:
        result = releasable_commits(["fix(a): x", "fix: y"])
        self.assertEqual([c.scope for c in result], [None, "a"])

    def test_empty(self) -> None:
        self.assertEqual(releasable_commits([]), ())


class TestNextVersion(unittest.TestCase):
    def test_patch_bump(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["fix: a"])), "1.2.4")

    def test_minor_resets_patch(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["feat: a", "fix: b"])), "1.3.0")

    def test_major_resets_minor_and_patch(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["feat!: a"])), "2.0.0")

    def test_from_zero_major(self) -> None:
        self.assertEqual(str(next_version("0.1.0", ["feat!: a"])), "1.0.0")

    def test_no_release_returns_current(self) -> None:
        current = parse_version("1.2.3-rc.1+meta")
        self.assertEqual(next_version(current, ["docs: a"]), current)

    def test_empty_commits_returns_current(self) -> None:
        self.assertEqual(str(next_version("3.4.5", [])), "3.4.5")

    def test_build_metadata_dropped_on_bump(self) -> None:
        self.assertEqual(str(next_version("1.0.0+build.9", ["fix: a"])), "1.0.1")

    def test_accepts_semver_object(self) -> None:
        self.assertEqual(str(next_version(SemVer(1, 0, 0), ["fix: a"])), "1.0.1")

    def test_large_numbers(self) -> None:
        big = str(10**30)
        self.assertEqual(str(next_version(f"{big}.0.0", ["feat: a"])), f"{big}.1.0")

    def test_prerelease_start(self) -> None:
        self.assertEqual(str(next_version("1.0.0", ["feat: a"], prerelease="rc")), "1.1.0-rc.1")

    def test_prerelease_counter_increments(self) -> None:
        self.assertEqual(str(next_version("1.1.0-rc.1", ["fix: a"], prerelease="rc")), "1.1.0-rc.2")

    def test_prerelease_new_label_restarts_counter(self) -> None:
        self.assertEqual(str(next_version("1.1.0-alpha.4", ["fix: a"], prerelease="rc")), "1.1.0-rc.1")

    def test_prerelease_base_satisfied_keeps_base(self) -> None:
        # 1.0.0-rc.1 + feat is already satisfied by 1.0.0, so only the counter moves.
        self.assertEqual(str(next_version("1.0.0-rc.1", ["feat: a"], prerelease="rc")), "1.0.0-rc.2")

    def test_prerelease_base_bumps_when_not_satisfied(self) -> None:
        # 1.0.1-rc.1 + feat needs 1.1.0, so the pre-release base moves.
        self.assertEqual(str(next_version("1.0.1-rc.1", ["feat: a"], prerelease="rc")), "1.1.0-rc.1")

    def test_prerelease_current_released_by_fix(self) -> None:
        self.assertEqual(str(next_version("1.0.0-rc.3", ["fix: a"])), "1.0.0")

    def test_prerelease_current_released_by_feat_when_patch_zero(self) -> None:
        self.assertEqual(str(next_version("1.2.0-rc.1", ["feat: a"])), "1.2.0")

    def test_prerelease_current_major_not_satisfied(self) -> None:
        self.assertEqual(str(next_version("1.2.0-rc.1", ["feat!: a"])), "2.0.0")

    def test_prerelease_current_major_satisfied(self) -> None:
        self.assertEqual(str(next_version("2.0.0-rc.1", ["feat!: a"])), "2.0.0")

    def test_prerelease_current_without_counter_label_restarts(self) -> None:
        self.assertEqual(str(next_version("1.1.0-rc", ["fix: a"], prerelease="rc")), "1.1.0-rc.1")

    def test_prerelease_none_is_plain_release(self) -> None:
        self.assertEqual(str(next_version("1.0.0", ["fix: a"], prerelease=None)), "1.0.1")

    def test_prerelease_with_no_release_commits_unchanged(self) -> None:
        self.assertEqual(str(next_version("1.0.0", ["docs: a"], prerelease="rc")), "1.0.0")

    def test_rejects_invalid_current(self) -> None:
        with self.assertRaises(SemVerError):
            next_version("1.2", ["fix: a"])

    def test_rejects_wrong_current_type(self) -> None:
        with self.assertRaises(TypeError):
            next_version(None, ["fix: a"])  # type: ignore[arg-type]

    def test_rejects_invalid_prerelease_label(self) -> None:
        for bad in ("", "1", "rc.1", "r c", "rc!"):
            with self.subTest(bad=bad), self.assertRaises(SemVerError):
                next_version("1.0.0", ["feat: a"], prerelease=bad)

    def test_rejects_non_str_prerelease(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["feat: a"], prerelease=1)  # type: ignore[arg-type]

    def test_rejects_non_sequence_commits(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", "fix: a")

    def test_rejects_malformed_commit(self) -> None:
        with self.assertRaises(CommitParseError):
            next_version("1.0.0", ["Merge branch 'x'"])

    def test_overflow_string_is_semver_error(self) -> None:
        with self.assertRaises(SemVerError):
            next_version(f"{HUGE}.0.0", ["fix: a"])


if __name__ == "__main__":
    unittest.main()
