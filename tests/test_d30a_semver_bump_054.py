import dataclasses
import unittest

from repo_ready.d30a_semver_bump_054 import (
    BUMP_LEVELS,
    CommitTitleError,
    InvalidVersionError,
    ParsedCommit,
    SemverBumpError,
    Version,
    next_version,
    parse_commit_title,
    parse_version,
    plan_bump,
)


class TestParseVersion(unittest.TestCase):
    def test_plain_version(self) -> None:
        self.assertEqual(parse_version("1.2.3"), Version(1, 2, 3, ()))

    def test_zero_version(self) -> None:
        self.assertEqual(parse_version("0.0.0"), Version(0, 0, 0))

    def test_prerelease_identifiers_are_split(self) -> None:
        self.assertEqual(parse_version("1.0.0-rc.10.alpha-1").prerelease, ("rc", "10", "alpha-1"))

    def test_build_metadata_is_validated_and_dropped(self) -> None:
        self.assertEqual(parse_version("1.0.0+exp.sha.5114f85"), Version(1, 0, 0))

    def test_round_trip_str(self) -> None:
        self.assertEqual(str(parse_version("2.1.0-beta.2")), "2.1.0-beta.2")

    def test_large_numbers_are_exact(self) -> None:
        big = 10**30
        self.assertEqual(parse_version(f"{big}.0.0").major, big)

    def test_leading_v_rejected(self) -> None:
        with self.assertRaises(InvalidVersionError):
            parse_version("v1.2.3")

    def test_leading_zero_rejected(self) -> None:
        with self.assertRaises(InvalidVersionError):
            parse_version("01.2.3")

    def test_leading_zero_numeric_prerelease_rejected(self) -> None:
        with self.assertRaises(InvalidVersionError):
            parse_version("1.0.0-01")

    def test_trailing_newline_rejected(self) -> None:
        with self.assertRaises(InvalidVersionError):
            parse_version("1.2.3\n")

    def test_empty_string_rejected(self) -> None:
        with self.assertRaises(InvalidVersionError):
            parse_version("")

    def test_missing_patch_rejected(self) -> None:
        with self.assertRaises(InvalidVersionError):
            parse_version("1.2")

    def test_non_ascii_digit_rejected(self) -> None:
        with self.assertRaises(InvalidVersionError):
            parse_version("\u0661.0.0")

    def test_none_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_version(None)  # type: ignore[arg-type]

    def test_bytes_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_version(b"1.0.0")  # type: ignore[arg-type]


class TestVersionDataclass(unittest.TestCase):
    def test_is_frozen(self) -> None:
        version = Version(1, 0, 0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            version.major = 2  # type: ignore[misc]

    def test_bool_component_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            Version(True, 0, 0)  # type: ignore[arg-type]

    def test_float_component_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            Version(1.0, 0, 0)  # type: ignore[arg-type]

    def test_negative_component_rejected(self) -> None:
        with self.assertRaises(InvalidVersionError):
            Version(-1, 0, 0)

    def test_prerelease_must_be_tuple(self) -> None:
        with self.assertRaises(TypeError):
            Version(1, 0, 0, ["rc"])  # type: ignore[arg-type]

    def test_prerelease_identifier_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            Version(1, 0, 0, (["rc"],))  # type: ignore[arg-type]

    def test_invalid_prerelease_identifier_rejected(self) -> None:
        with self.assertRaises(InvalidVersionError):
            Version(1, 0, 0, ("rc.1",))

    def test_precedence_prerelease_before_release(self) -> None:
        self.assertLess(parse_version("1.0.0-rc.1"), parse_version("1.0.0"))

    def test_precedence_numeric_before_alphanumeric(self) -> None:
        self.assertLess(parse_version("1.0.0-1"), parse_version("1.0.0-alpha"))

    def test_precedence_numeric_compared_as_integers(self) -> None:
        self.assertLess(parse_version("1.0.0-rc.2"), parse_version("1.0.0-rc.10"))

    def test_precedence_longer_prerelease_wins_on_tie(self) -> None:
        self.assertLess(parse_version("1.0.0-alpha"), parse_version("1.0.0-alpha.1"))

    def test_precedence_core_before_prerelease(self) -> None:
        self.assertLess(parse_version("1.0.0-rc.9"), parse_version("1.1.0-alpha"))

    def test_ordering_against_non_version_is_not_implemented(self) -> None:
        self.assertIs(Version(1, 0, 0).__lt__("1.0.0"), NotImplemented)

    def test_ordering_comparison_operators(self) -> None:
        low, high = parse_version("1.0.0-rc.1"), parse_version("1.0.0")
        self.assertLessEqual(low, high)
        self.assertGreater(high, low)
        self.assertGreaterEqual(high, low)
        self.assertLessEqual(low, low)
        self.assertGreaterEqual(high, high)


class TestParseCommitTitle(unittest.TestCase):
    def test_feat_is_minor(self) -> None:
        commit = parse_commit_title("feat(api): add endpoint")
        self.assertEqual(commit, ParsedCommit("feat", "api", "add endpoint", False, "minor"))

    def test_fix_is_patch(self) -> None:
        self.assertEqual(parse_commit_title("fix: crash").bump, "patch")

    def test_perf_is_patch(self) -> None:
        self.assertEqual(parse_commit_title("perf: faster").bump, "patch")

    def test_docs_is_no_bump(self) -> None:
        self.assertEqual(parse_commit_title("docs: readme").bump, "none")

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit_title("FEAT: loud").type, "feat")

    def test_missing_scope_is_none(self) -> None:
        self.assertIsNone(parse_commit_title("fix: x").scope)

    def test_bang_marks_breaking_major(self) -> None:
        commit = parse_commit_title("chore(core)!: drop python 3.10")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.bump, "major")

    def test_bang_without_scope_is_breaking(self) -> None:
        self.assertEqual(parse_commit_title("fix!: change").bump, "major")

    def test_breaking_footer_in_body_is_major(self) -> None:
        commit = parse_commit_title("fix: x", "details\n\nBREAKING CHANGE: removed flag")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.bump, "major")

    def test_breaking_hyphen_footer_in_body_is_major(self) -> None:
        self.assertEqual(
            parse_commit_title("docs: x", "BREAKING-CHANGE: gone").bump, "major"
        )

    def test_breaking_footer_must_start_a_line(self) -> None:
        commit = parse_commit_title("fix: x", "mention BREAKING CHANGE: inline")
        self.assertFalse(commit.breaking)
        self.assertEqual(commit.bump, "patch")

    def test_empty_body_is_allowed(self) -> None:
        self.assertEqual(parse_commit_title("feat: x", "").bump, "minor")

    def test_description_trailing_spaces_stripped(self) -> None:
        self.assertEqual(parse_commit_title("fix: x   ").description, "x")

    def test_title_without_colon_rejected(self) -> None:
        with self.assertRaises(CommitTitleError):
            parse_commit_title("just a sentence")

    def test_missing_space_after_colon_rejected(self) -> None:
        with self.assertRaises(CommitTitleError):
            parse_commit_title("fix:x")

    def test_empty_description_rejected(self) -> None:
        with self.assertRaises(CommitTitleError):
            parse_commit_title("fix: ")

    def test_empty_scope_rejected(self) -> None:
        with self.assertRaises(CommitTitleError):
            parse_commit_title("fix(): x")

    def test_newline_in_title_rejected(self) -> None:
        with self.assertRaises(CommitTitleError):
            parse_commit_title("fix: x\n")

    def test_empty_title_rejected(self) -> None:
        with self.assertRaises(CommitTitleError):
            parse_commit_title("")

    def test_title_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit_title(None)  # type: ignore[arg-type]

    def test_body_must_be_str_or_none(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit_title("fix: x", 5)  # type: ignore[arg-type]

    def test_error_is_semver_bump_error(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title("nope")


class TestPlanBump(unittest.TestCase):
    def test_empty_input_gives_empty_plan(self) -> None:
        self.assertEqual(plan_bump([]), ())

    def test_results_keep_input_order_and_index(self) -> None:
        plan = plan_bump(["fix: a", "feat: b"])
        self.assertEqual([item.index for item in plan], [0, 1])
        self.assertEqual([item.commit.bump for item in plan], ["patch", "minor"])

    def test_bodies_must_match_length(self) -> None:
        with self.assertRaises(SemverBumpError):
            plan_bump(["fix: a", "fix: b"], ["only one"])

    def test_bodies_none_entries_allowed(self) -> None:
        plan = plan_bump(["fix: a"], [None])
        self.assertEqual(plan[0].commit.bump, "patch")

    def test_bodies_apply_per_position(self) -> None:
        plan = plan_bump(["fix: a", "fix: b"], [None, "BREAKING CHANGE: x"])
        self.assertEqual([item.commit.bump for item in plan], ["patch", "major"])

    def test_bad_record_reports_its_index(self) -> None:
        with self.assertRaises(CommitTitleError) as ctx:
            plan_bump(["fix: a", "garbage"])
        self.assertIn("commit 1", str(ctx.exception))

    def test_list_holding_a_list_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            plan_bump([["fix: a"]])  # type: ignore[list-item]

    def test_list_holding_none_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            plan_bump(["fix: a", None])  # type: ignore[list-item]

    def test_commit_titles_none_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            plan_bump(None)  # type: ignore[arg-type]

    def test_commit_titles_plain_string_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            plan_bump("fix: a")  # type: ignore[arg-type]

    def test_commit_titles_set_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            plan_bump({"fix: a"})  # type: ignore[arg-type]

    def test_bodies_wrong_type_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            plan_bump(["fix: a"], "x")  # type: ignore[arg-type]

    def test_bump_levels_are_ordered(self) -> None:
        self.assertEqual(BUMP_LEVELS, ("none", "patch", "minor", "major"))


class TestNextVersion(unittest.TestCase):
    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), Version(1, 2, 4))

    def test_feat_bumps_minor_and_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat: a", "fix: b"]), Version(1, 3, 0))

    def test_breaking_bumps_major_and_resets(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat!: a", "feat: b"]), Version(2, 0, 0))

    def test_breaking_footer_bumps_major(self) -> None:
        self.assertEqual(
            next_version("1.2.3", ["fix: a"], bodies=["BREAKING CHANGE: gone"]),
            Version(2, 0, 0),
        )

    def test_order_of_titles_does_not_matter(self) -> None:
        titles = ["fix: a", "feat: b", "docs: c"]
        self.assertEqual(next_version("1.0.0", titles), next_version("1.0.0", titles[::-1]))

    def test_no_releasable_commits_returns_none(self) -> None:
        self.assertIsNone(next_version("1.0.0", ["docs: a", "chore: b"]))

    def test_empty_commit_list_returns_none(self) -> None:
        self.assertIsNone(next_version("1.0.0", []))

    def test_tuple_of_titles_accepted(self) -> None:
        self.assertEqual(next_version("1.0.0", ("fix: a",)), Version(1, 0, 1))

    def test_accepts_version_object(self) -> None:
        self.assertEqual(next_version(Version(0, 1, 0), ["feat: a"]), Version(0, 2, 0))

    def test_zero_major_breaking_bumps_to_one(self) -> None:
        self.assertEqual(next_version("0.9.9", ["fix!: a"]), Version(1, 0, 0))

    def test_large_numbers_bump_exactly(self) -> None:
        big = 10**20
        self.assertEqual(next_version(f"{big}.0.0", ["fix: a"]), Version(big, 0, 1))

    def test_invalid_current_rejected(self) -> None:
        with self.assertRaises(InvalidVersionError):
            next_version("1.0", ["fix: a"])

    def test_current_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            next_version(100, ["fix: a"])  # type: ignore[arg-type]

    def test_current_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            next_version(None, ["fix: a"])  # type: ignore[arg-type]

    def test_malformed_title_rejected(self) -> None:
        with self.assertRaises(CommitTitleError):
            next_version("1.0.0", ["fix: a", "not conventional"])

    def test_wrong_title_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", [b"fix: a"])  # type: ignore[list-item]

    def test_bodies_length_mismatch_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["fix: a"], bodies=[])

    def test_keyword_only_options(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["fix: a"], None)  # type: ignore[misc]


class TestPrereleaseHandling(unittest.TestCase):
    def test_new_channel_starts_at_one(self) -> None:
        self.assertEqual(
            next_version("1.2.3", ["feat: a"], prerelease="rc"), parse_version("1.3.0-rc.1")
        )

    def test_channel_counter_increments_on_same_core(self) -> None:
        self.assertEqual(
            next_version("1.3.0-rc.1", ["fix: a"], prerelease="rc"),
            parse_version("1.3.0-rc.2"),
        )

    def test_counter_resets_when_core_moves(self) -> None:
        self.assertEqual(
            next_version("1.3.0-rc.4", ["feat!: a"], prerelease="rc"),
            parse_version("2.0.0-rc.1"),
        )

    def test_counter_resets_on_different_channel(self) -> None:
        self.assertEqual(
            next_version("1.3.0-beta.4", ["fix: a"], prerelease="rc"),
            parse_version("1.3.0-rc.1"),
        )

    def test_counter_past_nine_is_numeric(self) -> None:
        self.assertEqual(
            next_version("1.0.0-rc.9", ["fix: a"], prerelease="rc"),
            parse_version("1.0.0-rc.10"),
        )

    def test_prerelease_without_releasable_commits_is_none(self) -> None:
        self.assertIsNone(next_version("1.0.0", ["docs: a"], prerelease="rc"))

    def test_invalid_channel_rejected(self) -> None:
        with self.assertRaises(InvalidVersionError):
            next_version("1.0.0", ["fix: a"], prerelease="rc.1")

    def test_channel_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["fix: a"], prerelease=1)  # type: ignore[arg-type]

    def test_empty_channel_rejected(self) -> None:
        with self.assertRaises(InvalidVersionError):
            next_version("1.0.0", ["fix: a"], prerelease="")

    def test_prerelease_current_patch_keeps_core(self) -> None:
        self.assertEqual(next_version("1.2.0-rc.1", ["fix: a"]), Version(1, 2, 0))

    def test_prerelease_current_minor_keeps_core_when_patch_zero(self) -> None:
        self.assertEqual(next_version("1.2.0-rc.1", ["feat: a"]), Version(1, 2, 0))

    def test_prerelease_current_minor_moves_when_patch_nonzero(self) -> None:
        self.assertEqual(next_version("1.2.3-rc.1", ["feat: a"]), Version(1, 3, 0))

    def test_prerelease_current_major_keeps_core_for_x0_0(self) -> None:
        self.assertEqual(next_version("2.0.0-rc.1", ["fix!: a"]), Version(2, 0, 0))

    def test_prerelease_current_major_moves_when_minor_nonzero(self) -> None:
        self.assertEqual(next_version("1.2.0-rc.1", ["fix!: a"]), Version(2, 0, 0))

    def test_prerelease_current_patch_with_nonzero_patch_drops_pre(self) -> None:
        self.assertEqual(next_version("1.2.3-rc.1", ["fix: a"]), Version(1, 2, 3))

    def test_result_is_greater_than_current_for_channel(self) -> None:
        current = parse_version("1.0.0-rc.1")
        result = next_version(current, ["fix: a"], prerelease="rc")
        self.assertIsNotNone(result)
        self.assertGreater(result, current)  # type: ignore[operator]


class TestCommitParsedDataclass(unittest.TestCase):
    def test_parsed_commit_is_frozen(self) -> None:
        commit = parse_commit_title("fix: a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            commit.bump = "major"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
