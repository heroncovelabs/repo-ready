import dataclasses
import unittest

from repo_ready.d30a_semver_bump_034 import (
    BumpLevel,
    BumpResult,
    ConventionalCommit,
    InvalidCommitTitleError,
    InvalidVersionError,
    SemverBumpError,
    Version,
    determine_bump,
    next_version,
    parse_commit_title,
    parse_version,
)

BIG = 10**30


class TestParseVersion(unittest.TestCase):
    def test_plain_version(self) -> None:
        self.assertEqual(parse_version("1.2.3"), Version(1, 2, 3))

    def test_zero_version(self) -> None:
        self.assertEqual(parse_version("0.0.0").core, (0, 0, 0))

    def test_prerelease_and_build_are_split(self) -> None:
        version = parse_version("1.0.0-rc.1.x-y+build.5")
        self.assertEqual(version.prerelease, ("rc", "1", "x-y"))
        self.assertEqual(version.build, ("build", "5"))

    def test_round_trip_string(self) -> None:
        self.assertEqual(str(parse_version("2.0.0-alpha.1+meta")), "2.0.0-alpha.1+meta")

    def test_large_components_are_exact(self) -> None:
        self.assertEqual(parse_version(f"{BIG}.0.0").major, BIG)

    def test_rejects_leading_v(self) -> None:
        with self.assertRaises(InvalidVersionError):
            parse_version("v1.2.3")

    def test_rejects_leading_zero(self) -> None:
        with self.assertRaises(InvalidVersionError):
            parse_version("01.2.3")

    def test_rejects_leading_zero_prerelease_number(self) -> None:
        with self.assertRaises(InvalidVersionError):
            parse_version("1.0.0-01")

    def test_rejects_missing_component(self) -> None:
        with self.assertRaises(InvalidVersionError):
            parse_version("1.2")

    def test_rejects_trailing_newline(self) -> None:
        with self.assertRaises(InvalidVersionError):
            parse_version("1.2.3\n")

    def test_rejects_empty_string(self) -> None:
        with self.assertRaises(InvalidVersionError):
            parse_version("")

    def test_rejects_wrong_type(self) -> None:
        for bad in (None, 1, b"1.2.3", ["1.2.3"], ("1", 2, 3)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_version(bad)  # type: ignore[arg-type]

    def test_error_is_semver_bump_error(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("nope")


class TestParseCommitTitle(unittest.TestCase):
    def test_plain_type(self) -> None:
        commit = parse_commit_title("fix: handle empty input")
        self.assertEqual(commit.type, "fix")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.description, "handle empty input")
        self.assertFalse(commit.breaking)

    def test_scope(self) -> None:
        commit = parse_commit_title("feat(api parser): add flag")
        self.assertEqual(commit.scope, "api parser")

    def test_bang_without_scope_is_breaking(self) -> None:
        self.assertTrue(parse_commit_title("refactor!: rename").breaking)

    def test_bang_with_scope_is_breaking(self) -> None:
        self.assertTrue(parse_commit_title("fix(core)!: drop older api").breaking)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit_title("FEAT: loud").type, "feat")

    def test_hyphenated_type(self) -> None:
        self.assertEqual(parse_commit_title("build-tools: bump").type, "build-tools")

    def test_title_is_kept(self) -> None:
        self.assertEqual(parse_commit_title("docs: x").title, "docs: x")

    def test_rejects_missing_colon(self) -> None:
        with self.assertRaises(InvalidCommitTitleError):
            parse_commit_title("fix handle input")

    def test_rejects_empty_description(self) -> None:
        with self.assertRaises(InvalidCommitTitleError):
            parse_commit_title("fix: ")

    def test_rejects_blank_description(self) -> None:
        with self.assertRaises(InvalidCommitTitleError):
            parse_commit_title("fix:    ")

    def test_rejects_empty_scope(self) -> None:
        with self.assertRaises(InvalidCommitTitleError):
            parse_commit_title("fix(): x")

    def test_rejects_blank_scope(self) -> None:
        with self.assertRaises(InvalidCommitTitleError):
            parse_commit_title("fix( ): x")

    def test_rejects_empty_string(self) -> None:
        with self.assertRaises(InvalidCommitTitleError):
            parse_commit_title("")

    def test_rejects_newline(self) -> None:
        with self.assertRaises(InvalidCommitTitleError):
            parse_commit_title("fix: one\nfeat: two")

    def test_rejects_nul_character(self) -> None:
        with self.assertRaises(InvalidCommitTitleError):
            parse_commit_title("fix: a\x00b")

    def test_rejects_type_starting_with_digit(self) -> None:
        with self.assertRaises(InvalidCommitTitleError):
            parse_commit_title("1fix: x")

    def test_rejects_wrong_type(self) -> None:
        for bad in (None, 5, b"fix: x", ["fix: x"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_commit_title(bad)  # type: ignore[arg-type]


class TestCommitLevel(unittest.TestCase):
    def test_feat_is_minor(self) -> None:
        self.assertIs(parse_commit_title("feat: x").level, BumpLevel.MINOR)

    def test_fix_is_patch(self) -> None:
        self.assertIs(parse_commit_title("fix: x").level, BumpLevel.PATCH)

    def test_perf_is_patch(self) -> None:
        self.assertIs(parse_commit_title("perf: x").level, BumpLevel.PATCH)

    def test_docs_is_none(self) -> None:
        self.assertIs(parse_commit_title("docs: x").level, BumpLevel.NONE)

    def test_breaking_docs_is_major(self) -> None:
        self.assertIs(parse_commit_title("docs!: x").level, BumpLevel.MAJOR)


class TestDetermineBump(unittest.TestCase):
    def test_empty_is_none(self) -> None:
        self.assertIs(determine_bump([]), BumpLevel.NONE)

    def test_highest_level_wins(self) -> None:
        commits = [parse_commit_title(t) for t in ("fix: a", "feat: b", "docs: c")]
        self.assertIs(determine_bump(commits), BumpLevel.MINOR)

    def test_breaking_beats_feat(self) -> None:
        commits = [parse_commit_title(t) for t in ("feat: a", "chore!: b")]
        self.assertIs(determine_bump(commits), BumpLevel.MAJOR)

    def test_order_independent(self) -> None:
        commits = [parse_commit_title(t) for t in ("chore!: b", "fix: a")]
        self.assertIs(determine_bump(commits), determine_bump(list(reversed(commits))))

    def test_level_ranks_are_ordered(self) -> None:
        ranks = [BumpLevel.NONE.rank, BumpLevel.PATCH.rank, BumpLevel.MINOR.rank, BumpLevel.MAJOR.rank]
        self.assertEqual(ranks, sorted(ranks))
        self.assertEqual(len(set(ranks)), 4)

    def test_tuple_input_accepted(self) -> None:
        self.assertIs(determine_bump((parse_commit_title("fix: a"),)), BumpLevel.PATCH)

    def test_rejects_string_input(self) -> None:
        with self.assertRaises(TypeError):
            determine_bump("feat: a")  # type: ignore[arg-type]

    def test_rejects_none(self) -> None:
        with self.assertRaises(TypeError):
            determine_bump(None)  # type: ignore[arg-type]

    def test_rejects_raw_string_items(self) -> None:
        with self.assertRaises(TypeError):
            determine_bump(["feat: a"])  # type: ignore[list-item]

    def test_rejects_nested_list_item(self) -> None:
        with self.assertRaises(TypeError):
            determine_bump([["feat: a"]])  # type: ignore[list-item]

    def test_rejects_none_item(self) -> None:
        with self.assertRaises(TypeError):
            determine_bump([None])  # type: ignore[list-item]


class TestNextVersionBasics(unittest.TestCase):
    def test_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]).next_version, "1.2.4")

    def test_minor_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat: a", "fix: b"]).next_version, "1.3.0")

    def test_major_resets_minor_and_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat!: a"]).next_version, "2.0.0")

    def test_breaking_zero_major(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: a"]).next_version, "1.0.0")

    def test_feat_on_zero_major(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: a"]).next_version, "0.5.0")

    def test_result_fields(self) -> None:
        result = next_version("1.2.3", ["fix(x): a", "docs: b"])
        self.assertIsInstance(result, BumpResult)
        self.assertEqual(result.current, "1.2.3")
        self.assertEqual(result.next_version, "1.2.4")
        self.assertIs(result.level, BumpLevel.PATCH)
        self.assertEqual([c.type for c in result.commits], ["fix", "docs"])
        self.assertEqual(result.ignored, ())

    def test_result_is_frozen(self) -> None:
        result = next_version("1.0.0", [])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.next_version = "x"  # type: ignore[misc]

    def test_commits_are_conventional_commit_objects(self) -> None:
        result = next_version("1.0.0", ["feat: a"])
        self.assertIsInstance(result.commits[0], ConventionalCommit)


class TestEmptyAndNoopInputs(unittest.TestCase):
    def test_empty_list_is_no_bump(self) -> None:
        result = next_version("1.2.3", [])
        self.assertIs(result.level, BumpLevel.NONE)
        self.assertEqual(result.next_version, "1.2.3")
        self.assertEqual(result.commits, ())

    def test_empty_tuple_is_no_bump(self) -> None:
        self.assertEqual(next_version("1.2.3", ()).next_version, "1.2.3")

    def test_only_non_releasing_types(self) -> None:
        result = next_version("1.2.3", ["docs: a", "chore: b", "ci: c"])
        self.assertIs(result.level, BumpLevel.NONE)
        self.assertEqual(result.next_version, "1.2.3")
        self.assertEqual(len(result.commits), 3)

    def test_no_bump_drops_build_metadata(self) -> None:
        self.assertEqual(next_version("1.2.3+meta", []).next_version, "1.2.3")

    def test_no_bump_keeps_prerelease(self) -> None:
        self.assertEqual(next_version("1.2.3-rc.1", ["docs: a"]).next_version, "1.2.3-rc.1")

    def test_no_bump_with_prerelease_tag_adds_nothing(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs: a"], prerelease="rc").next_version, "1.2.3")


class TestBoundaryValues(unittest.TestCase):
    def test_zero_patch_bump(self) -> None:
        self.assertEqual(next_version("0.0.0", ["fix: a"]).next_version, "0.0.1")

    def test_patch_carry_does_not_wrap(self) -> None:
        self.assertEqual(next_version("1.2.9", ["fix: a"]).next_version, "1.2.10")

    def test_minor_nine_to_ten(self) -> None:
        self.assertEqual(next_version("1.9.4", ["feat: a"]).next_version, "1.10.0")

    def test_huge_major_is_exact(self) -> None:
        self.assertEqual(next_version(f"{BIG}.1.1", ["feat!: a"]).next_version, f"{BIG + 1}.0.0")

    def test_huge_patch_is_exact(self) -> None:
        self.assertEqual(next_version(f"1.1.{BIG}", ["fix: a"]).next_version, f"1.1.{BIG + 1}")

    def test_many_titles(self) -> None:
        titles = ["fix: a"] * 2000 + ["feat: b"]
        self.assertEqual(next_version("1.0.0", titles).next_version, "1.1.0")

    def test_huge_component_rejected_cleanly(self) -> None:
        with self.assertRaises(InvalidVersionError):
            parse_version("1" * 5000 + ".0.0")

    def test_huge_component_in_next_version_is_semver_error(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1." + "1" * 5000 + ".0", ["fix: a"])


class TestPrerelease(unittest.TestCase):
    def test_prerelease_fix_on_same_core_finalizes(self) -> None:
        self.assertEqual(next_version("1.0.1-rc.1", ["fix: a"]).next_version, "1.0.1")

    def test_patch_on_zero_patch_prerelease_finalizes(self) -> None:
        self.assertEqual(next_version("1.0.0-rc.1", ["fix: a"]).next_version, "1.0.0")

    def test_minor_on_zero_patch_prerelease_finalizes(self) -> None:
        self.assertEqual(next_version("1.1.0-beta.2", ["feat: a"]).next_version, "1.1.0")

    def test_minor_on_nonzero_patch_prerelease_bumps_minor(self) -> None:
        self.assertEqual(next_version("1.0.1-rc.1", ["feat: a"]).next_version, "1.1.0")

    def test_major_on_zero_prerelease_finalizes(self) -> None:
        self.assertEqual(next_version("2.0.0-rc.1", ["feat!: a"]).next_version, "2.0.0")

    def test_major_on_nonzero_minor_prerelease_bumps_major(self) -> None:
        self.assertEqual(next_version("2.1.0-rc.1", ["feat!: a"]).next_version, "3.0.0")

    def test_prerelease_is_dropped_when_bumping_further(self) -> None:
        self.assertEqual(next_version("1.2.0-rc.1", ["fix: a"]).next_version, "1.2.0")

    def test_final_release_bumps_normally(self) -> None:
        self.assertEqual(next_version("1.2.0", ["fix: a"]).next_version, "1.2.1")

    def test_prerelease_tag_starts_at_one(self) -> None:
        self.assertEqual(next_version("1.2.0", ["feat: a"], prerelease="rc").next_version, "1.3.0-rc.1")

    def test_prerelease_tag_increments_same_core(self) -> None:
        self.assertEqual(next_version("1.3.0-rc.1", ["feat: a"], prerelease="rc").next_version, "1.3.0-rc.2")

    def test_prerelease_tag_increment_on_fix_same_core(self) -> None:
        self.assertEqual(next_version("1.0.0-rc.4", ["fix: a"], prerelease="rc").next_version, "1.0.0-rc.5")

    def test_prerelease_tag_resets_on_new_core(self) -> None:
        self.assertEqual(next_version("1.3.0-rc.7", ["feat!: a"], prerelease="rc").next_version, "2.0.0-rc.1")

    def test_prerelease_tag_resets_on_different_tag(self) -> None:
        self.assertEqual(next_version("1.3.0-beta.3", ["feat: a"], prerelease="rc").next_version, "1.3.0-rc.1")

    def test_prerelease_tag_different_tag_nonzero_patch_bumps_core(self) -> None:
        self.assertEqual(next_version("1.3.1-beta.3", ["feat: a"], prerelease="rc").next_version, "1.4.0-rc.1")

    def test_prerelease_tag_ignores_non_numeric_suffix(self) -> None:
        self.assertEqual(next_version("1.3.0-rc.beta", ["feat: a"], prerelease="rc").next_version, "1.3.0-rc.1")

    def test_prerelease_tag_on_final_release_bumps_core(self) -> None:
        self.assertEqual(next_version("1.0.0", ["fix: a"], prerelease="rc").next_version, "1.0.1-rc.1")

    def test_prerelease_tag_on_zero_patch_prerelease_increments_tag(self) -> None:
        self.assertEqual(next_version("1.0.0-rc.1", ["fix: a"], prerelease="rc").next_version, "1.0.0-rc.2")

    def test_prerelease_tag_numeric_identifier(self) -> None:
        self.assertEqual(next_version("1.0.0", ["fix: a"], prerelease="0").next_version, "1.0.1-0.1")

    def test_prerelease_tag_rejects_leading_zero(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["fix: a"], prerelease="01")

    def test_prerelease_tag_rejects_empty(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["fix: a"], prerelease="")

    def test_prerelease_tag_rejects_dot(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["fix: a"], prerelease="rc.1")

    def test_prerelease_tag_rejects_space(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["fix: a"], prerelease="r c")

    def test_prerelease_tag_rejects_wrong_type(self) -> None:
        for bad in (1, b"rc", ["rc"], True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                next_version("1.0.0", ["fix: a"], prerelease=bad)  # type: ignore[arg-type]


class TestBuildMetadata(unittest.TestCase):
    def test_build_metadata_dropped_on_bump(self) -> None:
        self.assertEqual(next_version("1.2.3+ci.9", ["fix: a"]).next_version, "1.2.4")

    def test_build_metadata_does_not_affect_bump(self) -> None:
        self.assertEqual(next_version("1.2.3+ci.9", ["feat: a"]).next_version, "1.3.0")

    def test_build_metadata_dropped_on_prerelease_finalize(self) -> None:
        self.assertEqual(next_version("1.0.0-rc.1+b", ["fix: a"]).next_version, "1.0.0")


class TestMalformedRecords(unittest.TestCase):
    def test_strict_default_raises_on_malformed(self) -> None:
        with self.assertRaises(InvalidCommitTitleError):
            next_version("1.0.0", ["fix: a", "not a commit"])

    def test_strict_true_raises_on_malformed(self) -> None:
        with self.assertRaises(InvalidCommitTitleError):
            next_version("1.0.0", ["bogus"], strict=True)

    def test_non_strict_skips_and_reports(self) -> None:
        result = next_version("1.0.0", ["fix: a", "not a commit", "feat: b"], strict=False)
        self.assertEqual(result.next_version, "1.1.0")
        self.assertEqual(result.ignored, ("not a commit",))
        self.assertEqual([c.title for c in result.commits], ["fix: a", "feat: b"])

    def test_non_strict_keeps_input_order_of_ignored(self) -> None:
        result = next_version("1.0.0", ["z", "fix: a", "a", ""], strict=False)
        self.assertEqual(result.ignored, ("z", "a", ""))

    def test_non_strict_all_malformed_is_no_bump(self) -> None:
        result = next_version("1.0.0", ["x", "y"], strict=False)
        self.assertIs(result.level, BumpLevel.NONE)
        self.assertEqual(result.next_version, "1.0.0")
        self.assertEqual(result.ignored, ("x", "y"))

    def test_non_strict_does_not_hide_wrong_item_type(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["fix: a", None], strict=False)  # type: ignore[list-item]

    def test_rejects_non_bool_strict(self) -> None:
        for bad in (0, 1, None, "yes"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                next_version("1.0.0", [], strict=bad)  # type: ignore[arg-type]

    def test_error_in_title_is_semver_bump_error(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["bogus"])


class TestWrongArgumentTypes(unittest.TestCase):
    def test_current_must_be_str(self) -> None:
        for bad in (None, 1, b"1.0.0", ["1.0.0"], (1, 0, 0)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                next_version(bad, [])  # type: ignore[arg-type]

    def test_titles_must_not_be_none(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", None)  # type: ignore[arg-type]

    def test_titles_must_not_be_plain_string(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", "fix: a")  # type: ignore[arg-type]

    def test_titles_must_not_be_bytes(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", b"fix: a")  # type: ignore[arg-type]

    def test_titles_must_not_be_set(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", {"fix: a"})  # type: ignore[arg-type]

    def test_titles_must_not_be_dict(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", {"fix: a": 1})  # type: ignore[arg-type]

    def test_title_items_must_be_str(self) -> None:
        for bad in (None, 1, ["fix: a"], ("fix: a",), b"fix: a"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                next_version("1.0.0", [bad])  # type: ignore[list-item]

    def test_nested_list_item_is_type_error_not_unhashable(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", [["fix: a"]])  # type: ignore[list-item]

    def test_str_subclass_title_rejected(self) -> None:
        class Title(str):
            pass

        with self.assertRaises(TypeError):
            next_version("1.0.0", [Title("fix: a")])  # type: ignore[list-item]


class TestDeterminism(unittest.TestCase):
    def test_repeated_calls_equal(self) -> None:
        titles = ["fix: a", "feat(x): b", "docs: c"]
        self.assertEqual(next_version("1.2.3", titles), next_version("1.2.3", titles))

    def test_commit_order_preserved(self) -> None:
        titles = ["docs: c", "fix: a", "feat: b"]
        result = next_version("1.0.0", titles)
        self.assertEqual([c.title for c in result.commits], titles)

    def test_input_list_not_mutated(self) -> None:
        titles = ["fix: a", "bogus"]
        next_version("1.0.0", titles, strict=False)
        self.assertEqual(titles, ["fix: a", "bogus"])

    def test_version_is_hashable_and_comparable(self) -> None:
        self.assertEqual(parse_version("1.0.0+a"), parse_version("1.0.0+a"))
        self.assertEqual(len({parse_version("1.0.0"), parse_version("1.0.0")}), 1)


if __name__ == "__main__":
    unittest.main()
