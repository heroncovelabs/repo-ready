import dataclasses
import unittest

from repo_ready.d29a_semver_bump_114 import (
    BumpResult,
    Commit,
    Version,
    analyze_commits,
    bump_version,
    next_version,
    parse_commit,
    parse_version,
)


class TestParseVersion(unittest.TestCase):
    def test_plain_version(self) -> None:
        self.assertEqual(parse_version("1.2.3"), Version(1, 2, 3))

    def test_leading_v_is_accepted(self) -> None:
        self.assertEqual(parse_version("v0.4.10"), Version(0, 4, 10))

    def test_prerelease_and_build(self) -> None:
        v = parse_version("1.0.0-rc.1+build.5")
        self.assertEqual(v, Version(1, 0, 0, ("rc", "1"), ("build", "5")))
        self.assertEqual(str(v), "1.0.0-rc.1+build.5")

    def test_str_roundtrip(self) -> None:
        self.assertEqual(str(parse_version("2.0.0")), "2.0.0")

    def test_large_components(self) -> None:
        big = 10**30
        self.assertEqual(parse_version(f"{big}.0.0").major, big)

    def test_leading_zero_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_version("01.2.3")

    def test_leading_zero_in_numeric_prerelease_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_version("1.0.0-rc.01")

    def test_incomplete_version_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_version("1.2")

    def test_whitespace_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_version(" 1.2.3")

    def test_trailing_newline_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_version("1.2.3\n")

    def test_empty_string_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_version("")

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_version(123)  # type: ignore[arg-type]

    def test_list_rejected_without_hashing_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_version(["1.2.3"])  # type: ignore[arg-type]

    def test_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_version(None)  # type: ignore[arg-type]


class TestVersionValidation(unittest.TestCase):
    def test_negative_component_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Version(-1, 0, 0)

    def test_bool_component_rejected(self) -> None:
        with self.assertRaises(TypeError):
            Version(True, 0, 0)  # type: ignore[arg-type]

    def test_float_component_rejected(self) -> None:
        with self.assertRaises(TypeError):
            Version(1.0, 0, 0)  # type: ignore[arg-type]

    def test_prerelease_must_be_tuple(self) -> None:
        with self.assertRaises(TypeError):
            Version(1, 0, 0, ["rc"])  # type: ignore[arg-type]

    def test_prerelease_identifier_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            Version(1, 0, 0, (["rc"],))  # type: ignore[arg-type]

    def test_build_must_be_tuple(self) -> None:
        with self.assertRaises(TypeError):
            Version(1, 0, 0, (), "b")  # type: ignore[arg-type]

    def test_identifier_with_trailing_newline_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Version(1, 0, 0, ("rc\n",))

    def test_invalid_identifier_characters_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Version(1, 0, 0, ("r c",))

    def test_core_property(self) -> None:
        self.assertEqual(Version(3, 2, 1, ("a",)).core, (3, 2, 1))

    def test_is_frozen(self) -> None:
        v = Version(1, 0, 0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            v.major = 2  # type: ignore[misc]


class TestCommitValidation(unittest.TestCase):
    def test_empty_title_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Commit("")

    def test_whitespace_title_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Commit("   ")

    def test_non_str_title_rejected(self) -> None:
        with self.assertRaises(TypeError):
            Commit(["feat: x"])  # type: ignore[arg-type]

    def test_non_str_body_rejected(self) -> None:
        with self.assertRaises(TypeError):
            Commit("feat: x", None)  # type: ignore[arg-type]

    def test_overlong_title_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Commit("feat: " + "x" * 10_001)


class TestParseCommit(unittest.TestCase):
    def test_feat_is_minor(self) -> None:
        p = parse_commit("feat: add thing")
        self.assertEqual((p.type, p.level, p.breaking), ("feat", "minor", False))
        self.assertEqual(p.description, "add thing")

    def test_fix_is_patch(self) -> None:
        self.assertEqual(parse_commit("fix: repair").level, "patch")

    def test_perf_is_patch(self) -> None:
        self.assertEqual(parse_commit("perf: faster").level, "patch")

    def test_docs_chore_have_no_release(self) -> None:
        for title in ("docs: readme", "chore: deps", "ci: pipeline", "refactor: x", "test: y"):
            with self.subTest(title=title):
                self.assertIsNone(parse_commit(title).level)

    def test_scope_is_captured(self) -> None:
        p = parse_commit("fix(parser): handle empty")
        self.assertEqual((p.scope, p.level), ("parser", "patch"))

    def test_empty_scope_is_allowed(self) -> None:
        self.assertEqual(parse_commit("feat(): x").scope, "")

    def test_type_is_case_insensitive(self) -> None:
        self.assertEqual(parse_commit("FEAT: x").level, "minor")

    def test_bang_marks_breaking_major(self) -> None:
        p = parse_commit("fix!: drop old api")
        self.assertEqual((p.breaking, p.level), (True, "major"))

    def test_bang_with_scope_is_breaking(self) -> None:
        self.assertEqual(parse_commit("feat(api)!: remove v1").level, "major")

    def test_breaking_footer_marks_major(self) -> None:
        c = Commit("docs: rewrite", "Details.\n\nBREAKING CHANGE: config moved")
        p = parse_commit(c)
        self.assertEqual((p.breaking, p.level), (True, "major"))

    def test_breaking_hyphen_footer_marks_major(self) -> None:
        c = Commit("chore: x", "BREAKING-CHANGE: removed flag")
        self.assertEqual(parse_commit(c).level, "major")

    def test_breaking_footer_not_at_line_start_ignored(self) -> None:
        c = Commit("chore: x", "note BREAKING CHANGE: nope")
        self.assertIsNone(parse_commit(c).level)

    def test_non_conventional_title_is_ignored(self) -> None:
        p = parse_commit("Update stuff")
        self.assertEqual((p.type, p.level), ("", None))

    def test_missing_space_after_colon_is_ignored(self) -> None:
        self.assertIsNone(parse_commit("feat:x").level)

    def test_title_with_embedded_newline_is_ignored(self) -> None:
        self.assertIsNone(parse_commit("fix: a\nfeat: b").level)

    def test_empty_description_is_ignored(self) -> None:
        self.assertIsNone(parse_commit("feat: ").level)

    def test_title_whitespace_is_stripped(self) -> None:
        self.assertEqual(parse_commit("  fix: x  ").level, "patch")

    def test_bare_str_accepted(self) -> None:
        self.assertEqual(parse_commit("feat: y").level, "minor")

    def test_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(42)  # type: ignore[arg-type]

    def test_tuple_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(("feat: x",))  # type: ignore[arg-type]


class TestAnalyzeCommits(unittest.TestCase):
    def test_empty_input_gives_no_release(self) -> None:
        self.assertEqual(analyze_commits([]), BumpResult(None, 0, 0, 0, 0))

    def test_highest_level_wins(self) -> None:
        r = analyze_commits(["fix: a", "feat: b", "fix: c"])
        self.assertEqual((r.level, r.minor_count, r.patch_count), ("minor", 1, 2))

    def test_breaking_dominates(self) -> None:
        self.assertEqual(analyze_commits(["feat: a", "fix!: b"]).level, "major")

    def test_ignored_counted(self) -> None:
        r = analyze_commits(["docs: a", "random", "fix: b"])
        self.assertEqual((r.level, r.ignored_count), ("patch", 2))

    def test_order_does_not_change_result(self) -> None:
        a = analyze_commits(["fix: a", "feat: b", "docs: c"])
        b = analyze_commits(["docs: c", "feat: b", "fix: a"])
        self.assertEqual(a, b)

    def test_mixed_commit_objects_and_strings(self) -> None:
        r = analyze_commits([Commit("feat: a"), "fix: b"])
        self.assertEqual(r.level, "minor")

    def test_generator_accepted(self) -> None:
        self.assertEqual(analyze_commits(t for t in ["fix: a"]).level, "patch")

    def test_single_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            analyze_commits("feat: a")  # type: ignore[arg-type]

    def test_non_iterable_rejected(self) -> None:
        with self.assertRaises(TypeError):
            analyze_commits(5)  # type: ignore[arg-type]

    def test_bad_item_rejected(self) -> None:
        with self.assertRaises(TypeError):
            analyze_commits(["feat: a", None])  # type: ignore[list-item]

    def test_list_item_rejected_without_hashing_error(self) -> None:
        with self.assertRaises(TypeError):
            analyze_commits([["feat: a"]])  # type: ignore[list-item]


class TestBumpVersion(unittest.TestCase):
    def test_major_resets_minor_and_patch(self) -> None:
        self.assertEqual(bump_version("1.2.3", "major"), Version(2, 0, 0))

    def test_minor_resets_patch(self) -> None:
        self.assertEqual(bump_version("1.2.3", "minor"), Version(1, 3, 0))

    def test_patch_increments(self) -> None:
        self.assertEqual(bump_version("1.2.3", "patch"), Version(1, 2, 4))

    def test_zero_major_breaking_goes_to_one(self) -> None:
        self.assertEqual(bump_version("0.4.2", "major"), Version(1, 0, 0))

    def test_boundary_large_patch(self) -> None:
        big = 10**20
        self.assertEqual(bump_version(Version(0, 0, big), "patch").patch, big + 1)

    def test_none_level_keeps_version(self) -> None:
        self.assertEqual(bump_version("1.2.3", None), Version(1, 2, 3))

    def test_build_metadata_preserved(self) -> None:
        self.assertEqual(str(bump_version("1.2.3+meta", "patch")), "1.2.4+meta")

    def test_invalid_level_rejected(self) -> None:
        with self.assertRaises(ValueError):
            bump_version("1.0.0", "huge")

    def test_level_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            bump_version("1.0.0", 1)  # type: ignore[arg-type]

    def test_current_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            bump_version(("1", "0", "0"), "patch")  # type: ignore[arg-type]

    def test_invalid_current_string_rejected(self) -> None:
        with self.assertRaises(ValueError):
            bump_version("x", "patch")

    def test_prerelease_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            bump_version("1.0.0", "patch", prerelease=["rc"])  # type: ignore[arg-type]

    def test_prerelease_numeric_identifier_rejected(self) -> None:
        with self.assertRaises(ValueError):
            bump_version("1.0.0", "patch", prerelease="1")

    def test_prerelease_invalid_characters_rejected(self) -> None:
        with self.assertRaises(ValueError):
            bump_version("1.0.0", "patch", prerelease="r c")

    def test_prerelease_trailing_newline_rejected(self) -> None:
        with self.assertRaises(ValueError):
            bump_version("1.0.0", "patch", prerelease="rc\n")

    def test_prerelease_empty_rejected(self) -> None:
        with self.assertRaises(ValueError):
            bump_version("1.0.0", "patch", prerelease="")


class TestPrereleaseBehavior(unittest.TestCase):
    def test_new_prerelease_on_bump(self) -> None:
        self.assertEqual(str(bump_version("1.2.3", "minor", "rc")), "1.3.0-rc.0")

    def test_prerelease_without_releasable_change_keeps_version(self) -> None:
        self.assertEqual(str(bump_version("1.2.3", None, "rc")), "1.2.3")

    def test_same_identifier_increments_counter(self) -> None:
        self.assertEqual(str(bump_version("1.3.0-rc.1", None, "rc")), "1.3.0-rc.2")

    def test_same_identifier_same_core_with_level_increments(self) -> None:
        self.assertEqual(str(bump_version("1.3.0-rc.1", "minor", "rc")), "1.3.0-rc.2")

    def test_different_identifier_restarts_counter(self) -> None:
        self.assertEqual(str(bump_version("1.3.0-rc.4", None, "beta")), "1.3.0-beta.0")

    def test_prerelease_without_counter_same_identifier(self) -> None:
        self.assertEqual(str(bump_version("1.0.0-alpha", None, "alpha")), "1.0.0-alpha.1")

    def test_graduate_prerelease_to_release(self) -> None:
        self.assertEqual(str(bump_version("1.3.0-rc.2", None)), "1.3.0")

    def test_graduate_prerelease_with_patch_level(self) -> None:
        # 1.3.0 already implies a minor release; patch does not go beyond it.
        self.assertEqual(str(bump_version("1.3.0-rc.2", "patch")), "1.3.0")

    def test_graduate_prerelease_with_minor_level(self) -> None:
        self.assertEqual(str(bump_version("1.3.0-rc.2", "minor")), "1.3.0")

    def test_prerelease_with_higher_level_bumps_core(self) -> None:
        # 1.3.0-rc.2 implies minor; a breaking change must go to 2.0.0.
        self.assertEqual(str(bump_version("1.3.0-rc.2", "major")), "2.0.0")

    def test_prerelease_patch_graduates_to_patch_core(self) -> None:
        self.assertEqual(str(bump_version("1.2.4-rc.1", None)), "1.2.4")

    def test_prerelease_patch_with_minor_level_bumps(self) -> None:
        self.assertEqual(str(bump_version("1.2.4-rc.1", "minor")), "1.3.0")

    def test_graduate_with_new_prerelease_identifier(self) -> None:
        self.assertEqual(str(bump_version("2.0.0-rc.1", None, "beta")), "2.0.0-beta.0")

    def test_release_from_prerelease_differs_from_prerelease(self) -> None:
        self.assertNotEqual(bump_version("1.0.0-rc.1", None), parse_version("1.0.0-rc.1"))


class TestNextVersion(unittest.TestCase):
    def test_feature_and_fix(self) -> None:
        self.assertEqual(str(next_version("1.4.2", ["fix: a", "feat: b"])), "1.5.0")

    def test_breaking_footer_major(self) -> None:
        commits = [Commit("feat(core): new engine", "BREAKING CHANGE: api moved")]
        self.assertEqual(str(next_version("1.4.2", commits)), "2.0.0")

    def test_no_releasable_commits_unchanged(self) -> None:
        self.assertEqual(str(next_version("1.4.2", ["docs: a", "chore: b"])), "1.4.2")

    def test_empty_commit_list_unchanged(self) -> None:
        self.assertEqual(str(next_version("0.1.0", [])), "0.1.0")

    def test_prerelease_flow_end_to_end(self) -> None:
        v = next_version("1.0.0", ["feat: a"], prerelease="rc")
        self.assertEqual(str(v), "1.1.0-rc.0")
        v = next_version(v, ["fix: b"], prerelease="rc")
        self.assertEqual(str(v), "1.1.0-rc.1")
        self.assertEqual(str(next_version(v, [])), "1.1.0")

    def test_accepts_version_object(self) -> None:
        self.assertEqual(str(next_version(Version(0, 9, 0), ["fix!: x"])), "1.0.0")

    def test_invalid_commit_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", [1])  # type: ignore[list-item]

    def test_invalid_current_rejected(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.0", ["fix: a"])

    def test_invalid_prerelease_rejected(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.0.0", ["fix: a"], prerelease="rc 1")

    def test_result_is_deterministic(self) -> None:
        commits = ["fix: a", "feat: b", "docs: c"]
        self.assertEqual(next_version("1.0.0", commits), next_version("1.0.0", list(reversed(commits))))


if __name__ == "__main__":
    unittest.main()
