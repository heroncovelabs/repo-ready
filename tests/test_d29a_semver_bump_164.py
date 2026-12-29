import dataclasses
import unittest

from repo_ready.d29a_semver_bump_164 import (
    BumpLevel,
    Commit,
    ParsedCommit,
    SemverBumpError,
    Version,
    bump_level,
    next_version,
    parse_commit,
    parse_version,
)


class TestParseVersion(unittest.TestCase):
    def test_parses_core_version(self) -> None:
        self.assertEqual(parse_version("1.2.3"), Version(1, 2, 3, ()))

    def test_parses_prerelease_identifiers(self) -> None:
        self.assertEqual(parse_version("1.0.0-rc.1.beta-2").prerelease, ("rc", "1", "beta-2"))

    def test_drops_build_metadata(self) -> None:
        self.assertEqual(parse_version("1.2.3+build.5"), Version(1, 2, 3))

    def test_accepts_zero_components(self) -> None:
        self.assertEqual(str(parse_version("0.0.0")), "0.0.0")

    def test_accepts_very_large_components(self) -> None:
        big = 10**30
        self.assertEqual(parse_version(f"{big}.0.1").major, big)

    def test_rejects_leading_zero(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("01.2.3")

    def test_rejects_leading_zero_in_numeric_prerelease(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("1.2.3-01")

    def test_rejects_v_prefix(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("v1.2.3")

    def test_rejects_missing_component(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("1.2")

    def test_rejects_empty_string(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("")

    def test_rejects_trailing_newline(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("1.2.3\n")

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_version(123)  # type: ignore[arg-type]

    def test_rejects_none(self) -> None:
        with self.assertRaises(TypeError):
            parse_version(None)  # type: ignore[arg-type]


class TestVersionValidation(unittest.TestCase):
    def test_rejects_negative_component(self) -> None:
        with self.assertRaises(SemverBumpError):
            Version(-1, 0, 0)

    def test_rejects_bool_component(self) -> None:
        with self.assertRaises(TypeError):
            Version(True, 0, 0)  # type: ignore[arg-type]

    def test_rejects_float_component(self) -> None:
        with self.assertRaises(TypeError):
            Version(1.0, 0, 0)  # type: ignore[arg-type]

    def test_rejects_list_prerelease(self) -> None:
        with self.assertRaises(TypeError):
            Version(1, 0, 0, ["rc"])  # type: ignore[arg-type]

    def test_rejects_non_string_identifier(self) -> None:
        with self.assertRaises(TypeError):
            Version(1, 0, 0, (1,))  # type: ignore[arg-type]

    def test_rejects_invalid_identifier(self) -> None:
        with self.assertRaises(SemverBumpError):
            Version(1, 0, 0, ("rc.1",))

    def test_rejects_leading_zero_identifier(self) -> None:
        with self.assertRaises(SemverBumpError):
            Version(1, 0, 0, ("01",))

    def test_is_immutable(self) -> None:
        version = Version(1, 0, 0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            version.major = 2  # type: ignore[misc]

    def test_str_round_trip(self) -> None:
        for text in ("0.0.1", "1.2.3", "2.0.0-rc.1", "1.0.0-alpha.beta.9"):
            self.assertEqual(str(parse_version(text)), text)


class TestVersionOrdering(unittest.TestCase):
    def test_spec_example_order(self) -> None:
        # Example ordering from the SemVer 2.0.0 specification, section 11.
        ordered = [
            "1.0.0-alpha",
            "1.0.0-alpha.1",
            "1.0.0-alpha.beta",
            "1.0.0-beta",
            "1.0.0-beta.2",
            "1.0.0-beta.11",
            "1.0.0-rc.1",
            "1.0.0",
            "2.0.0",
            "2.1.0",
            "2.1.1",
        ]
        versions = [parse_version(text) for text in ordered]
        self.assertEqual(sorted(reversed(versions)), versions)

    def test_numeric_identifiers_compare_as_integers(self) -> None:
        self.assertLess(parse_version("1.0.0-2"), parse_version("1.0.0-10"))

    def test_numeric_identifier_lower_than_alphanumeric(self) -> None:
        self.assertLess(parse_version("1.0.0-9"), parse_version("1.0.0-alpha"))

    def test_final_release_greater_than_prerelease(self) -> None:
        self.assertGreater(parse_version("1.0.0"), parse_version("1.0.0-rc.9"))

    def test_major_dominates_prerelease(self) -> None:
        self.assertLess(parse_version("1.9.9"), parse_version("2.0.0-alpha"))

    def test_comparison_with_non_version_is_not_supported(self) -> None:
        with self.assertRaises(TypeError):
            _ = Version(1, 0, 0) < "1.0.0"  # type: ignore[operator]


class TestCommitParsing(unittest.TestCase):
    def test_feat_is_minor(self) -> None:
        parsed = parse_commit("feat: add exporter")
        self.assertEqual(parsed.level, BumpLevel.MINOR)
        self.assertEqual(parsed.type, "feat")
        self.assertIsNone(parsed.scope)
        self.assertEqual(parsed.description, "add exporter")
        self.assertFalse(parsed.breaking)

    def test_fix_and_perf_are_patch(self) -> None:
        self.assertEqual(parse_commit("fix: handle nulls").level, BumpLevel.PATCH)
        self.assertEqual(parse_commit("perf: cache lookups").level, BumpLevel.PATCH)

    def test_other_types_do_not_release(self) -> None:
        for title in ("docs: readme", "chore: bump tooling", "ci: cache", "wip: scratch"):
            with self.subTest(title=title):
                self.assertEqual(parse_commit(title).level, BumpLevel.NONE)

    def test_scope_is_captured(self) -> None:
        parsed = parse_commit("fix(api/auth): reject expired tokens")
        self.assertEqual(parsed.scope, "api/auth")
        self.assertEqual(parsed.level, BumpLevel.PATCH)

    def test_type_is_lowercased(self) -> None:
        self.assertEqual(parse_commit("FEAT: loud").type, "feat")

    def test_bang_marks_breaking_change(self) -> None:
        parsed = parse_commit("chore(deps)!: drop python 3.8")
        self.assertTrue(parsed.breaking)
        self.assertEqual(parsed.level, BumpLevel.MAJOR)

    def test_breaking_change_footer_colon_space(self) -> None:
        parsed = parse_commit("fix: rename flag\n\nBREAKING CHANGE: --old is gone")
        self.assertTrue(parsed.breaking)
        self.assertEqual(parsed.level, BumpLevel.MAJOR)

    def test_breaking_change_footer_hyphen(self) -> None:
        parsed = parse_commit(Commit("docs: x", "BREAKING-CHANGE: removed page"))
        self.assertEqual(parsed.level, BumpLevel.MAJOR)

    def test_breaking_footer_must_start_a_line(self) -> None:
        parsed = parse_commit(Commit("fix: x", "see BREAKING CHANGE: nothing here"))
        self.assertEqual(parsed.level, BumpLevel.PATCH)

    def test_str_body_split_at_first_newline(self) -> None:
        parsed = parse_commit("feat: a\n\nBREAKING CHANGE: b")
        self.assertEqual(parsed.description, "a")
        self.assertTrue(parsed.breaking)

    def test_parsed_commit_is_dataclass(self) -> None:
        self.assertIsInstance(parse_commit("fix: a"), ParsedCommit)

    def test_rejects_non_conventional_title(self) -> None:
        for title in ("Merge branch 'main'", "fix stuff", "fix:", "fix: ", "(scope): x", "fix(): x"):
            with self.subTest(title=title):
                with self.assertRaises(SemverBumpError):
                    parse_commit(title)

    def test_rejects_empty_string(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit("")

    def test_rejects_non_string_non_commit(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(["feat: a"])  # type: ignore[arg-type]

    def test_rejects_none(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class TestCommitValidation(unittest.TestCase):
    def test_rejects_non_string_title(self) -> None:
        with self.assertRaises(TypeError):
            Commit(["feat: a"])  # type: ignore[arg-type]

    def test_rejects_non_string_body(self) -> None:
        with self.assertRaises(TypeError):
            Commit("feat: a", None)  # type: ignore[arg-type]

    def test_rejects_multiline_title(self) -> None:
        with self.assertRaises(SemverBumpError):
            Commit("feat: a\nfix: b")

    def test_rejects_carriage_return_in_title(self) -> None:
        with self.assertRaises(SemverBumpError):
            Commit("feat: a\r")

    def test_default_body_is_empty(self) -> None:
        self.assertEqual(Commit("fix: a").body, "")


class TestBumpLevel(unittest.TestCase):
    def test_empty_collection_is_none(self) -> None:
        self.assertEqual(bump_level([]), BumpLevel.NONE)

    def test_highest_level_wins(self) -> None:
        self.assertEqual(bump_level(["fix: a", "feat: b", "docs: c"]), BumpLevel.MINOR)

    def test_breaking_beats_everything(self) -> None:
        self.assertEqual(bump_level(["feat: a", "fix!: b"]), BumpLevel.MAJOR)

    def test_levels_are_ordered(self) -> None:
        self.assertLess(BumpLevel.NONE, BumpLevel.PATCH)
        self.assertLess(BumpLevel.PATCH, BumpLevel.MINOR)
        self.assertLess(BumpLevel.MINOR, BumpLevel.MAJOR)

    def test_accepts_generator(self) -> None:
        self.assertEqual(bump_level(c for c in ["fix: a"]), BumpLevel.PATCH)

    def test_rejects_string_as_collection(self) -> None:
        with self.assertRaises(TypeError):
            bump_level("feat: a")  # type: ignore[arg-type]

    def test_rejects_single_commit_object(self) -> None:
        with self.assertRaises(TypeError):
            bump_level(Commit("feat: a"))  # type: ignore[arg-type]

    def test_rejects_none(self) -> None:
        with self.assertRaises(TypeError):
            bump_level(None)  # type: ignore[arg-type]

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            bump_level(42)  # type: ignore[arg-type]

    def test_rejects_bytes_element(self) -> None:
        with self.assertRaises(TypeError):
            bump_level([b"feat: a"])  # type: ignore[list-item]

    def test_rejects_list_element_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            bump_level([["feat: a"]])  # type: ignore[list-item]

    def test_rejects_malformed_element(self) -> None:
        with self.assertRaises(SemverBumpError):
            bump_level(["feat: a", "not conventional"])


class TestNextVersion(unittest.TestCase):
    def test_patch_bump_from_fix(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["fix: a"])), "1.2.4")

    def test_minor_bump_resets_patch(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["feat: a", "fix: b"])), "1.3.0")

    def test_major_bump_resets_minor_and_patch(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["feat!: a"])), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["fix: a\n\nBREAKING CHANGE: b"])), "2.0.0")

    def test_zero_major_breaking_goes_to_one(self) -> None:
        self.assertEqual(str(next_version("0.9.4", ["refactor!: a"])), "1.0.0")

    def test_no_releasable_commits_returns_current(self) -> None:
        current = parse_version("1.2.3")
        self.assertEqual(next_version(current, ["docs: a", "chore: b"]), current)

    def test_empty_commits_returns_current(self) -> None:
        self.assertEqual(str(next_version("1.2.3", [])), "1.2.3")

    def test_accepts_version_object(self) -> None:
        self.assertEqual(str(next_version(Version(1, 2, 3), ["fix: a"])), "1.2.4")

    def test_accepts_commit_objects(self) -> None:
        self.assertEqual(str(next_version("1.2.3", [Commit("feat: a")])), "1.3.0")

    def test_build_metadata_in_current_is_dropped(self) -> None:
        self.assertEqual(str(next_version("1.2.3+sha.9", ["fix: a"])), "1.2.4")

    def test_result_independent_of_commit_order(self) -> None:
        commits = ["fix: a", "feat!: b", "perf: c", "docs: d"]
        expected = next_version("1.2.3", commits)
        self.assertEqual(next_version("1.2.3", list(reversed(commits))), expected)
        self.assertEqual(next_version("1.2.3", sorted(commits)), expected)

    def test_boundary_large_numbers(self) -> None:
        big = 2**64
        self.assertEqual(str(next_version(f"{big}.5.5", ["fix: a"])), f"{big}.5.6")

    def test_rejects_invalid_current_version(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.2", ["fix: a"])

    def test_rejects_non_string_current(self) -> None:
        with self.assertRaises(TypeError):
            next_version(None, ["fix: a"])  # type: ignore[arg-type]

    def test_rejects_malformed_commit(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.2.3", ["fix: a", "oops"])

    def test_rejects_non_iterable_commits(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.2.3", None)  # type: ignore[arg-type]

    def test_rejects_string_commits(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.2.3", "fix: a")  # type: ignore[arg-type]


class TestPrereleaseHandling(unittest.TestCase):
    def test_prerelease_on_minor_bump(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["feat: a"], prerelease="rc")), "1.3.0-rc.1")

    def test_prerelease_on_patch_bump(self) -> None:
        self.assertEqual(str(next_version("1.2.3", ["fix: a"], prerelease="alpha")), "1.2.4-alpha.1")

    def test_prerelease_counter_increments_on_same_label(self) -> None:
        self.assertEqual(
            str(next_version("1.2.3-rc.1", ["fix: a"], prerelease="rc")),
            "1.2.3-rc.2",
        )

    def test_prerelease_label_change_restarts_counter(self) -> None:
        self.assertEqual(
            str(next_version("1.2.3-alpha.4", ["fix: a"], prerelease="rc")),
            "1.2.3-rc.1",
        )

    def test_pending_release_finalizes_without_label(self) -> None:
        self.assertEqual(str(next_version("1.2.3-rc.1", ["fix: a"])), "1.2.3")

    def test_pending_release_finalizes_with_no_commits(self) -> None:
        self.assertEqual(str(next_version("1.2.3-rc.1", [])), "1.2.3")

    def test_pending_major_release_covers_breaking_change(self) -> None:
        self.assertEqual(str(next_version("2.0.0-rc.1", ["feat!: a"])), "2.0.0")

    def test_pending_major_release_with_minor_moves_to_next_major(self) -> None:
        self.assertEqual(str(next_version("2.1.0-rc.1", ["feat!: a"])), "3.0.0")

    def test_pending_minor_release_covers_feature(self) -> None:
        self.assertEqual(str(next_version("1.3.0-rc.1", ["feat: a"])), "1.3.0")

    def test_pending_minor_release_with_patch_moves_to_next_minor(self) -> None:
        self.assertEqual(str(next_version("1.3.1-rc.1", ["feat: a"])), "1.4.0")

    def test_pending_patch_release_covers_fix(self) -> None:
        self.assertEqual(str(next_version("1.2.3-rc.2", ["fix: a"])), "1.2.3")

    def test_pending_release_with_prerelease_keeps_core(self) -> None:
        self.assertEqual(str(next_version("1.3.0-rc.1", ["fix: a"], prerelease="rc")), "1.3.0-rc.2")

    def test_prerelease_of_final_without_releasable_commits_is_error(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.2.3", ["docs: a"], prerelease="rc")

    def test_prerelease_result_has_lower_precedence_than_final(self) -> None:
        pre = next_version("1.2.3", ["feat: a"], prerelease="rc")
        final = next_version("1.2.3", ["feat: a"])
        self.assertLess(pre, final)

    def test_rejects_numeric_label(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.2.3", ["fix: a"], prerelease="1")

    def test_rejects_dotted_label(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.2.3", ["fix: a"], prerelease="rc.1")

    def test_rejects_empty_label(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.2.3", ["fix: a"], prerelease="")

    def test_rejects_non_string_label(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.2.3", ["fix: a"], prerelease=1)  # type: ignore[arg-type]

    def test_rejects_bool_label(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.2.3", ["fix: a"], prerelease=True)  # type: ignore[arg-type]


class TestDeterminism(unittest.TestCase):
    def test_repeated_calls_match(self) -> None:
        commits = ["feat: a", "fix(x): b"]
        self.assertEqual(next_version("0.1.0", commits), next_version("0.1.0", commits))

    def test_parse_commits_is_stable(self) -> None:
        self.assertEqual(parse_commit("fix(s): t"), parse_commit("fix(s): t"))


if __name__ == "__main__":
    unittest.main()
