import dataclasses
import unittest

from repo_ready.d28f_semver_bump_004 import (
    BumpResult,
    CommitBump,
    CommitTitleError,
    SemVer,
    SemVerError,
    compute_bump,
    parse_commit_title,
    parse_semver,
)


class TestParseSemver(unittest.TestCase):
    def test_plain_version(self) -> None:
        v = parse_semver("1.2.3")
        self.assertEqual((v.major, v.minor, v.patch), (1, 2, 3))
        self.assertIsNone(v.prerelease)
        self.assertIsNone(v.build)

    def test_prerelease_and_build(self) -> None:
        v = parse_semver("1.0.0-rc.1+build.5")
        self.assertEqual(v.prerelease, "rc.1")
        self.assertEqual(v.build, "build.5")
        self.assertEqual(str(v), "1.0.0-rc.1+build.5")

    def test_zero_version_is_valid(self) -> None:
        self.assertEqual(parse_semver("0.0.0").core, (0, 0, 0))

    def test_large_numbers_are_exact(self) -> None:
        big = 10**30
        self.assertEqual(parse_semver(f"{big}.0.0").major, big)

    def test_rejects_leading_zero(self) -> None:
        with self.assertRaises(SemVerError):
            parse_semver("01.2.3")

    def test_rejects_missing_component(self) -> None:
        with self.assertRaises(SemVerError):
            parse_semver("1.2")

    def test_rejects_v_prefix(self) -> None:
        with self.assertRaises(SemVerError):
            parse_semver("v1.2.3")

    def test_rejects_whitespace(self) -> None:
        with self.assertRaises(SemVerError):
            parse_semver(" 1.2.3")

    def test_rejects_empty_prerelease_identifier(self) -> None:
        with self.assertRaises(SemVerError):
            parse_semver("1.2.3-")

    def test_rejects_leading_zero_numeric_prerelease(self) -> None:
        with self.assertRaises(SemVerError):
            parse_semver("1.2.3-01")

    def test_rejects_non_str(self) -> None:
        for bad in (None, 123, b"1.2.3", ["1.2.3"]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    parse_semver(bad)


class TestParseCommitTitle(unittest.TestCase):
    def test_feat_is_minor(self) -> None:
        bump = parse_commit_title("feat: add export")
        self.assertEqual(bump.type, "feat")
        self.assertIsNone(bump.scope)
        self.assertEqual(bump.description, "add export")
        self.assertEqual(bump.level, "minor")
        self.assertFalse(bump.breaking)

    def test_fix_and_perf_are_patch(self) -> None:
        self.assertEqual(parse_commit_title("fix: x").level, "patch")
        self.assertEqual(parse_commit_title("perf: x").level, "patch")

    def test_other_types_have_no_level(self) -> None:
        for kind in ("docs", "chore", "ci", "test", "refactor", "style", "build"):
            with self.subTest(kind=kind):
                self.assertIsNone(parse_commit_title(f"{kind}: x").level)

    def test_scope_is_captured(self) -> None:
        bump = parse_commit_title("fix(parser/core): handle empty")
        self.assertEqual(bump.scope, "parser/core")

    def test_bang_is_breaking_for_any_type(self) -> None:
        bump = parse_commit_title("docs(api)!: drop endpoint")
        self.assertTrue(bump.breaking)
        self.assertEqual(bump.level, "major")

    def test_breaking_footer_in_body(self) -> None:
        bump = parse_commit_title("fix: x", body="details\n\nBREAKING CHANGE: removed flag")
        self.assertTrue(bump.breaking)
        self.assertEqual(bump.level, "major")

    def test_breaking_footer_with_hyphen(self) -> None:
        self.assertTrue(parse_commit_title("fix: x", body="BREAKING-CHANGE: y").breaking)

    def test_body_without_footer_is_not_breaking(self) -> None:
        bump = parse_commit_title("fix: x", body="mentions BREAKING CHANGE: inline")
        self.assertFalse(bump.breaking)
        self.assertEqual(bump.level, "patch")

    def test_returns_commit_bump(self) -> None:
        self.assertIsInstance(parse_commit_title("fix: x"), CommitBump)

    def test_rejects_missing_colon_space(self) -> None:
        for bad in ("feat:x", "feat : x", "feat!x", "feat:  x"):
            with self.subTest(bad=bad):
                with self.assertRaises(CommitTitleError):
                    parse_commit_title(bad)

    def test_rejects_uppercase_type(self) -> None:
        with self.assertRaises(CommitTitleError):
            parse_commit_title("Feat: x")

    def test_rejects_empty_description(self) -> None:
        with self.assertRaises(CommitTitleError):
            parse_commit_title("fix: ")

    def test_rejects_empty_scope(self) -> None:
        with self.assertRaises(CommitTitleError):
            parse_commit_title("fix(): x")

    def test_rejects_blank_scope(self) -> None:
        with self.assertRaises(CommitTitleError):
            parse_commit_title("fix( ): x")

    def test_rejects_multiline_title(self) -> None:
        with self.assertRaises(CommitTitleError):
            parse_commit_title("fix: x\ny")

    def test_rejects_nul_in_title(self) -> None:
        with self.assertRaises(CommitTitleError):
            parse_commit_title("fix: x\x00")

    def test_rejects_surrounding_whitespace(self) -> None:
        with self.assertRaises(CommitTitleError):
            parse_commit_title(" fix: x")
        with self.assertRaises(CommitTitleError):
            parse_commit_title("fix: x ")

    def test_rejects_empty_string(self) -> None:
        with self.assertRaises(CommitTitleError):
            parse_commit_title("")

    def test_rejects_non_str_title(self) -> None:
        for bad in (None, 1, b"fix: x", ["fix: x"]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    parse_commit_title(bad)

    def test_rejects_non_str_body(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit_title("fix: x", body=["BREAKING CHANGE: y"])

    def test_empty_body_string_is_accepted(self) -> None:
        self.assertEqual(parse_commit_title("fix: x", body="").level, "patch")


class TestComputeBump(unittest.TestCase):
    def test_patch_bump(self) -> None:
        r = compute_bump("1.2.3", ["fix: a"])
        self.assertEqual(r.level, "patch")
        self.assertEqual(r.next_version, "1.2.4")

    def test_minor_bump_resets_patch(self) -> None:
        self.assertEqual(compute_bump("1.2.3", ["feat: a"]).next_version, "1.3.0")

    def test_major_bump_resets_minor_and_patch(self) -> None:
        self.assertEqual(compute_bump("1.2.3", ["feat!: a"]).next_version, "2.0.0")

    def test_highest_level_wins(self) -> None:
        r = compute_bump("1.2.3", ["fix: a", "feat: b", "fix: c"])
        self.assertEqual(r.level, "minor")
        self.assertEqual(r.next_version, "1.3.0")

    def test_breaking_fix_is_major(self) -> None:
        self.assertEqual(compute_bump("1.2.3", ["fix!: a"]).next_version, "2.0.0")

    def test_no_releasable_commits_returns_none(self) -> None:
        r = compute_bump("1.2.3", ["docs: a", "chore: b"])
        self.assertIsNone(r.level)
        self.assertIsNone(r.next_version)
        self.assertEqual(r.ignored, ("docs: a", "chore: b"))

    def test_empty_input_returns_none(self) -> None:
        r = compute_bump("1.2.3", [])
        self.assertIsNone(r.next_version)
        self.assertEqual(r.considered, ())
        self.assertEqual(r.malformed, ())

    def test_generator_input(self) -> None:
        r = compute_bump("0.1.0", (t for t in ["feat: a"]))
        self.assertEqual(r.next_version, "0.2.0")

    def test_zero_major_breaking_goes_to_one(self) -> None:
        self.assertEqual(compute_bump("0.9.9", ["feat!: a"]).next_version, "1.0.0")

    def test_boundary_large_version(self) -> None:
        big = 10**20
        r = compute_bump(f"{big}.{big}.{big}", ["fix: a"])
        self.assertEqual(r.next_version, f"{big}.{big}.{big + 1}")

    def test_build_metadata_is_dropped(self) -> None:
        self.assertEqual(compute_bump("1.2.3+meta", ["fix: a"]).next_version, "1.2.4")

    def test_ordering_is_input_order(self) -> None:
        r = compute_bump("1.0.0", ["feat: b", "fix: a", "docs: z", "feat(x): c"])
        self.assertEqual([c.title for c in r.considered], ["feat: b", "fix: a", "feat(x): c"])
        self.assertEqual(r.ignored, ("docs: z",))

    def test_result_is_frozen_dataclass(self) -> None:
        r = compute_bump("1.0.0", ["fix: a"])
        self.assertIsInstance(r, BumpResult)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            r.level = "major"  # type: ignore[misc]

    def test_result_records_current(self) -> None:
        self.assertEqual(compute_bump("1.0.0", []).current, "1.0.0")

    def test_strict_raises_on_malformed(self) -> None:
        with self.assertRaises(CommitTitleError):
            compute_bump("1.0.0", ["fix: a", "nonsense"])

    def test_non_strict_collects_malformed(self) -> None:
        r = compute_bump("1.0.0", ["bad", "fix: a", "", "feat:b"], strict=False)
        self.assertEqual(r.malformed, ("bad", "", "feat:b"))
        self.assertEqual(r.next_version, "1.0.1")

    def test_non_strict_all_malformed_gives_no_release(self) -> None:
        r = compute_bump("1.0.0", ["bad"], strict=False)
        self.assertIsNone(r.next_version)
        self.assertEqual(r.malformed, ("bad",))

    def test_rejects_non_str_item(self) -> None:
        for bad in (None, 1, ["fix: a"], b"fix: a"):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    compute_bump("1.0.0", ["fix: a", bad])

    def test_non_str_item_is_error_even_when_not_strict(self) -> None:
        with self.assertRaises(TypeError):
            compute_bump("1.0.0", [None], strict=False)

    def test_rejects_string_as_titles(self) -> None:
        with self.assertRaises(TypeError):
            compute_bump("1.0.0", "fix: a")

    def test_rejects_non_iterable_titles(self) -> None:
        with self.assertRaises(TypeError):
            compute_bump("1.0.0", 5)

    def test_rejects_invalid_current(self) -> None:
        with self.assertRaises(SemVerError):
            compute_bump("1.0", ["fix: a"])

    def test_rejects_non_str_current(self) -> None:
        for bad in (None, 1, (1, 2, 3)):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    compute_bump(bad, [])

    def test_rejects_non_bool_strict(self) -> None:
        with self.assertRaises(TypeError):
            compute_bump("1.0.0", [], strict=1)

    def test_empty_prerelease_is_wrong_value(self) -> None:
        with self.assertRaises(SemVerError):
            compute_bump("1.0.0", ["fix: a"], prerelease="")

    def test_invalid_prerelease_identifier(self) -> None:
        for bad in ("rc.1", "1", "a b", "-x!"):
            with self.subTest(bad=bad):
                with self.assertRaises(SemVerError):
                    compute_bump("1.0.0", ["fix: a"], prerelease=bad)

    def test_non_str_prerelease(self) -> None:
        with self.assertRaises(TypeError):
            compute_bump("1.0.0", ["fix: a"], prerelease=3)

    def test_prerelease_starts_at_one(self) -> None:
        self.assertEqual(compute_bump("1.2.3", ["feat: a"], prerelease="rc").next_version, "1.3.0-rc.1")

    def test_prerelease_counter_continues_for_same_core(self) -> None:
        self.assertEqual(compute_bump("1.3.0-rc.1", ["feat: a"], prerelease="rc").next_version, "1.3.0-rc.2")

    def test_prerelease_counter_resets_for_other_identifier(self) -> None:
        self.assertEqual(compute_bump("1.3.0-beta.4", ["feat: a"], prerelease="rc").next_version, "1.3.0-rc.1")

    def test_prerelease_counter_resets_for_other_core(self) -> None:
        self.assertEqual(compute_bump("1.2.1-rc.4", ["feat: a"], prerelease="rc").next_version, "1.3.0-rc.1")

    def test_prerelease_graduation_keeps_counter_for_same_core(self) -> None:
        self.assertEqual(compute_bump("1.2.0-rc.4", ["feat: a"], prerelease="rc").next_version, "1.2.0-rc.5")

    def test_prerelease_counter_handles_non_numeric_tail(self) -> None:
        self.assertEqual(compute_bump("1.3.0-rc.abc", ["feat: a"], prerelease="rc").next_version, "1.3.0-rc.1")

    def test_graduate_prerelease_on_patch(self) -> None:
        self.assertEqual(compute_bump("1.2.0-rc.1", ["fix: a"]).next_version, "1.2.0")
        self.assertEqual(compute_bump("1.2.3-rc.1", ["fix: a"]).next_version, "1.2.3")

    def test_graduate_prerelease_on_minor_with_zero_patch(self) -> None:
        self.assertEqual(compute_bump("1.2.0-rc.1", ["feat: a"]).next_version, "1.2.0")

    def test_prerelease_minor_with_nonzero_patch_bumps_minor(self) -> None:
        self.assertEqual(compute_bump("1.2.1-rc.1", ["feat: a"]).next_version, "1.3.0")

    def test_graduate_prerelease_on_major_from_x0_0(self) -> None:
        self.assertEqual(compute_bump("2.0.0-rc.1", ["feat!: a"]).next_version, "2.0.0")

    def test_prerelease_major_with_nonzero_minor_bumps_major(self) -> None:
        self.assertEqual(compute_bump("2.1.0-rc.1", ["feat!: a"]).next_version, "3.0.0")

    def test_prerelease_with_no_releasable_commits(self) -> None:
        self.assertIsNone(compute_bump("1.0.0-rc.1", ["docs: a"], prerelease="rc").next_version)

    def test_semver_str_roundtrip(self) -> None:
        self.assertEqual(str(SemVer(1, 2, 3)), "1.2.3")


if __name__ == "__main__":
    unittest.main()
