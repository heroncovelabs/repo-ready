import unittest

from repo_ready.d30a_semver_bump_004 import (
    MAX_COMPONENT,
    BumpLevel,
    CommitMessage,
    SemverBumpError,
    Version,
    analyze_commits,
    bump_level,
    next_version,
    parse_commit_title,
)


class TestParseCommitTitle(unittest.TestCase):
    def test_feat_is_minor(self) -> None:
        parsed = parse_commit_title("feat: add exporter")
        self.assertEqual(parsed.level, BumpLevel.MINOR)
        self.assertEqual((parsed.type, parsed.scope, parsed.description), ("feat", None, "add exporter"))
        self.assertFalse(parsed.breaking)

    def test_fix_is_patch(self) -> None:
        self.assertEqual(parse_commit_title("fix: handle empty input").level, BumpLevel.PATCH)

    def test_scope_is_captured(self) -> None:
        parsed = parse_commit_title("fix(parser): trim spaces")
        self.assertEqual(parsed.scope, "parser")
        self.assertEqual(parsed.level, BumpLevel.PATCH)

    def test_other_type_is_ignored(self) -> None:
        self.assertEqual(parse_commit_title("docs: update readme").level, BumpLevel.NONE)

    def test_non_conventional_title_is_ignored(self) -> None:
        parsed = parse_commit_title("Merge branch 'main'")
        self.assertIsNone(parsed.type)
        self.assertEqual(parsed.level, BumpLevel.NONE)

    def test_uppercase_type_is_not_conventional(self) -> None:
        self.assertEqual(parse_commit_title("Feat: loud").level, BumpLevel.NONE)

    def test_bang_marks_breaking_for_any_type(self) -> None:
        parsed = parse_commit_title("chore(deps)!: drop python 3.10")
        self.assertTrue(parsed.breaking)
        self.assertEqual(parsed.level, BumpLevel.MAJOR)

    def test_breaking_footer_in_body(self) -> None:
        parsed = parse_commit_title("fix: rename flag", "details\n\nBREAKING CHANGE: --old removed")
        self.assertTrue(parsed.breaking)
        self.assertEqual(parsed.level, BumpLevel.MAJOR)

    def test_breaking_hyphen_footer_in_body(self) -> None:
        self.assertEqual(
            parse_commit_title("feat: x", "BREAKING-CHANGE: y").level, BumpLevel.MAJOR
        )

    def test_breaking_footer_must_be_exact(self) -> None:
        self.assertEqual(parse_commit_title("feat: x", "breaking change: y").level, BumpLevel.MINOR)

    def test_breaking_footer_ignored_for_non_conventional_title(self) -> None:
        self.assertEqual(parse_commit_title("Update", "BREAKING CHANGE: y").level, BumpLevel.NONE)

    def test_empty_title_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title("")

    def test_whitespace_only_title_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title("   ")

    def test_multiline_title_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title("feat: a\nfix: b")

    def test_surrounding_whitespace_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title(" feat: x")

    def test_non_str_title_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit_title(None)  # type: ignore[arg-type]

    def test_non_str_body_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit_title("feat: x", ["BREAKING CHANGE: y"])  # type: ignore[arg-type]


class TestCommitMessage(unittest.TestCase):
    def test_body_defaults_to_empty(self) -> None:
        self.assertEqual(CommitMessage("fix: a").body, "")

    def test_invalid_title_rejected_on_creation(self) -> None:
        with self.assertRaises(SemverBumpError):
            CommitMessage("")

    def test_non_str_body_rejected_on_creation(self) -> None:
        with self.assertRaises(TypeError):
            CommitMessage("fix: a", body=b"x")  # type: ignore[arg-type]


class TestAnalyzeCommits(unittest.TestCase):
    def test_empty_input_is_none(self) -> None:
        report = analyze_commits([])
        self.assertIs(report.level, BumpLevel.NONE)
        self.assertEqual(report.ignored, ())

    def test_highest_level_wins(self) -> None:
        self.assertIs(bump_level(["fix: a", "feat: b", "docs: c"]), BumpLevel.MINOR)
        self.assertIs(bump_level(["fix: a", "feat!: b"]), BumpLevel.MAJOR)

    def test_order_does_not_change_result(self) -> None:
        commits = ["fix: a", "feat: b", "chore: c", "fix(x)!: d"]
        self.assertEqual(analyze_commits(commits), analyze_commits(list(reversed(commits))))

    def test_lists_are_sorted_by_title(self) -> None:
        report = analyze_commits(["fix: b", "fix: a", "feat: z", "feat: y", "ci: q", "feat!: m"])
        self.assertEqual(report.fixes, ("fix: a", "fix: b"))
        self.assertEqual(report.features, ("feat: y", "feat: z"))
        self.assertEqual(report.breaking, ("feat!: m",))
        self.assertEqual(report.ignored, ("ci: q",))

    def test_accepts_commit_messages(self) -> None:
        report = analyze_commits([CommitMessage("fix: a", "BREAKING CHANGE: gone")])
        self.assertIs(report.level, BumpLevel.MAJOR)
        self.assertEqual(report.breaking, ("fix: a",))

    def test_generator_input_is_consumed(self) -> None:
        self.assertIs(bump_level(c for c in ["feat: a"]), BumpLevel.MINOR)

    def test_string_instead_of_list_rejected(self) -> None:
        with self.assertRaises(TypeError):
            analyze_commits("feat: a")  # type: ignore[arg-type]

    def test_single_commit_message_instead_of_list_rejected(self) -> None:
        with self.assertRaises(TypeError):
            bump_level(CommitMessage("feat: a"))  # type: ignore[arg-type]

    def test_non_iterable_rejected(self) -> None:
        with self.assertRaises(TypeError):
            bump_level(42)  # type: ignore[arg-type]

    def test_non_string_record_rejected(self) -> None:
        with self.assertRaises(TypeError):
            bump_level(["feat: a", ["fix: b"]])  # type: ignore[list-item]

    def test_none_record_rejected(self) -> None:
        with self.assertRaises(TypeError):
            bump_level(["feat: a", None])  # type: ignore[list-item]

    def test_malformed_record_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            bump_level(["feat: a", ""])


class TestVersionParse(unittest.TestCase):
    def test_plain_version(self) -> None:
        v = Version.parse("1.2.3")
        self.assertEqual(v.core, (1, 2, 3))
        self.assertEqual(v.prerelease, ())
        self.assertEqual(v.build, ())

    def test_prerelease_and_build(self) -> None:
        v = Version.parse("1.0.0-rc.1+build.5")
        self.assertEqual(v.prerelease, ("rc", "1"))
        self.assertEqual(v.build, ("build", "5"))
        self.assertEqual(str(v), "1.0.0-rc.1+build.5")

    def test_zero_is_allowed(self) -> None:
        self.assertEqual(Version.parse("0.0.0").core, (0, 0, 0))

    def test_max_component_accepted(self) -> None:
        text = f"{MAX_COMPONENT}.0.0"
        self.assertEqual(Version.parse(text).major, MAX_COMPONENT)

    def test_component_above_max_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            Version.parse(f"{MAX_COMPONENT + 1}.0.0")

    def test_huge_component_rejected_without_overflow(self) -> None:
        with self.assertRaises(SemverBumpError):
            Version.parse("9" * 5000 + ".0.0")

    def test_leading_zero_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            Version.parse("01.2.3")

    def test_v_prefix_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            Version.parse("v1.2.3")

    def test_missing_component_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            Version.parse("1.2")

    def test_trailing_newline_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            Version.parse("1.2.3\n")

    def test_leading_zero_in_prerelease_numeric_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            Version.parse("1.0.0-rc.01")

    def test_empty_prerelease_identifier_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            Version.parse("1.0.0-rc..1")

    def test_non_str_version_rejected(self) -> None:
        with self.assertRaises(TypeError):
            Version.parse(123)  # type: ignore[arg-type]

    def test_direct_construction_validates_types(self) -> None:
        with self.assertRaises(TypeError):
            Version(True, 0, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Version(1, 0, 0, prerelease=["rc"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Version(1, 0, 0, prerelease=(1,))  # type: ignore[arg-type]

    def test_direct_construction_validates_values(self) -> None:
        with self.assertRaises(SemverBumpError):
            Version(-1, 0, 0)
        with self.assertRaises(SemverBumpError):
            Version(1, 0, 0, prerelease=("01",))
        with self.assertRaises(SemverBumpError):
            Version(1, 0, 0, build=("a b",))


class TestNextVersion(unittest.TestCase):
    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"]), "1.2.4")

    def test_feat_bumps_minor_and_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a", "feat: b"]), "1.3.0")

    def test_breaking_bumps_major_and_resets(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat: a", "fix!: b"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        self.assertEqual(next_version("1.2.3", [CommitMessage("feat: a", "BREAKING CHANGE: x")]), "2.0.0")

    def test_no_bumping_commits_returns_none(self) -> None:
        self.assertIsNone(next_version("1.2.3", ["docs: a", "chore: b", "Merge x"]))

    def test_empty_commits_returns_none(self) -> None:
        self.assertIsNone(next_version("1.2.3", []))

    def test_zero_major_breaking_goes_to_one(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: a"]), "1.0.0")

    def test_build_metadata_is_dropped(self) -> None:
        self.assertEqual(next_version("1.2.3+meta", ["fix: a"]), "1.2.4")

    def test_accepts_version_object(self) -> None:
        self.assertEqual(next_version(Version(1, 2, 3), ["feat: a"]), "1.3.0")

    def test_max_component_boundary_overflow_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version(f"{MAX_COMPONENT}.0.0", ["feat!: a"])

    def test_max_patch_boundary_overflow_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version(f"1.0.{MAX_COMPONENT}", ["fix: a"])

    def test_max_patch_below_limit_ok(self) -> None:
        self.assertEqual(next_version(f"1.0.{MAX_COMPONENT - 1}", ["fix: a"]), f"1.0.{MAX_COMPONENT}")

    def test_invalid_current_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.2", ["fix: a"])

    def test_non_str_current_rejected(self) -> None:
        with self.assertRaises(TypeError):
            next_version(None, ["fix: a"])  # type: ignore[arg-type]

    def test_invalid_commits_rejected(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.2.3", [1])  # type: ignore[list-item]

    def test_result_independent_of_commit_order(self) -> None:
        commits = ["fix: a", "feat!: b", "feat: c"]
        self.assertEqual(next_version("1.0.0", commits), next_version("1.0.0", reversed(commits)))


class TestPrereleaseHandling(unittest.TestCase):
    def test_breaking_from_zero_prerelease_keeps_core(self) -> None:
        self.assertEqual(next_version("1.0.0-rc.1", ["feat!: a"]), "1.0.0")

    def test_breaking_from_prerelease_with_minor_bumps_major(self) -> None:
        self.assertEqual(next_version("1.2.0-rc.1", ["feat!: a"]), "2.0.0")

    def test_feat_from_minor_prerelease_keeps_core(self) -> None:
        self.assertEqual(next_version("1.2.0-rc.1", ["feat: a"]), "1.2.0")

    def test_feat_from_patch_prerelease_bumps_minor(self) -> None:
        self.assertEqual(next_version("1.2.1-rc.1", ["feat: a"]), "1.3.0")

    def test_fix_from_prerelease_keeps_core(self) -> None:
        self.assertEqual(next_version("1.2.3-beta.2", ["fix: a"]), "1.2.3")

    def test_no_bump_from_prerelease_returns_none(self) -> None:
        self.assertIsNone(next_version("1.2.3-beta.2", ["docs: a"]))

    def test_channel_on_stable_version_starts_at_zero(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat: a"], prerelease="rc"), "1.3.0-rc.0")

    def test_channel_on_stable_fix(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: a"], prerelease="beta"), "1.2.4-beta.0")

    def test_channel_increments_existing_counter(self) -> None:
        self.assertEqual(next_version("1.3.0-rc.0", ["feat: a"], prerelease="rc"), "1.3.0-rc.1")

    def test_channel_increments_counter_from_prerelease_with_same_core(self) -> None:
        self.assertEqual(next_version("1.2.0-rc.4", ["feat: a"], prerelease="rc"), "1.2.0-rc.5")

    def test_channel_change_resets_counter(self) -> None:
        self.assertEqual(next_version("1.3.0-rc.7", ["feat: a"], prerelease="beta"), "1.3.0-beta.0")

    def test_channel_with_core_change_resets_counter(self) -> None:
        self.assertEqual(next_version("1.3.0-rc.7", ["feat!: a"], prerelease="rc"), "2.0.0-rc.0")

    def test_channel_without_bump_returns_none(self) -> None:
        self.assertIsNone(next_version("1.3.0", ["ci: a"], prerelease="rc"))

    def test_channel_counter_at_boundary_overflow_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version(f"1.0.0-rc.{MAX_COMPONENT}", ["feat: a"], prerelease="rc")

    def test_channel_counter_below_boundary_ok(self) -> None:
        self.assertEqual(
            next_version(f"1.0.0-rc.{MAX_COMPONENT - 1}", ["feat: a"], prerelease="rc"),
            f"1.0.0-rc.{MAX_COMPONENT}",
        )

    def test_invalid_channel_rejected(self) -> None:
        for bad in ["", "1", "rc.1", "r c", "01", "rc!"]:
            with self.subTest(channel=bad), self.assertRaises(SemverBumpError):
                next_version("1.0.0", ["fix: a"], prerelease=bad)

    def test_non_str_channel_rejected(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["fix: a"], prerelease=1)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
