import unittest

from repo_ready.d29a_semver_bump_124 import (
    BumpPlan,
    CommitMessage,
    ConventionalCommit,
    SemVer,
    SemverBumpError,
    next_version,
    parse_commit_title,
    parse_semver,
    plan_bump,
)


class TestParseSemver(unittest.TestCase):
    def test_plain_version(self) -> None:
        self.assertEqual(parse_semver("1.2.3"), SemVer(1, 2, 3))

    def test_prerelease_and_build(self) -> None:
        v = parse_semver("1.0.0-alpha.1+build.5")
        self.assertEqual((v.prerelease, v.build), ("alpha.1", "build.5"))
        self.assertEqual(str(v), "1.0.0-alpha.1+build.5")

    def test_zero_components_allowed(self) -> None:
        self.assertEqual(parse_semver("0.0.0"), SemVer(0, 0, 0))

    def test_large_numbers_are_exact(self) -> None:
        big = 10**30
        self.assertEqual(parse_semver(f"{big}.0.0").major, big)

    def test_rejects_leading_zero(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_semver("01.2.3")

    def test_rejects_leading_zero_in_numeric_prerelease(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_semver("1.2.3-01")

    def test_rejects_v_prefix(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_semver("v1.2.3")

    def test_rejects_trailing_newline(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_semver("1.2.3\n")

    def test_rejects_missing_patch(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_semver("1.2")

    def test_rejects_empty_string(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_semver("")

    def test_rejects_unicode_digits(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_semver("\u0661.2.3")

    def test_rejects_non_string(self) -> None:
        for bad in (None, 123, b"1.2.3", ["1.2.3"], True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_semver(bad)  # type: ignore[arg-type]


class TestSemVerDataclass(unittest.TestCase):
    def test_negative_component_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            SemVer(-1, 0, 0)

    def test_bool_component_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            SemVer(True, 0, 0)  # type: ignore[arg-type]

    def test_float_component_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            SemVer(1.0, 0, 0)  # type: ignore[arg-type]

    def test_invalid_prerelease_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            SemVer(1, 0, 0, prerelease="rc..1")

    def test_invalid_build_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            SemVer(1, 0, 0, build="")

    def test_non_string_prerelease_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1, 0, 0, prerelease=1)  # type: ignore[arg-type]


class TestParseCommitTitle(unittest.TestCase):
    def test_feat(self) -> None:
        c = parse_commit_title("feat: add export")
        self.assertEqual(c, ConventionalCommit("feat", None, "add export", False, "minor"))

    def test_fix_with_scope(self) -> None:
        c = parse_commit_title("fix(api): handle nulls")
        self.assertEqual((c.type, c.scope, c.level), ("fix", "api", "patch"))

    def test_perf_is_patch(self) -> None:
        self.assertEqual(parse_commit_title("perf: faster").level, "patch")

    def test_docs_release_nothing(self) -> None:
        self.assertEqual(parse_commit_title("docs: readme").level, "none")

    def test_type_is_case_insensitive(self) -> None:
        self.assertEqual(parse_commit_title("FEAT: x").type, "feat")

    def test_bang_marks_breaking(self) -> None:
        c = parse_commit_title("refactor(core)!: drop v1")
        self.assertTrue(c.breaking)
        self.assertEqual(c.level, "major")

    def test_breaking_footer_in_body(self) -> None:
        c = parse_commit_title("fix: change", "details\n\nBREAKING CHANGE: config moved")
        self.assertTrue(c.breaking)
        self.assertEqual(c.level, "major")

    def test_breaking_hyphen_footer_in_body(self) -> None:
        self.assertTrue(parse_commit_title("chore: x", "BREAKING-CHANGE: y").breaking)

    def test_lowercase_breaking_footer_is_not_breaking(self) -> None:
        self.assertFalse(parse_commit_title("fix: x", "breaking change: y").breaking)

    def test_breaking_footer_without_value_is_not_breaking(self) -> None:
        self.assertFalse(parse_commit_title("fix: x", "BREAKING CHANGE:").breaking)

    def test_description_keeps_inner_colons(self) -> None:
        self.assertEqual(parse_commit_title("fix: a: b").description, "a: b")

    def test_rejects_missing_colon_space(self) -> None:
        for bad in ("feat:x", "feat x", "feat:  "):
            with self.subTest(bad=bad), self.assertRaises(SemverBumpError):
                parse_commit_title(bad)

    def test_rejects_empty_description(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title("feat: ")

    def test_rejects_empty_scope(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title("feat(): x")

    def test_rejects_surrounding_whitespace(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title(" feat: x")
        with self.assertRaises(SemverBumpError):
            parse_commit_title("feat: x ")

    def test_rejects_embedded_newline(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title("feat: x\nfix: y")

    def test_rejects_empty_title(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title("")

    def test_rejects_non_string_title(self) -> None:
        for bad in (None, 1, ["feat: x"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_commit_title(bad)  # type: ignore[arg-type]

    def test_rejects_non_string_body(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit_title("feat: x", None)  # type: ignore[arg-type]

    def test_rejects_non_ascii_type(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title("féat: x")


class TestCommitMessageRecord(unittest.TestCase):
    def test_defaults_body_to_empty(self) -> None:
        self.assertEqual(CommitMessage("fix: x").body, "")

    def test_rejects_non_string_fields(self) -> None:
        with self.assertRaises(TypeError):
            CommitMessage(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            CommitMessage("fix: x", ["BREAKING CHANGE: y"])  # type: ignore[arg-type]


class TestConventionalCommitRecord(unittest.TestCase):
    def test_rejects_unknown_level(self) -> None:
        with self.assertRaises(SemverBumpError):
            ConventionalCommit("feat", None, "x", False, "huge")

    def test_rejects_non_string_level(self) -> None:
        with self.assertRaises(TypeError):
            ConventionalCommit("feat", None, "x", False, ["minor"])  # type: ignore[arg-type]


class TestNextVersionReleases(unittest.TestCase):
    def test_fix_bumps_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: x"]), "1.2.4")

    def test_feat_bumps_minor_and_resets_patch(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat: x"]), "1.3.0")

    def test_breaking_bumps_major_and_resets(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat!: x"]), "2.0.0")

    def test_breaking_footer_bumps_major(self) -> None:
        self.assertEqual(next_version("1.2.3", [CommitMessage("fix: x", "BREAKING CHANGE: y")]), "2.0.0")

    def test_breaking_overrides_docs(self) -> None:
        self.assertEqual(next_version("1.2.3", ["docs!: x"]), "2.0.0")

    def test_highest_level_wins_regardless_of_order(self) -> None:
        a = next_version("1.0.0", ["fix: a", "feat: b", "fix: c"])
        b = next_version("1.0.0", ["fix: c", "fix: a", "feat: b"])
        self.assertEqual(a, "1.1.0")
        self.assertEqual(a, b)

    def test_zero_major_breaking_goes_to_one(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat!: x"]), "1.0.0")

    def test_zero_major_feat_bumps_minor(self) -> None:
        self.assertEqual(next_version("0.4.2", ["feat: x"]), "0.5.0")

    def test_build_metadata_is_dropped(self) -> None:
        self.assertEqual(next_version("1.2.3+meta", ["fix: x"]), "1.2.4")

    def test_boundary_large_components(self) -> None:
        big = 10**20
        self.assertEqual(next_version(f"{big}.9.9", ["feat!: x"]), f"{big + 1}.0.0")

    def test_multiple_fixes_bump_patch_once(self) -> None:
        self.assertEqual(next_version("1.0.0", ["fix: a", "fix: b"]), "1.0.1")


class TestNextVersionNoRelease(unittest.TestCase):
    def test_empty_commits_return_none(self) -> None:
        self.assertIsNone(next_version("1.2.3", []))

    def test_non_releasing_types_return_none(self) -> None:
        self.assertIsNone(next_version("1.2.3", ["docs: a", "chore: b", "ci: c", "test: d"]))

    def test_plan_for_no_release(self) -> None:
        plan = plan_bump("1.2.3", ["chore: a"])
        self.assertEqual(plan.level, "none")
        self.assertFalse(plan.released)
        self.assertIsNone(plan.next_version)

    def test_empty_commits_with_prerelease_label_return_none(self) -> None:
        self.assertIsNone(next_version("1.2.3", [], prerelease="rc"))


class TestPrerelease(unittest.TestCase):
    def test_new_prerelease_from_release(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat: x"], prerelease="rc"), "1.3.0-rc.1")

    def test_prerelease_counter_increments(self) -> None:
        self.assertEqual(next_version("1.3.0-rc.1", ["fix: x"], prerelease="rc"), "1.3.0-rc.2")

    def test_prerelease_counter_resets_on_new_label(self) -> None:
        self.assertEqual(next_version("1.3.0-rc.4", ["fix: x"], prerelease="beta"), "1.3.0-beta.1")

    def test_prerelease_counter_resets_on_new_core(self) -> None:
        self.assertEqual(next_version("1.2.3-rc.4", ["feat: x"], prerelease="rc"), "1.3.0-rc.1")

    def test_prerelease_counter_continues_when_core_already_satisfies(self) -> None:
        self.assertEqual(next_version("1.3.0-rc.4", ["feat: x"], prerelease="rc"), "1.3.0-rc.5")

    def test_prerelease_with_non_counter_prerelease_starts_at_one(self) -> None:
        self.assertEqual(next_version("1.3.0-rc", ["fix: x"], prerelease="rc"), "1.3.0-rc.1")

    def test_prerelease_of_breaking_change(self) -> None:
        self.assertEqual(next_version("1.3.0", ["feat!: x"], prerelease="alpha"), "2.0.0-alpha.1")

    def test_prerelease_counter_zero_is_valid_input(self) -> None:
        self.assertEqual(next_version("1.3.0-rc.0", ["fix: x"], prerelease="rc"), "1.3.0-rc.1")

    def test_numeric_label_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["fix: x"], prerelease="1")

    def test_label_with_dot_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["fix: x"], prerelease="rc.1")

    def test_empty_label_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["fix: x"], prerelease="")

    def test_non_string_label_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["fix: x"], prerelease=1)  # type: ignore[arg-type]


class TestPendingPrereleaseFinalize(unittest.TestCase):
    def test_fix_finalizes_patch_prerelease(self) -> None:
        self.assertEqual(next_version("1.2.3-rc.1", ["fix: x"]), "1.2.3")

    def test_feat_finalizes_minor_prerelease(self) -> None:
        self.assertEqual(next_version("1.3.0-rc.1", ["feat: x"]), "1.3.0")

    def test_feat_on_patch_prerelease_bumps_minor(self) -> None:
        self.assertEqual(next_version("1.2.3-rc.1", ["feat: x"]), "1.3.0")

    def test_breaking_finalizes_major_prerelease(self) -> None:
        self.assertEqual(next_version("2.0.0-beta.2", ["feat!: x"]), "2.0.0")

    def test_breaking_on_minor_prerelease_bumps_major(self) -> None:
        self.assertEqual(next_version("2.1.0-beta.2", ["feat!: x"]), "3.0.0")

    def test_fix_on_prerelease_keeps_pending_core_and_counter_rule(self) -> None:
        self.assertEqual(next_version("1.3.0-rc.1", ["fix: x"], prerelease="rc"), "1.3.0-rc.2")


class TestPlanBump(unittest.TestCase):
    def test_plan_fields_are_sorted_and_typed(self) -> None:
        plan = plan_bump(
            "1.0.0",
            ["feat: zeta", "feat: alpha", "fix: mid", "fix!: breaks", "fix: b-fix", "docs: no"],
        )
        self.assertIsInstance(plan, BumpPlan)
        self.assertEqual(plan.level, "major")
        self.assertEqual(plan.breaking, ("breaks",))
        self.assertEqual(plan.features, ("alpha", "zeta"))
        self.assertEqual(plan.fixes, ("b-fix", "mid"))
        self.assertEqual(str(plan.next_version), "2.0.0")
        self.assertTrue(plan.released)

    def test_plan_current_is_parsed(self) -> None:
        self.assertEqual(plan_bump("1.2.3-rc.1", ["fix: x"]).current, SemVer(1, 2, 3, "rc.1"))

    def test_plan_is_deterministic(self) -> None:
        commits = ["fix: b", "feat: a", "fix!: c"]
        self.assertEqual(plan_bump("1.0.0", commits), plan_bump("1.0.0", list(reversed(commits))))

    def test_plan_breaking_is_not_listed_as_feature_or_fix(self) -> None:
        plan = plan_bump("1.0.0", ["feat!: x", "fix!: y"])
        self.assertEqual(plan.features, ())
        self.assertEqual(plan.fixes, ())
        self.assertEqual(plan.breaking, ("x", "y"))


class TestInvalidInputs(unittest.TestCase):
    def test_current_must_be_string(self) -> None:
        for bad in (None, 1, (1, 2, 3)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                next_version(bad, ["fix: x"])  # type: ignore[arg-type]

    def test_current_malformed_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            next_version("latest", ["fix: x"])

    def test_commits_must_not_be_plain_string(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", "fix: x")  # type: ignore[arg-type]

    def test_commits_must_not_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", {"fix: x": 1})  # type: ignore[arg-type]

    def test_commits_must_be_iterable(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            next_version("1.0.0", 5)  # type: ignore[arg-type]

    def test_commit_items_must_be_str_or_commit_message(self) -> None:
        for bad in (None, 1, ["fix: x"], ("fix", "x"), {"title": "fix: x"}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                next_version("1.0.0", ["fix: ok", bad])  # type: ignore[list-item]

    def test_malformed_commit_title_is_value_error_not_skipped(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["fix: ok", "not conventional"])

    def test_malformed_commit_in_list_of_lists_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", [["fix: x"]])  # type: ignore[list-item]

    def test_generator_input_accepted(self) -> None:
        self.assertEqual(next_version("1.0.0", (c for c in ["fix: x"])), "1.0.1")

    def test_prerelease_none_means_release(self) -> None:
        self.assertEqual(next_version("1.0.0", ["fix: x"], prerelease=None), "1.0.1")


if __name__ == "__main__":
    unittest.main()
