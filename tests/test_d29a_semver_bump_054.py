import dataclasses
import unittest

from repo_ready.d29a_semver_bump_054 import (
    BumpLevel,
    NextVersion,
    ParsedCommit,
    SemVer,
    bump_version,
    highest_bump,
    next_version,
    parse_commit_title,
    parse_semver,
)


class TestParseSemver(unittest.TestCase):
    def test_core_only(self) -> None:
        self.assertEqual(parse_semver("1.2.3"), SemVer(1, 2, 3))

    def test_zero_version(self) -> None:
        self.assertEqual(parse_semver("0.0.0"), SemVer(0, 0, 0))

    def test_prerelease_and_build(self) -> None:
        version = parse_semver("1.0.0-alpha.1+build.5")
        self.assertEqual(version.prerelease, ("alpha", "1"))
        self.assertEqual(version.build, ("build", "5"))

    def test_large_numbers_are_exact(self) -> None:
        big = 10**30
        self.assertEqual(parse_semver(f"{big}.0.0").major, big)

    def test_str_round_trip(self) -> None:
        text = "1.2.3-rc.1+meta.7"
        self.assertEqual(str(parse_semver(text)), text)

    def test_rejects_leading_zero(self) -> None:
        with self.assertRaises(ValueError):
            parse_semver("01.2.3")

    def test_rejects_missing_part(self) -> None:
        with self.assertRaises(ValueError):
            parse_semver("1.2")

    def test_rejects_v_prefix(self) -> None:
        with self.assertRaises(ValueError):
            parse_semver("v1.2.3")

    def test_rejects_trailing_newline(self) -> None:
        with self.assertRaises(ValueError):
            parse_semver("1.2.3\n")

    def test_rejects_empty_string(self) -> None:
        with self.assertRaises(ValueError):
            parse_semver("")

    def test_rejects_leading_zero_prerelease_number(self) -> None:
        with self.assertRaises(ValueError):
            parse_semver("1.0.0-01")

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_semver(123)  # type: ignore[arg-type]

    def test_rejects_none(self) -> None:
        with self.assertRaises(TypeError):
            parse_semver(None)  # type: ignore[arg-type]


class TestParseCommitTitle(unittest.TestCase):
    def test_feat_is_minor(self) -> None:
        commit = parse_commit_title("feat: add export")
        self.assertEqual(commit.type, "feat")
        self.assertIsNone(commit.scope)
        self.assertEqual(commit.description, "add export")
        self.assertFalse(commit.breaking)
        self.assertIs(commit.level, BumpLevel.MINOR)

    def test_fix_with_scope_is_patch(self) -> None:
        commit = parse_commit_title("fix(parser): handle empty input")
        self.assertEqual(commit.scope, "parser")
        self.assertIs(commit.level, BumpLevel.PATCH)

    def test_perf_is_patch(self) -> None:
        self.assertIs(parse_commit_title("perf: cache lookups").level, BumpLevel.PATCH)

    def test_other_types_do_not_bump(self) -> None:
        for title in ("docs: readme", "chore: bump ci", "refactor(core): split", "test: add", "ci: cache"):
            with self.subTest(title=title):
                self.assertIs(parse_commit_title(title).level, BumpLevel.NONE)

    def test_type_is_case_insensitive(self) -> None:
        commit = parse_commit_title("FEAT: loud")
        self.assertEqual(commit.type, "feat")
        self.assertIs(commit.level, BumpLevel.MINOR)

    def test_breaking_bang_is_major(self) -> None:
        commit = parse_commit_title("fix(api)!: drop legacy route")
        self.assertTrue(commit.breaking)
        self.assertIs(commit.level, BumpLevel.MAJOR)

    def test_breaking_bang_on_non_bumping_type_is_major(self) -> None:
        self.assertIs(parse_commit_title("docs!: rewrite").level, BumpLevel.MAJOR)

    def test_non_conventional_title_is_none(self) -> None:
        commit = parse_commit_title("Merge branch 'main'")
        self.assertIsNone(commit.type)
        self.assertIsNone(commit.description)
        self.assertIs(commit.level, BumpLevel.NONE)

    def test_empty_scope_is_not_conventional(self) -> None:
        self.assertIsNone(parse_commit_title("feat(): nothing").type)

    def test_missing_space_after_colon_is_not_conventional(self) -> None:
        self.assertIsNone(parse_commit_title("feat:nothing").type)

    def test_title_is_kept_verbatim(self) -> None:
        title = "feat(x): y"
        self.assertEqual(parse_commit_title(title).title, title)

    def test_rejects_empty_title(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit_title("")

    def test_rejects_surrounding_whitespace(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit_title(" feat: x")
        with self.assertRaises(ValueError):
            parse_commit_title("feat: x ")

    def test_rejects_multiline_title(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit_title("feat: x\n\nbody")

    def test_rejects_carriage_return(self) -> None:
        with self.assertRaises(ValueError):
            parse_commit_title("feat: x\r")

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit_title(["feat: x"])  # type: ignore[arg-type]

    def test_rejects_bytes(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit_title(b"feat: x")  # type: ignore[arg-type]


class TestHighestBump(unittest.TestCase):
    def test_empty_is_none(self) -> None:
        self.assertIs(highest_bump([]), BumpLevel.NONE)
        self.assertIs(highest_bump(()), BumpLevel.NONE)

    def test_picks_largest_regardless_of_order(self) -> None:
        titles = ["fix: a", "feat!: b", "feat: c"]
        commits = [parse_commit_title(t) for t in titles]
        self.assertIs(highest_bump(commits), BumpLevel.MAJOR)
        self.assertIs(highest_bump(list(reversed(commits))), BumpLevel.MAJOR)

    def test_rejects_non_sequence(self) -> None:
        with self.assertRaises(TypeError):
            highest_bump("feat: x")  # type: ignore[arg-type]

    def test_rejects_non_commit_items(self) -> None:
        with self.assertRaises(TypeError):
            highest_bump(["feat: x"])  # type: ignore[list-item]


class TestBumpVersion(unittest.TestCase):
    def test_major_minor_patch(self) -> None:
        self.assertEqual(str(bump_version("1.2.3", BumpLevel.MAJOR)), "2.0.0")
        self.assertEqual(str(bump_version("1.2.3", BumpLevel.MINOR)), "1.3.0")
        self.assertEqual(str(bump_version("1.2.3", BumpLevel.PATCH)), "1.2.4")

    def test_none_returns_same_core(self) -> None:
        self.assertEqual(str(bump_version("1.2.3", BumpLevel.NONE)), "1.2.3")

    def test_build_metadata_is_dropped(self) -> None:
        self.assertEqual(str(bump_version("1.2.3+meta", BumpLevel.PATCH)), "1.2.4")

    def test_accepts_semver_instance(self) -> None:
        self.assertEqual(str(bump_version(SemVer(0, 1, 0), BumpLevel.MINOR)), "0.2.0")

    def test_major_from_prerelease_with_zero_minor_patch_drops_prerelease(self) -> None:
        self.assertEqual(str(bump_version("1.0.0-rc.1", BumpLevel.MAJOR)), "1.0.0")

    def test_major_from_prerelease_with_nonzero_minor_increments(self) -> None:
        self.assertEqual(str(bump_version("1.2.0-rc.1", BumpLevel.MAJOR)), "2.0.0")

    def test_minor_from_prerelease_with_zero_patch_drops_prerelease(self) -> None:
        self.assertEqual(str(bump_version("1.2.0-rc.1", BumpLevel.MINOR)), "1.2.0")

    def test_minor_from_prerelease_with_nonzero_patch_increments(self) -> None:
        self.assertEqual(str(bump_version("1.2.1-rc.1", BumpLevel.MINOR)), "1.3.0")

    def test_patch_from_prerelease_drops_prerelease(self) -> None:
        self.assertEqual(str(bump_version("1.2.3-rc.1", BumpLevel.PATCH)), "1.2.3")

    def test_new_prerelease_starts_at_one(self) -> None:
        self.assertEqual(str(bump_version("1.2.3", BumpLevel.MINOR, "rc")), "1.3.0-rc.1")

    def test_prerelease_counter_increments_for_same_core(self) -> None:
        self.assertEqual(str(bump_version("1.3.0-rc.1", BumpLevel.PATCH, "rc")), "1.3.0-rc.2")

    def test_prerelease_counter_resets_for_new_core(self) -> None:
        self.assertEqual(str(bump_version("1.2.3-rc.4", BumpLevel.MINOR, "rc")), "1.3.0-rc.1")

    def test_prerelease_counter_ignores_other_identifier(self) -> None:
        self.assertEqual(str(bump_version("1.3.0-beta.4", BumpLevel.PATCH, "rc")), "1.3.0-rc.1")

    def test_dotted_prerelease_identifier(self) -> None:
        self.assertEqual(str(bump_version("1.2.3", BumpLevel.PATCH, "beta.x")), "1.2.4-beta.x.1")

    def test_prerelease_with_none_level_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            bump_version("1.2.3", BumpLevel.NONE, "rc")

    def test_prerelease_must_not_end_numeric(self) -> None:
        with self.assertRaises(ValueError):
            bump_version("1.2.3", BumpLevel.PATCH, "rc.1")

    def test_invalid_prerelease_identifier(self) -> None:
        with self.assertRaises(ValueError):
            bump_version("1.2.3", BumpLevel.PATCH, "re!")

    def test_rejects_non_string_prerelease(self) -> None:
        with self.assertRaises(TypeError):
            bump_version("1.2.3", BumpLevel.PATCH, 1)  # type: ignore[arg-type]

    def test_rejects_non_level(self) -> None:
        with self.assertRaises(TypeError):
            bump_version("1.2.3", 2)  # type: ignore[arg-type]

    def test_rejects_bool_level(self) -> None:
        with self.assertRaises(TypeError):
            bump_version("1.2.3", True)  # type: ignore[arg-type]

    def test_rejects_invalid_current(self) -> None:
        with self.assertRaises(ValueError):
            bump_version("1.2", BumpLevel.PATCH)

    def test_rejects_non_string_current(self) -> None:
        with self.assertRaises(TypeError):
            bump_version(None, BumpLevel.PATCH)  # type: ignore[arg-type]

    def test_huge_version_does_not_overflow(self) -> None:
        big = 10**400
        self.assertEqual(bump_version(SemVer(big, 0, 0), BumpLevel.MAJOR).major, big + 1)


class TestNextVersion(unittest.TestCase):
    def test_minor_from_feat(self) -> None:
        result = next_version("1.2.3", ["feat: x", "fix: y"])
        self.assertIsInstance(result, NextVersion)
        self.assertEqual(result.version, "1.3.0")
        self.assertIs(result.level, BumpLevel.MINOR)
        self.assertEqual(result.current, "1.2.3")

    def test_breaking_wins(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat: x", "fix!: y"]).version, "2.0.0")

    def test_patch_from_fix(self) -> None:
        self.assertEqual(next_version("1.2.3", ["fix: x"]).version, "1.2.4")

    def test_empty_titles_keep_version(self) -> None:
        result = next_version("1.2.3", [])
        self.assertEqual(result.version, "1.2.3")
        self.assertIs(result.level, BumpLevel.NONE)
        self.assertEqual(result.commits, ())

    def test_non_releasable_titles_keep_version(self) -> None:
        result = next_version("1.2.3+build.9", ["docs: x", "Merge"])
        self.assertEqual(result.version, "1.2.3+build.9")
        self.assertIs(result.level, BumpLevel.NONE)

    def test_commits_keep_input_order(self) -> None:
        titles = ["fix: b", "feat: a", "docs: c"]
        result = next_version("0.1.0", titles)
        self.assertEqual([c.title for c in result.commits], titles)
        self.assertTrue(all(isinstance(c, ParsedCommit) for c in result.commits))

    def test_same_titles_in_any_order_same_version(self) -> None:
        a = next_version("0.1.0", ["fix: a", "feat: b"])
        b = next_version("0.1.0", ["feat: b", "fix: a"])
        self.assertEqual(a.version, b.version)
        self.assertEqual(a.level, b.level)

    def test_prerelease_flow(self) -> None:
        first = next_version("1.2.3", ["feat: x"], prerelease="rc")
        self.assertEqual(first.version, "1.3.0-rc.1")
        second = next_version(first.version, ["fix: y"], prerelease="rc")
        self.assertEqual(second.version, "1.3.0-rc.2")
        final = next_version(second.version, ["fix: z"])
        self.assertEqual(final.version, "1.3.0")

    def test_prerelease_with_no_releasable_commits_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2.3", ["docs: x"], prerelease="rc")

    def test_result_is_frozen(self) -> None:
        result = next_version("1.2.3", [])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.version = "9.9.9"  # type: ignore[misc]

    def test_rejects_string_titles(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.2.3", "feat: x")  # type: ignore[arg-type]

    def test_rejects_non_string_item(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.2.3", ["feat: x", ["fix: y"]])  # type: ignore[list-item]

    def test_rejects_empty_item(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2.3", ["feat: x", ""])

    def test_rejects_none_titles(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.2.3", None)  # type: ignore[arg-type]

    def test_rejects_invalid_current(self) -> None:
        with self.assertRaises(ValueError):
            next_version("latest", ["feat: x"])

    def test_rejects_non_string_current(self) -> None:
        with self.assertRaises(TypeError):
            next_version(None, ["feat: x"])  # type: ignore[arg-type]

    def test_rejects_invalid_prerelease(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.2.3", ["feat: x"], prerelease="rc.1")

    def test_rejects_non_string_prerelease(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.2.3", ["feat: x"], prerelease=1)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
