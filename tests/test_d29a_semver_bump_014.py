import dataclasses
import unittest

from repo_ready.d29a_semver_bump_014 import (
    MAX_BODY_LENGTH,
    MAX_TITLE_LENGTH,
    MAX_VERSION_LENGTH,
    BumpKind,
    BumpResult,
    Commit,
    ConventionalCommit,
    SemVer,
    SemverBumpError,
    compute_next_version,
    parse_commit,
    parse_conventional_title,
    parse_version,
)

FOOTER = "BREAKING" + " CHANGE: " + "removed legacy endpoint"


class ParseVersionTests(unittest.TestCase):
    def test_plain_version(self) -> None:
        self.assertEqual(parse_version("1.2.3"), SemVer(1, 2, 3))

    def test_zero_version(self) -> None:
        self.assertEqual(parse_version("0.0.0").core, (0, 0, 0))

    def test_prerelease_and_build(self) -> None:
        v = parse_version("1.0.0-alpha.1+build.5")
        self.assertEqual(v.prerelease, ("alpha", "1"))
        self.assertEqual(v.build, ("build", "5"))

    def test_numeric_prerelease_identifier(self) -> None:
        self.assertEqual(parse_version("1.0.0-0").prerelease, ("0",))

    def test_round_trip_str(self) -> None:
        for text in ("0.1.0", "1.2.3-rc.1", "1.2.3+meta", "1.2.3-x-y.2+b1.b2"):
            self.assertEqual(str(parse_version(text)), text)

    def test_rejects_leading_zero(self) -> None:
        for text in ("01.0.0", "1.02.0", "1.0.03"):
            with self.assertRaises(SemverBumpError, msg=text):
                parse_version(text)

    def test_rejects_leading_zero_numeric_prerelease(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("1.0.0-01")

    def test_rejects_missing_parts(self) -> None:
        for text in ("1", "1.2", "1.2.", "v1.2.3", "1.2.3.4"):
            with self.assertRaises(SemverBumpError, msg=text):
                parse_version(text)

    def test_rejects_trailing_newline(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("1.2.3\n")

    def test_rejects_empty_and_too_long(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("")
        with self.assertRaises(SemverBumpError):
            parse_version("1." * (MAX_VERSION_LENGTH // 2) + "0")

    def test_rejects_empty_prerelease_identifier(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("1.0.0-rc..1")

    def test_wrong_type_raises_type_error(self) -> None:
        for value in (None, 1, ["1.0.0"], b"1.0.0"):
            with self.assertRaises(TypeError):
                parse_version(value)  # type: ignore[arg-type]


class SemVerDataclassTests(unittest.TestCase):
    def test_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            SemVer(1, 0, 0).major = 2  # type: ignore[misc]

    def test_negative_component_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            SemVer(-1, 0, 0)

    def test_bool_component_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(True, 0, 0)  # type: ignore[arg-type]

    def test_float_component_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1.0, 0, 0)  # type: ignore[arg-type]

    def test_list_prerelease_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1, 0, 0, prerelease=["rc"])  # type: ignore[arg-type]

    def test_non_str_identifier_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1, 0, 0, prerelease=(1,))  # type: ignore[arg-type]

    def test_invalid_identifier_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            SemVer(1, 0, 0, prerelease=("bad id",))
        with self.assertRaises(SemverBumpError):
            SemVer(1, 0, 0, build=("",))

    def test_huge_int_accepted(self) -> None:
        big = 10**30
        self.assertEqual(str(SemVer(big, 0, 0)), f"{big}.0.0")


class ParseCommitTests(unittest.TestCase):
    def test_feat_is_minor(self) -> None:
        c = parse_conventional_title("feat: add export")
        self.assertEqual(c.type, "feat")
        self.assertIsNone(c.scope)
        self.assertEqual(c.description, "add export")
        self.assertFalse(c.breaking)
        self.assertIs(c.bump, BumpKind.MINOR)

    def test_fix_and_perf_are_patch(self) -> None:
        for title in ("fix: a", "perf(core): b"):
            self.assertIs(parse_conventional_title(title).bump, BumpKind.PATCH)

    def test_other_types_do_not_bump(self) -> None:
        for title in ("docs: x", "chore(ci): y", "refactor: z", "test: w"):
            self.assertIs(parse_conventional_title(title).bump, BumpKind.NONE)

    def test_type_is_case_insensitive(self) -> None:
        c = parse_conventional_title("FEAT(API): Upper")
        self.assertEqual(c.type, "feat")
        self.assertEqual(c.scope, "API")
        self.assertIs(c.bump, BumpKind.MINOR)

    def test_scope_is_kept(self) -> None:
        self.assertEqual(parse_conventional_title("fix(parser): x").scope, "parser")

    def test_bang_marks_breaking_for_any_type(self) -> None:
        for title in ("feat!: x", "chore(ci)!: y", "docs!: z"):
            c = parse_conventional_title(title)
            self.assertTrue(c.breaking, title)
            self.assertIs(c.bump, BumpKind.MAJOR)

    def test_footer_marks_breaking(self) -> None:
        commit = Commit("fix: change", "details\n\n" + FOOTER)
        c = parse_commit(commit)
        self.assertTrue(c.breaking)
        self.assertIs(c.bump, BumpKind.MAJOR)

    def test_hyphenated_footer_marks_breaking(self) -> None:
        commit = Commit("chore: x", "BREAKING-CHANGE: gone")
        self.assertIs(parse_commit(commit).bump, BumpKind.MAJOR)

    def test_footer_must_start_a_line(self) -> None:
        commit = Commit("feat: x", "note: BREAKING CHANGE: inline")
        c = parse_commit(commit)
        self.assertFalse(c.breaking)
        self.assertIs(c.bump, BumpKind.MINOR)

    def test_footer_is_case_sensitive(self) -> None:
        self.assertFalse(parse_commit(Commit("feat: x", "breaking change: no")).breaking)

    def test_footer_needs_text(self) -> None:
        self.assertFalse(parse_commit(Commit("feat: x", "BREAKING CHANGE:")).breaking)

    def test_description_trailing_space_stripped(self) -> None:
        self.assertEqual(parse_conventional_title("fix: x   ").description, "x")

    def test_result_is_dataclass(self) -> None:
        self.assertIsInstance(parse_conventional_title("fix: x"), ConventionalCommit)

    def test_malformed_titles_rejected(self) -> None:
        bad = [
            "update readme",
            "feat x",
            "feat:x",
            "feat:  ",
            "feat(): x",
            "feat(   ): x",
            "feat(a(b)): x",
            "feat!!: x",
            ": x",
            "1feat: x",
            "feat: ",
        ]
        for title in bad:
            with self.subTest(title=title):
                with self.assertRaises(SemverBumpError):
                    parse_conventional_title(title)

    def test_title_wrong_type(self) -> None:
        for value in (None, 1, ["feat: x"], b"feat: x"):
            with self.assertRaises(TypeError):
                parse_conventional_title(value)  # type: ignore[arg-type]

    def test_parse_commit_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit("feat: x")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_commit(None)  # type: ignore[arg-type]


class CommitValidationTests(unittest.TestCase):
    def test_title_type_error(self) -> None:
        with self.assertRaises(TypeError):
            Commit(None)  # type: ignore[arg-type]

    def test_body_type_error(self) -> None:
        with self.assertRaises(TypeError):
            Commit("fix: x", ["body"])  # type: ignore[arg-type]

    def test_empty_title_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            Commit("")
        with self.assertRaises(SemverBumpError):
            Commit("   ")

    def test_title_newline_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            Commit("fix: a\nfix: b")

    def test_title_control_character_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            Commit("fix: a\x07")

    def test_body_control_character_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            Commit("fix: a", "ok\x00")

    def test_body_newlines_allowed(self) -> None:
        self.assertEqual(Commit("fix: a", "one\ntwo\r\nthree").body, "one\ntwo\r\nthree")

    def test_title_length_boundary(self) -> None:
        Commit("fix: " + "a" * (MAX_TITLE_LENGTH - 5))
        with self.assertRaises(SemverBumpError):
            Commit("fix: " + "a" * (MAX_TITLE_LENGTH - 4))

    def test_body_length_boundary(self) -> None:
        Commit("fix: a", "b" * MAX_BODY_LENGTH)
        with self.assertRaises(SemverBumpError):
            Commit("fix: a", "b" * (MAX_BODY_LENGTH + 1))


class ComputeNextVersionTests(unittest.TestCase):
    def bump(self, current, titles, **kwargs) -> BumpResult:
        return compute_next_version(current, [Commit(t) for t in titles], **kwargs)

    def test_empty_commits_keep_version(self) -> None:
        result = compute_next_version("1.2.3", [])
        self.assertEqual(str(result.version), "1.2.3")
        self.assertIs(result.bump, BumpKind.NONE)
        self.assertEqual(result.commits, ())

    def test_non_releasing_commits_keep_version(self) -> None:
        result = self.bump("1.2.3", ["docs: x", "chore: y"])
        self.assertEqual(str(result.version), "1.2.3")
        self.assertIs(result.bump, BumpKind.NONE)

    def test_patch(self) -> None:
        self.assertEqual(str(self.bump("1.2.3", ["fix: x"]).version), "1.2.4")

    def test_minor_resets_patch(self) -> None:
        self.assertEqual(str(self.bump("1.2.3", ["feat: x"]).version), "1.3.0")

    def test_major_resets_minor_and_patch(self) -> None:
        self.assertEqual(str(self.bump("1.2.3", ["feat!: x"]).version), "2.0.0")

    def test_zero_major_breaking_bumps_major(self) -> None:
        self.assertEqual(str(self.bump("0.4.9", ["fix!: x"]).version), "1.0.0")

    def test_highest_level_wins_regardless_of_order(self) -> None:
        titles = ["fix: a", "feat: b", "docs: c"]
        expected = "1.3.0"
        self.assertEqual(str(self.bump("1.2.3", titles).version), expected)
        self.assertEqual(str(self.bump("1.2.3", list(reversed(titles))).version), expected)

    def test_order_does_not_change_reported_commits(self) -> None:
        a = self.bump("1.0.0", ["fix: b", "feat: a", "fix(x): c"])
        b = self.bump("1.0.0", ["fix(x): c", "feat: a", "fix: b"])
        self.assertEqual(a.commits, b.commits)
        self.assertEqual([c.bump for c in a.commits][0], BumpKind.MINOR)

    def test_reported_commits_exclude_non_releasing(self) -> None:
        result = self.bump("1.0.0", ["docs: a", "fix: b"])
        self.assertEqual([c.description for c in result.commits], ["b"])

    def test_previous_recorded(self) -> None:
        result = self.bump("1.0.0", ["fix: a"])
        self.assertEqual(result.previous, SemVer(1, 0, 0))

    def test_accepts_semver_instance(self) -> None:
        self.assertEqual(str(self.bump(SemVer(2, 1, 0), ["fix: a"]).version), "2.1.1")

    def test_build_metadata_dropped(self) -> None:
        self.assertEqual(str(self.bump("1.0.0+abc", ["fix: a"]).version), "1.0.1")

    def test_huge_version_boundary(self) -> None:
        big = str(10**20) + ".0.0"
        self.assertEqual(str(self.bump(big, ["fix!: a"]).version), f"{10**20 + 1}.0.0")

    def test_prerelease_with_tag_first(self) -> None:
        self.assertEqual(str(self.bump("1.2.3", ["feat: a"], prerelease="rc").version), "1.3.0-rc.1")

    def test_prerelease_increments_same_line(self) -> None:
        result = self.bump("1.3.0-rc.1", ["feat: a"], prerelease="rc")
        self.assertEqual(str(result.version), "1.3.0-rc.2")

    def test_prerelease_new_tag_restarts_at_one(self) -> None:
        result = self.bump("1.3.0-rc.4", ["feat: a"], prerelease="beta")
        self.assertEqual(str(result.version), "1.3.0-beta.1")

    def test_prerelease_tag_change_on_same_core(self) -> None:
        result = self.bump("1.3.0-beta.4", ["feat: a"], prerelease="rc")
        self.assertEqual(str(result.version), "1.3.0-rc.1")

    def test_prerelease_number_not_recognised_restarts(self) -> None:
        self.assertEqual(
            str(self.bump("1.3.0-rc.x", ["feat: a"], prerelease="rc").version),
            "1.3.0-rc.1",
        )
        self.assertEqual(
            str(self.bump("1.3.0-rc.1.2", ["feat: a"], prerelease="rc").version),
            "1.3.0-rc.1",
        )

    def test_prerelease_number_leading_zero_not_recognised(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("1.3.0-rc.01")

    def test_prerelease_current_finalises_when_covered(self) -> None:
        self.assertEqual(str(self.bump("1.2.0-rc.1", ["fix: a"]).version), "1.2.0")
        self.assertEqual(str(self.bump("1.2.0-rc.1", ["feat: a"]).version), "1.2.0")
        self.assertEqual(str(self.bump("2.0.0-rc.1", ["feat!: a"]).version), "2.0.0")
        self.assertEqual(str(self.bump("2.0.0-rc.1", ["fix!: a"]).version), "2.0.0")
        self.assertEqual(str(self.bump("1.2.1-rc.1", ["fix: a"]).version), "1.2.1")

    def test_prerelease_current_not_covered_bumps_core(self) -> None:
        self.assertEqual(str(self.bump("1.2.1-rc.1", ["feat: a"]).version), "1.3.0")
        self.assertEqual(str(self.bump("1.2.1-rc.1", ["feat!: a"]).version), "2.0.0")
        self.assertEqual(str(self.bump("1.2.0-rc.1", ["feat!: a"]).version), "2.0.0")

    def test_prerelease_current_without_commits_finalises(self) -> None:
        self.assertEqual(str(self.bump("1.2.0-rc.3", []).version), "1.2.0")

    def test_prerelease_current_without_commits_with_tag_increments(self) -> None:
        result = self.bump("1.2.0-rc.3", [], prerelease="rc")
        self.assertEqual(str(result.version), "1.2.0-rc.4")

    def test_stable_current_without_commits_ignores_prerelease_tag(self) -> None:
        self.assertEqual(str(self.bump("1.2.0", [], prerelease="rc").version), "1.2.0")

    def test_breaking_footer_bumps_major(self) -> None:
        commit = Commit("fix: a", FOOTER)
        result = compute_next_version("1.0.0", [commit])
        self.assertEqual(str(result.version), "2.0.0")

    def test_invalid_prerelease_tag(self) -> None:
        for tag in ("", "1", "rc.1", "bad tag", "-rc"):
            with self.subTest(tag=tag):
                with self.assertRaises(SemverBumpError):
                    self.bump("1.0.0", ["fix: a"], prerelease=tag)

    def test_prerelease_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            self.bump("1.0.0", ["fix: a"], prerelease=1)

    def test_prerelease_none_means_release(self) -> None:
        self.assertEqual(str(self.bump("1.0.0", ["fix: a"], prerelease=None).version), "1.0.1")

    def test_invalid_current_string(self) -> None:
        with self.assertRaises(SemverBumpError):
            self.bump("v1.0.0", ["fix: a"])

    def test_current_wrong_type(self) -> None:
        for value in (None, 1, ["1.0.0"], (1, 0, 0)):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    compute_next_version(value, [])  # type: ignore[arg-type]

    def test_commits_must_be_sequence_not_str(self) -> None:
        with self.assertRaises(TypeError):
            compute_next_version("1.0.0", "fix: a")  # type: ignore[arg-type]

    def test_commits_none_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            compute_next_version("1.0.0", None)  # type: ignore[arg-type]

    def test_commits_wrong_element_type(self) -> None:
        with self.assertRaises(TypeError):
            compute_next_version("1.0.0", ["fix: a"])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            compute_next_version("1.0.0", [None])  # type: ignore[list-item]

    def test_commits_tuple_accepted(self) -> None:
        result = compute_next_version("1.0.0", (Commit("fix: a"),))
        self.assertEqual(str(result.version), "1.0.1")

    def test_malformed_commit_in_list_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            compute_next_version("1.0.0", [Commit("fix: a"), Commit("oops")])

    def test_results_are_frozen(self) -> None:
        result = compute_next_version("1.0.0", [Commit("fix: a")])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.bump = BumpKind.MAJOR  # type: ignore[misc]

    def test_deterministic_repeat(self) -> None:
        commits = [Commit("feat(a): x"), Commit("fix: y", FOOTER)]
        first = compute_next_version("1.0.0", commits)
        second = compute_next_version("1.0.0", commits)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
