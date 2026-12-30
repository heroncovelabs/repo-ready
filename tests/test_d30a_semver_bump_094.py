import dataclasses
import unittest

from repo_ready.d30a_semver_bump_094 import (
    BumpResult,
    ConventionalCommit,
    SemVer,
    SemverBumpError,
    compute_next_version,
    parse_commit_message,
    parse_version,
)

BREAK_FOOTER = "BREAKING" + " CHANGE: " + "drop py3.8"


class TestParseVersion(unittest.TestCase):
    def test_plain_version(self) -> None:
        self.assertEqual(parse_version("1.2.3"), SemVer(1, 2, 3))

    def test_zero_version(self) -> None:
        self.assertEqual(parse_version("0.0.0"), SemVer(0, 0, 0))

    def test_prerelease_and_build(self) -> None:
        v = parse_version("1.0.0-rc.1.alpha-2+build.5")
        self.assertEqual(v.prerelease, ("rc", "1", "alpha-2"))
        self.assertEqual(v.build, ("build", "5"))

    def test_huge_numbers_are_exact(self) -> None:
        big = 10**30
        self.assertEqual(parse_version(f"{big}.0.0").major, big)

    def test_str_round_trip(self) -> None:
        for text in ["1.2.3", "1.2.3-rc.1", "1.2.3+b.1", "1.2.3-rc.1+b.1"]:
            self.assertEqual(str(parse_version(text)), text)

    def test_rejects_leading_zero(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("01.2.3")

    def test_rejects_leading_zero_in_prerelease_number(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("1.2.3-rc.01")

    def test_rejects_missing_patch(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("1.2")

    def test_rejects_v_prefix_and_whitespace(self) -> None:
        for text in ["v1.2.3", " 1.2.3", "1.2.3 ", "1.2.3\n"]:
            with self.assertRaises(SemverBumpError, msg=text):
                parse_version(text)

    def test_rejects_empty_string(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_version("")

    def test_rejects_non_str(self) -> None:
        for bad in [None, 123, b"1.2.3", ("1", "2", "3")]:
            with self.assertRaises(TypeError, msg=repr(bad)):
                parse_version(bad)  # type: ignore[arg-type]


class TestSemVerDataclass(unittest.TestCase):
    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            SemVer(1, 0, 0).major = 2  # type: ignore[misc]

    def test_rejects_bool_component(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(True, 0, 0)  # type: ignore[arg-type]

    def test_rejects_negative_component(self) -> None:
        with self.assertRaises(SemverBumpError):
            SemVer(-1, 0, 0)

    def test_rejects_float_component(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1.0, 0, 0)  # type: ignore[arg-type]

    def test_rejects_list_prerelease(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1, 0, 0, ["rc"])  # type: ignore[arg-type]

    def test_rejects_invalid_prerelease_identifier(self) -> None:
        with self.assertRaises(SemverBumpError):
            SemVer(1, 0, 0, ("rc.1",))

    def test_rejects_invalid_build_identifier(self) -> None:
        with self.assertRaises(SemverBumpError):
            SemVer(1, 0, 0, (), ("",))

    def test_rejects_non_str_identifier(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1, 0, 0, (1,))  # type: ignore[arg-type]

    def test_core_property(self) -> None:
        self.assertEqual(SemVer(1, 2, 3, ("rc", "1")).core, (1, 2, 3))


class TestParseCommitMessage(unittest.TestCase):
    def test_feat(self) -> None:
        c = parse_commit_message("feat: add thing")
        self.assertEqual(c, ConventionalCommit("feat", None, "add thing", False, "minor"))

    def test_fix_with_scope(self) -> None:
        c = parse_commit_message("fix(parser/core): handle empty")
        self.assertEqual(c.scope, "parser/core")
        self.assertEqual(c.level, "patch")

    def test_perf_is_patch(self) -> None:
        self.assertEqual(parse_commit_message("perf: faster").level, "patch")

    def test_non_bumping_types(self) -> None:
        for t in ["build", "chore", "ci", "docs", "refactor", "revert", "style", "test"]:
            c = parse_commit_message(f"{t}: something")
            self.assertEqual(c.level, "none", msg=t)
            self.assertFalse(c.breaking, msg=t)

    def test_bang_marks_breaking_for_any_type(self) -> None:
        c = parse_commit_message("chore(ci)!: drop old runner")
        self.assertTrue(c.breaking)
        self.assertEqual(c.level, "major")

    def test_breaking_change_footer(self) -> None:
        c = parse_commit_message("docs: rewrite\n\nbody text\n" + BREAK_FOOTER)
        self.assertTrue(c.breaking)
        self.assertEqual(c.level, "major")

    def test_breaking_change_footer_hyphen(self) -> None:
        msg = "fix: x\n\nBREAKING-CHANGE: changed output"
        self.assertEqual(parse_commit_message(msg).level, "major")

    def test_breaking_footer_must_start_line(self) -> None:
        msg = "fix: x\n\nnot a BREAKING CHANGE: inline"
        self.assertEqual(parse_commit_message(msg).level, "patch")

    def test_breaking_footer_needs_text(self) -> None:
        msg = "fix: x\n\nBREAKING CHANGE: "
        self.assertEqual(parse_commit_message(msg).level, "patch")

    def test_bang_with_breaking_footer_is_still_major(self) -> None:
        self.assertEqual(parse_commit_message("feat!: y\n\n" + BREAK_FOOTER).level, "major")

    def test_unknown_type_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_message("wip: stuff")

    def test_uppercase_type_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_message("FEAT: stuff")

    def test_missing_colon_space_rejected(self) -> None:
        for bad in ["feat:add", "feat add", "feat:  two spaces", "feat: "]:
            with self.assertRaises(SemverBumpError, msg=bad):
                parse_commit_message(bad)

    def test_trailing_space_in_description_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_message("feat: text ")

    def test_empty_scope_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_message("feat(): text")

    def test_empty_message_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_message("")

    def test_carriage_return_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_message("feat: a\r\n")

    def test_non_str_rejected(self) -> None:
        for bad in [None, 1, b"feat: x", ["feat: x"]]:
            with self.assertRaises(TypeError, msg=repr(bad)):
                parse_commit_message(bad)  # type: ignore[arg-type]


class TestComputeNextVersion(unittest.TestCase):
    def test_empty_messages_no_bump(self) -> None:
        r = compute_next_version("1.2.3", [])
        self.assertIsInstance(r, BumpResult)
        self.assertEqual(r.level, "none")
        self.assertEqual(r.next, SemVer(1, 2, 3))
        self.assertEqual(r.commits, ())

    def test_only_non_bumping_no_change(self) -> None:
        r = compute_next_version("1.2.3", ["docs: a", "chore: b"])
        self.assertEqual(r.level, "none")
        self.assertEqual(str(r.next), "1.2.3")
        self.assertEqual(len(r.commits), 2)

    def test_patch(self) -> None:
        r = compute_next_version("1.2.3", ["fix: a"])
        self.assertEqual(str(r.next), "1.2.4")
        self.assertEqual(r.level, "patch")

    def test_minor_resets_patch(self) -> None:
        self.assertEqual(str(compute_next_version("1.2.3", ["feat: a"]).next), "1.3.0")

    def test_major_resets_minor_and_patch(self) -> None:
        self.assertEqual(str(compute_next_version("1.2.3", ["feat!: a"]).next), "2.0.0")

    def test_strongest_level_wins(self) -> None:
        msgs = ["fix: a", "feat: b", "perf: c", "docs: d"]
        r = compute_next_version("1.2.3", msgs)
        self.assertEqual(r.level, "minor")
        self.assertEqual(str(r.next), "1.3.0")

    def test_breaking_beats_feat(self) -> None:
        r = compute_next_version("1.2.3", ["feat: a", "fix: b\n\n" + BREAK_FOOTER])
        self.assertEqual(str(r.next), "2.0.0")

    def test_order_independent(self) -> None:
        msgs = ["fix(a): x", "feat: y", "docs: z", "fix: w"]
        forward = compute_next_version("0.1.0", msgs)
        backward = compute_next_version("0.1.0", list(reversed(msgs)))
        self.assertEqual(forward, backward)

    def test_commits_sorted_deterministically(self) -> None:
        r = compute_next_version("0.1.0", ["docs: b", "fix(z): a", "feat: c", "fix: a"])
        self.assertEqual(
            [(c.level, c.type, c.scope, c.description) for c in r.commits],
            [
                ("minor", "feat", None, "c"),
                ("patch", "fix", None, "a"),
                ("patch", "fix", "z", "a"),
                ("none", "docs", None, "b"),
            ],
        )

    def test_boundary_zero_version(self) -> None:
        self.assertEqual(str(compute_next_version("0.0.0", ["fix: a"]).next), "0.0.1")

    def test_boundary_large_version(self) -> None:
        big = 10**20
        r = compute_next_version(f"{big}.9.9", ["feat!: a"])
        self.assertEqual(r.next.major, big + 1)

    def test_accepts_semver_instance(self) -> None:
        r = compute_next_version(SemVer(1, 0, 0), ["fix: a"])
        self.assertEqual(str(r.next), "1.0.1")
        self.assertEqual(r.current, SemVer(1, 0, 0))

    def test_build_metadata_dropped_on_bump(self) -> None:
        self.assertEqual(str(compute_next_version("1.0.0+abc", ["fix: a"]).next), "1.0.1")

    def test_build_metadata_kept_without_bump(self) -> None:
        self.assertEqual(str(compute_next_version("1.0.0+abc", []).next), "1.0.0+abc")

    def test_accepts_tuple_messages(self) -> None:
        self.assertEqual(str(compute_next_version("1.0.0", ("fix: a",)).next), "1.0.1")

    def test_result_is_frozen(self) -> None:
        r = compute_next_version("1.0.0", [])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            r.level = "major"  # type: ignore[misc]


class TestPrereleaseHandling(unittest.TestCase):
    def test_release_pending_patch(self) -> None:
        self.assertEqual(str(compute_next_version("1.2.3-rc.1", ["fix: a"]).next), "1.2.3")

    def test_release_pending_minor_with_zero_patch(self) -> None:
        self.assertEqual(str(compute_next_version("1.2.0-rc.1", ["feat: a"]).next), "1.2.0")

    def test_minor_after_pending_minor_with_patch(self) -> None:
        self.assertEqual(str(compute_next_version("1.2.1-rc.1", ["feat: a"]).next), "1.3.0")

    def test_release_pending_major_from_1_0_0(self) -> None:
        self.assertEqual(str(compute_next_version("1.0.0-rc.1", ["feat!: a"]).next), "1.0.0")

    def test_major_after_pending_major_with_minor(self) -> None:
        self.assertEqual(str(compute_next_version("1.1.0-rc.1", ["feat!: a"]).next), "2.0.0")

    def test_no_bump_keeps_prerelease(self) -> None:
        r = compute_next_version("1.2.3-rc.1", ["docs: a"])
        self.assertEqual(str(r.next), "1.2.3-rc.1")

    def test_new_prerelease_identifier(self) -> None:
        r = compute_next_version("1.2.3", ["feat: a"], prerelease="rc")
        self.assertEqual(str(r.next), "1.3.0-rc.1")

    def test_prerelease_counter_increments_same_core(self) -> None:
        r = compute_next_version("1.3.0-rc.1", ["fix: a"], prerelease="rc")
        self.assertEqual(str(r.next), "1.3.0-rc.2")

    def test_prerelease_counter_resets_on_new_core(self) -> None:
        r = compute_next_version("1.3.1-rc.4", ["feat: a"], prerelease="rc")
        self.assertEqual(str(r.next), "1.4.0-rc.1")

    def test_prerelease_counter_continues_when_pending_core_kept(self) -> None:
        r = compute_next_version("1.3.0-rc.4", ["feat: a"], prerelease="rc")
        self.assertEqual(str(r.next), "1.3.0-rc.5")

    def test_prerelease_different_identifier_starts_at_one(self) -> None:
        r = compute_next_version("1.3.0-rc.4", ["fix: a"], prerelease="beta")
        self.assertEqual(str(r.next), "1.3.0-beta.1")

    def test_prerelease_counter_from_zero(self) -> None:
        r = compute_next_version("1.3.0-rc.0", ["fix: a"], prerelease="rc")
        self.assertEqual(str(r.next), "1.3.0-rc.1")

    def test_prerelease_ignored_without_bump(self) -> None:
        r = compute_next_version("1.0.0", ["docs: a"], prerelease="rc")
        self.assertEqual(str(r.next), "1.0.0")

    def test_invalid_prerelease_identifier(self) -> None:
        for bad in ["", "1", "01", "rc.1", "r c", "rc+x"]:
            with self.assertRaises(SemverBumpError, msg=repr(bad)):
                compute_next_version("1.0.0", ["fix: a"], prerelease=bad)

    def test_prerelease_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            compute_next_version("1.0.0", ["fix: a"], prerelease=1)  # type: ignore[arg-type]

    def test_prerelease_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            compute_next_version("1.0.0", ["fix: a"], "rc")  # type: ignore[misc]


class TestInvalidInputs(unittest.TestCase):
    def test_current_wrong_type(self) -> None:
        for bad in [None, 1, (1, 0, 0)]:
            with self.assertRaises(TypeError, msg=repr(bad)):
                compute_next_version(bad, [])  # type: ignore[arg-type]

    def test_current_malformed(self) -> None:
        with self.assertRaises(SemverBumpError):
            compute_next_version("1.0", [])

    def test_messages_must_be_list_or_tuple(self) -> None:
        for bad in [None, "feat: a", b"feat: a", {"feat: a"}, iter(["feat: a"])]:
            with self.assertRaises(TypeError, msg=repr(bad)):
                compute_next_version("1.0.0", bad)  # type: ignore[arg-type]

    def test_non_str_record_rejected_even_if_not_bumping(self) -> None:
        with self.assertRaises(TypeError):
            compute_next_version("1.0.0", ["docs: a", ["fix: nested"]])  # type: ignore[list-item]

    def test_none_record_rejected(self) -> None:
        with self.assertRaises(TypeError):
            compute_next_version("1.0.0", ["fix: a", None])  # type: ignore[list-item]

    def test_bad_record_rejected_in_any_position(self) -> None:
        with self.assertRaises(SemverBumpError):
            compute_next_version("1.0.0", ["fix: a", "junk", "feat: b"])

    def test_empty_record_rejected(self) -> None:
        with self.assertRaises(SemverBumpError):
            compute_next_version("1.0.0", ["fix: a", ""])

    def test_unhashable_record_rejected_cleanly(self) -> None:
        with self.assertRaises(TypeError):
            compute_next_version("1.0.0", [{"type": "fix"}])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
