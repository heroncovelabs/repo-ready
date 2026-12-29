import unittest

from repo_ready.d29a_semver_bump_184 import (
    BumpLevel,
    ConventionalCommit,
    SemVer,
    commit_bump_level,
    next_version,
    parse_commit_message,
    parse_version,
)


class ParseVersionTests(unittest.TestCase):
    def test_parses_core_prerelease_and_ignores_build(self):
        v = parse_version("1.2.3-rc.1.x-y+build.5")
        self.assertEqual(v, SemVer(1, 2, 3, ("rc", "1", "x-y")))
        self.assertEqual(str(v), "1.2.3-rc.1.x-y")

    def test_zero_version_is_valid(self):
        self.assertEqual(str(parse_version("0.0.0")), "0.0.0")

    def test_large_numbers(self):
        self.assertEqual(parse_version("10.20.300").patch, 300)

    def test_rejects_malformed(self):
        for text in ["", "1.2", "1.2.3.4", "01.2.3", "1.02.3", "v1.2.3", " 1.2.3", "1.2.3\n",
                     "1.2.3-01", "1.2.3-", "1.2.3-rc..1", "-1.2.3", "a.b.c"]:
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_version(text)

    def test_rejects_non_str(self):
        for value in [None, 1, (1, 2, 3)]:
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_version(value)


class SemVerValidationTests(unittest.TestCase):
    def test_str_formats_release(self):
        self.assertEqual(str(SemVer(2, 0, 1)), "2.0.1")

    def test_rejects_negative(self):
        with self.assertRaises(ValueError):
            SemVer(-1, 0, 0)

    def test_rejects_bool_and_non_int(self):
        with self.assertRaises(TypeError):
            SemVer(True, 0, 0)
        with self.assertRaises(TypeError):
            SemVer(1, "0", 0)

    def test_rejects_list_prerelease(self):
        with self.assertRaises(TypeError):
            SemVer(1, 0, 0, ["rc"])

    def test_rejects_bad_prerelease_identifier(self):
        for ident in ["", "01", "a b", "rc.1"]:
            with self.subTest(ident=ident):
                with self.assertRaises(ValueError):
                    SemVer(1, 0, 0, (ident,))


class ParseCommitMessageTests(unittest.TestCase):
    def test_plain_title(self):
        c = parse_commit_message("feat(api): add endpoint")
        self.assertEqual(c, ConventionalCommit("feat", "add endpoint", "api", False))

    def test_no_scope(self):
        c = parse_commit_message("fix: handle null")
        self.assertIsNone(c.scope)
        self.assertEqual(c.type, "fix")

    def test_type_is_lowercased(self):
        self.assertEqual(parse_commit_message("FEAT: x").type, "feat")

    def test_bang_marks_breaking(self):
        c = parse_commit_message("refactor(core)!: drop old api")
        self.assertTrue(c.breaking)

    def test_footer_marks_breaking(self):
        for footer in ["BREAKING CHANGE: gone", "BREAKING-CHANGE: gone"]:
            with self.subTest(footer=footer):
                msg = f"fix: thing\n\nlonger body\n{footer}"
                self.assertTrue(parse_commit_message(msg).breaking)

    def test_footer_in_title_is_not_a_footer(self):
        self.assertFalse(parse_commit_message("fix: BREAKING CHANGE: x").breaking)

    def test_leading_blank_lines_and_trailing_spaces_ignored(self):
        c = parse_commit_message("\n\nfeat: hi   \n")
        self.assertEqual(c.description, "hi")

    def test_rejects_empty(self):
        for msg in ["", "   \n  "]:
            with self.subTest(msg=msg):
                with self.assertRaises(ValueError):
                    parse_commit_message(msg)

    def test_rejects_malformed_titles(self):
        for msg in ["just words", "feat add x", "feat:x", "feat(): x", "feat: ", "1feat: x",
                    "feat(a)(b): x", "fix(a: x"]:
            with self.subTest(msg=msg):
                with self.assertRaises(ValueError):
                    parse_commit_message(msg)

    def test_rejects_non_str(self):
        with self.assertRaises(TypeError):
            parse_commit_message(None)


class CommitBumpLevelTests(unittest.TestCase):
    def test_mapping(self):
        cases = {
            "feat": BumpLevel.MINOR,
            "fix": BumpLevel.PATCH,
            "perf": BumpLevel.PATCH,
            "revert": BumpLevel.PATCH,
            "docs": BumpLevel.NONE,
            "chore": BumpLevel.NONE,
            "unknown": BumpLevel.NONE,
        }
        for ctype, level in cases.items():
            with self.subTest(ctype=ctype):
                self.assertIs(commit_bump_level(ConventionalCommit(ctype, "x")), level)

    def test_breaking_overrides_type(self):
        self.assertIs(commit_bump_level(ConventionalCommit("docs", "x", breaking=True)), BumpLevel.MAJOR)

    def test_rejects_non_commit(self):
        with self.assertRaises(TypeError):
            commit_bump_level("feat: x")

    def test_levels_are_ordered(self):
        self.assertLess(BumpLevel.NONE, BumpLevel.PATCH)
        self.assertLess(BumpLevel.PATCH, BumpLevel.MINOR)
        self.assertLess(BumpLevel.MINOR, BumpLevel.MAJOR)


class NextVersionTests(unittest.TestCase):
    def test_patch_minor_major(self):
        self.assertEqual(str(next_version("1.2.3", ["fix: a"])), "1.2.4")
        self.assertEqual(str(next_version("1.2.3", ["feat: a", "fix: b"])), "1.3.0")
        self.assertEqual(str(next_version("1.2.3", ["feat: a", "feat!: b"])), "2.0.0")

    def test_perf_and_revert_are_patch(self):
        self.assertEqual(str(next_version("1.0.0", ["perf: x"])), "1.0.1")
        self.assertEqual(str(next_version("1.0.0", ["revert: x"])), "1.0.1")

    def test_no_releasable_commits_returns_current(self):
        self.assertEqual(str(next_version("1.2.3", ["docs: x", "chore: y"])), "1.2.3")

    def test_empty_messages_returns_current(self):
        self.assertEqual(next_version("1.2.3", []), SemVer(1, 2, 3))

    def test_accepts_semver_instance(self):
        self.assertEqual(str(next_version(SemVer(0, 1, 0), ["fix: x"])), "0.1.1")

    def test_order_independent(self):
        msgs = ["fix: a", "feat: b", "docs: c", "feat!: d"]
        self.assertEqual(next_version("1.0.0", msgs), next_version("1.0.0", reversed(msgs)))

    def test_accepts_generator(self):
        gen = (m for m in ["feat: a"])
        self.assertEqual(str(next_version("1.0.0", gen)), "1.1.0")

    def test_build_metadata_dropped(self):
        self.assertEqual(str(next_version("1.0.0+build.9", ["fix: a"])), "1.0.1")

    def test_release_from_prerelease_patch_promotes_core(self):
        self.assertEqual(str(next_version("1.2.0-rc.1", ["fix: a"])), "1.2.0")

    def test_release_from_prerelease_minor_bumps(self):
        self.assertEqual(str(next_version("1.2.0-rc.1", ["feat: a"])), "1.3.0")
        self.assertEqual(str(next_version("1.2.0-rc.1", ["feat!: a"])), "2.0.0")

    def test_prerelease_starts_train(self):
        self.assertEqual(str(next_version("1.2.3", ["feat: a"], prerelease="rc")), "1.3.0-rc.1")
        self.assertEqual(str(next_version("1.2.3", ["fix: a"], prerelease="beta")), "1.2.4-beta.1")

    def test_prerelease_increments_counter_for_same_target(self):
        self.assertEqual(str(next_version("1.3.0-rc.1", ["fix: a"], prerelease="rc")), "1.3.0-rc.2")
        self.assertEqual(str(next_version("1.3.0-rc.9", ["fix: a"], prerelease="rc")), "1.3.0-rc.10")

    def test_prerelease_tag_change_resets_counter(self):
        self.assertEqual(str(next_version("1.3.0-rc.4", ["fix: a"], prerelease="beta")), "1.3.0-beta.1")

    def test_prerelease_minor_bump_moves_to_new_core(self):
        self.assertEqual(str(next_version("1.3.0-rc.1", ["feat: a"], prerelease="rc")), "1.4.0-rc.1")

    def test_prerelease_without_bump_returns_current(self):
        self.assertEqual(str(next_version("1.3.0-rc.1", ["docs: x"], prerelease="rc")), "1.3.0-rc.1")

    def test_prerelease_patch_on_prerelease_stays_on_train(self):
        self.assertEqual(str(next_version("1.2.1-rc.1", ["fix: a"], prerelease="rc")), "1.2.1-rc.2")

    def test_prerelease_counter_only_when_numeric_last(self):
        self.assertEqual(str(next_version("1.3.0-rc", ["fix: a"], prerelease="rc")), "1.3.0-rc.1")

    def test_invalid_prerelease_tags(self):
        for tag in ["", "1", "rc.1", "a b", "01x!"]:
            with self.subTest(tag=tag):
                with self.assertRaises(ValueError):
                    next_version("1.0.0", ["fix: a"], prerelease=tag)
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["fix: a"], prerelease=3)

    def test_rejects_single_string_messages(self):
        with self.assertRaises(TypeError):
            next_version("1.0.0", "fix: a")
        with self.assertRaises(TypeError):
            next_version("1.0.0", b"fix: a")

    def test_rejects_non_iterable_messages(self):
        with self.assertRaises(TypeError):
            next_version("1.0.0", None)

    def test_rejects_malformed_message_in_batch(self):
        with self.assertRaises(ValueError):
            next_version("1.0.0", ["fix: a", "not a commit"])
        with self.assertRaises(ValueError):
            next_version("1.0.0", ["fix: a", ""])
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["fix: a", None])

    def test_rejects_invalid_current(self):
        with self.assertRaises(ValueError):
            next_version("1.2", ["fix: a"])
        with self.assertRaises(TypeError):
            next_version(None, ["fix: a"])


if __name__ == "__main__":
    unittest.main()
