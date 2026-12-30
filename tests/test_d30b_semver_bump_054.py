import dataclasses
import itertools
import unittest

from repo_ready.d30b_semver_bump_054 import (
    BumpLevel,
    ConventionalCommit,
    Version,
    analyze_commits,
    compare_versions,
    next_version,
    parse_commit_title,
    parse_version,
)


def v(text: str) -> Version:
    return parse_version(text)


class TestParseVersion(unittest.TestCase):
    def test_core_only(self) -> None:
        self.assertEqual(parse_version("1.2.3"), Version(1, 2, 3))

    def test_zero_and_large_numbers(self) -> None:
        self.assertEqual(parse_version("0.0.0"), Version(0, 0, 0))
        big = 2**64
        self.assertEqual(parse_version(f"{big}.0.1"), Version(big, 0, 1))

    def test_prerelease_and_build(self) -> None:
        version = parse_version("1.0.0-alpha.1.0a-x+build.007.sha-1")
        self.assertEqual(version.prerelease, ("alpha", "1", "0a-x"))
        self.assertEqual(version.build, ("build", "007", "sha-1"))
        self.assertTrue(version.is_prerelease)
        self.assertEqual(version.core, Version(1, 0, 0))

    def test_round_trip(self) -> None:
        for text in ("0.1.0", "1.2.3-rc.1", "1.2.3+meta", "10.20.30-beta.2+exp.sha.5114f85"):
            with self.subTest(text=text):
                self.assertEqual(str(parse_version(text)), text)

    def test_rejects_malformed(self) -> None:
        bad = [
            "",
            "1",
            "1.2",
            "1.2.3.4",
            "v1.2.3",
            " 1.2.3",
            "1.2.3 ",
            "1.2.3\n",
            "01.2.3",
            "1.02.3",
            "1.2.03",
            "-1.2.3",
            "1.2.3-",
            "1.2.3+",
            "1.2.3-rc..1",
            "1.2.3-rc.",
            "1.2.3-.rc",
            "1.2.3-01",
            "1.2.3-rc.01",
            "1.2.3+a..b",
            "1.2.3-rc_1",
            "1.2.3+meta+more",
            "a.b.c",
            chr(0xFF11) + ".2.3",
        ]
        for text in bad:
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_version(text)

    def test_rejects_non_string(self) -> None:
        for value in (None, 1, b"1.2.3", Version(1, 2, 3)):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_version(value)  # type: ignore[arg-type]

    def test_version_constructor_validates(self) -> None:
        bad = [
            (-1, 0, 0),
            (0, -1, 0),
            (0, 0, -1),
            (True, 0, 0),
            (1.0, 0, 0),
            ("1", 0, 0),
            (1, 0, 0, ("01",)),
            (1, 0, 0, ("",)),
            (1, 0, 0, ["rc"]),
            (1, 0, 0, (), ("a b",)),
            (1, 0, 0, (), (1,)),
        ]
        for args in bad:
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    Version(*args)  # type: ignore[arg-type]

    def test_version_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            Version(1, 0, 0).major = 2  # type: ignore[misc]


class TestCompareVersions(unittest.TestCase):
    def test_spec_precedence_chain(self) -> None:
        chain = [
            "1.0.0-alpha",
            "1.0.0-alpha.1",
            "1.0.0-alpha.beta",
            "1.0.0-beta",
            "1.0.0-beta.2",
            "1.0.0-beta.11",
            "1.0.0-rc.1",
            "1.0.0",
            "1.0.1",
            "1.1.0",
            "2.0.0",
        ]
        for lower, higher in itertools.combinations(chain, 2):
            with self.subTest(lower=lower, higher=higher):
                self.assertEqual(compare_versions(v(lower), v(higher)), -1)
                self.assertEqual(compare_versions(v(higher), v(lower)), 1)

    def test_build_metadata_ignored(self) -> None:
        self.assertEqual(compare_versions(v("1.0.0+a"), v("1.0.0+b")), 0)
        self.assertEqual(compare_versions(v("1.0.0-rc.1+a"), v("1.0.0-rc.1")), 0)


class TestParseCommitTitle(unittest.TestCase):
    def test_plain(self) -> None:
        self.assertEqual(
            parse_commit_title("feat: add login"),
            ConventionalCommit("feat", None, False, "add login"),
        )

    def test_scope_and_breaking(self) -> None:
        commit = parse_commit_title("refactor(api/v2.core)!: drop legacy endpoints")
        self.assertEqual(commit.type, "refactor")
        self.assertEqual(commit.scope, "api/v2.core")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.level, BumpLevel.MAJOR)

    def test_levels(self) -> None:
        cases = {
            "feat: x": BumpLevel.MINOR,
            "fix: x": BumpLevel.PATCH,
            "perf(db): x": BumpLevel.PATCH,
            "docs: x": BumpLevel.NONE,
            "chore(deps): x": BumpLevel.NONE,
            "build-system: x": BumpLevel.NONE,
            "docs!: x": BumpLevel.MAJOR,
            "fix(core)!: x": BumpLevel.MAJOR,
        }
        for title, level in cases.items():
            with self.subTest(title=title):
                self.assertEqual(parse_commit_title(title).level, level)

    def test_description_may_contain_punctuation(self) -> None:
        commit = parse_commit_title("fix: handle a: b (c) [d] — ünïcode")
        self.assertEqual(commit.description, "handle a: b (c) [d] — ünïcode")

    def test_rejects_malformed(self) -> None:
        bad = [
            "",
            "feat",
            "feat:",
            "feat: ",
            "feat:add",
            "feat:  add",
            "feat : add",
            " feat: add",
            "feat: add ",
            "feat: add\n",
            "feat: add\nbody",
            "feat: add\ttab",
            "feat: add\x85body",
            "feat: add" + chr(0x2028) + "body",
            "feat: add\xa0",
            "feat: " + chr(0x3000) + "add",
            "Feat: add",
            "FEAT: add",
            "1feat: add",
            "feat-: add",
            "feat--x: add",
            "feat(): add",
            "feat( api): add",
            "feat(api: add",
            "feat(a)(b): add",
            "feat!!: add",
            "feat!(api): add",
            "(api): add",
            "!: add",
            "Merge branch 'main'",
        ]
        for title in bad:
            with self.subTest(title=title):
                with self.assertRaises(ValueError):
                    parse_commit_title(title)

    def test_rejects_non_string(self) -> None:
        for value in (None, 3, b"feat: x"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_commit_title(value)  # type: ignore[arg-type]


class TestAnalyzeCommits(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(analyze_commits([]), BumpLevel.NONE)
        self.assertEqual(analyze_commits(iter(())), BumpLevel.NONE)

    def test_highest_wins_regardless_of_order(self) -> None:
        titles = ["docs: a", "fix: b", "feat: c", "chore: d"]
        for perm in itertools.permutations(titles):
            with self.subTest(perm=perm):
                self.assertEqual(analyze_commits(perm), BumpLevel.MINOR)

    def test_generator_input(self) -> None:
        self.assertEqual(analyze_commits(t for t in ["fix: a", "feat!: b"]), BumpLevel.MAJOR)

    def test_malformed_record_reports_index(self) -> None:
        with self.assertRaisesRegex(ValueError, r"^titles\[1\]: invalid conventional commit"):
            analyze_commits(["fix: a", "oops", "feat: b"])

    def test_non_string_record(self) -> None:
        with self.assertRaises(TypeError):
            analyze_commits(["fix: a", None])  # type: ignore[list-item]

    def test_rejects_single_string(self) -> None:
        for value in ("fix: a", b"fix: a"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    analyze_commits(value)  # type: ignore[arg-type]


class TestNextVersionStable(unittest.TestCase):
    def check(self, current: str, titles: list[str], expected: str) -> None:
        self.assertEqual(str(next_version(current, titles)), expected)

    def test_basic_bumps(self) -> None:
        self.check("1.2.3", ["fix: a"], "1.2.4")
        self.check("1.2.3", ["feat: a"], "1.3.0")
        self.check("1.2.3", ["feat!: a"], "2.0.0")
        self.check("0.0.0", ["fix: a"], "0.0.1")
        self.check("0.9.9", ["feat: a"], "0.10.0")
        self.check("0.1.0", ["fix!: a"], "1.0.0")

    def test_no_releasable_commits_returns_current(self) -> None:
        current = v("1.2.3-rc.1+meta")
        self.assertIs(next_version(current, []), current)
        self.assertIs(next_version(current, ["docs: a", "chore: b"]), current)
        self.assertIs(next_version(current, [], prerelease="rc"), current)

    def test_accepts_version_instance(self) -> None:
        self.assertEqual(next_version(Version(1, 0, 0), ["fix: a"]), Version(1, 0, 1))

    def test_build_metadata_dropped(self) -> None:
        self.check("1.2.3+build.5", ["fix: a"], "1.2.4")

    def test_large_numbers(self) -> None:
        big = 2**63 - 1
        self.check(f"{big}.{big}.{big}", ["fix: a"], f"{big}.{big}.{big + 1}")

    def test_finalize_prerelease_when_base_covers_bump(self) -> None:
        self.check("1.2.3-rc.1", ["fix: a"], "1.2.3")
        self.check("1.2.0-rc.1", ["feat: a"], "1.2.0")
        self.check("2.0.0-rc.1", ["feat!: a"], "2.0.0")
        self.check("2.0.0-rc.1", ["fix: a"], "2.0.0")

    def test_bump_prerelease_base_when_not_covered(self) -> None:
        self.check("1.2.3-rc.1", ["feat: a"], "1.3.0")
        self.check("1.2.0-rc.1", ["feat!: a"], "2.0.0")
        self.check("1.0.1-beta", ["feat!: a"], "2.0.0")

    def test_deterministic_across_orderings(self) -> None:
        titles = ["fix: a", "feat(ui): b", "docs: c"]
        results = {str(next_version("1.4.2", p)) for p in itertools.permutations(titles)}
        self.assertEqual(results, {"1.5.0"})


class TestNextVersionPrerelease(unittest.TestCase):
    def check(self, current: str, titles: list[str], channel: str, expected: str) -> None:
        self.assertEqual(str(next_version(current, titles, prerelease=channel)), expected)

    def test_start_prerelease_from_stable(self) -> None:
        self.check("1.2.3", ["fix: a"], "rc", "1.2.4-rc.1")
        self.check("1.2.3", ["feat: a"], "beta", "1.3.0-beta.1")
        self.check("1.2.3", ["feat!: a"], "alpha", "2.0.0-alpha.1")

    def test_increment_same_channel(self) -> None:
        self.check("1.3.0-rc.1", ["fix: a"], "rc", "1.3.0-rc.2")
        self.check("1.3.0-rc.9", ["feat: a"], "rc", "1.3.0-rc.10")
        self.check("2.0.0-rc.3", ["feat!: a"], "rc", "2.0.0-rc.4")

    def test_new_base_restarts_counter(self) -> None:
        self.check("1.2.3-rc.4", ["feat: a"], "rc", "1.3.0-rc.1")
        self.check("1.3.0-rc.4", ["feat!: a"], "rc", "2.0.0-rc.1")

    def test_promote_to_later_channel(self) -> None:
        self.check("1.3.0-alpha.5", ["fix: a"], "beta", "1.3.0-beta.1")
        self.check("1.3.0-beta.2", ["fix: a"], "rc", "1.3.0-rc.1")

    def test_non_counter_prerelease_shapes(self) -> None:
        self.check("1.3.0-rc", ["fix: a"], "rc", "1.3.0-rc.1")
        self.check("1.3.0-0", ["fix: a"], "rc", "1.3.0-rc.1")

    def test_channel_moving_backwards_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "would not be greater"):
            next_version("1.3.0-rc.1", ["fix: a"], prerelease="beta")
        with self.assertRaisesRegex(ValueError, "would not be greater"):
            next_version("1.3.0-rc.x", ["fix: a"], prerelease="rc")
        with self.assertRaisesRegex(ValueError, "would not be greater"):
            next_version("1.3.0-rc.1.1", ["fix: a"], prerelease="rc")

    def test_invalid_channel(self) -> None:
        for channel in ("", "1", "01", "rc.1", "rc ", " rc", "rc\n", "r_c", "rc+1", "ü"):
            with self.subTest(channel=channel):
                with self.assertRaises(ValueError):
                    next_version("1.0.0", ["fix: a"], prerelease=channel)

    def test_invalid_channel_type(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["fix: a"], prerelease=1)  # type: ignore[arg-type]


class TestNextVersionErrors(unittest.TestCase):
    def test_invalid_current(self) -> None:
        for current in ("", "1.2", "v1.2.3", "1.2.3\n"):
            with self.subTest(current=current):
                with self.assertRaises(ValueError):
                    next_version(current, ["fix: a"])

    def test_invalid_current_type(self) -> None:
        for current in (None, 1, (1, 2, 3)):
            with self.subTest(current=current):
                with self.assertRaises(TypeError):
                    next_version(current, ["fix: a"])  # type: ignore[arg-type]

    def test_malformed_title(self) -> None:
        with self.assertRaisesRegex(ValueError, r"titles\[0\]"):
            next_version("1.0.0", ["not conventional"])

    def test_titles_as_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            next_version("1.0.0", "fix: a")


if __name__ == "__main__":
    unittest.main()
