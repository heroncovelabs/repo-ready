import dataclasses
import unittest

from repo_ready.d30b_semver_bump_174 import (
    BumpLevel,
    BumpResult,
    ConventionalCommit,
    Version,
    bump_level,
    next_version,
    parse_commit_title,
    parse_version,
)


def bump(current: str, *titles: str, **kwargs: object) -> str:
    return str(next_version(current, list(titles), **kwargs).next)  # type: ignore[arg-type]


class TestParseVersion(unittest.TestCase):
    def test_full_version(self) -> None:
        version = parse_version("1.2.3-rc.1.x-y+build.007")
        self.assertEqual(version, Version(1, 2, 3, ("rc", "1", "x-y"), ("build", "007")))
        self.assertEqual(str(version), "1.2.3-rc.1.x-y+build.007")
        self.assertTrue(version.is_prerelease)

    def test_plain_and_boundary_numbers(self) -> None:
        self.assertEqual(parse_version("0.0.0"), Version(0, 0, 0))
        big = 10**30
        self.assertEqual(parse_version(f"{big}.0.{big}").major, big)
        self.assertFalse(parse_version("0.0.0").is_prerelease)

    def test_rejects_malformed(self) -> None:
        for text in (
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
            "1.2.3-r_c",
            "1.2.3-ü",
            "١.2.3",
            "1.2.3+build+meta",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_version(text)

    def test_rejects_non_string(self) -> None:
        for value in (None, 1, b"1.2.3"):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_version(value)  # type: ignore[arg-type]


class TestVersion(unittest.TestCase):
    def test_validates_fields(self) -> None:
        with self.assertRaises(ValueError):
            Version(-1, 0, 0)
        with self.assertRaises(TypeError):
            Version(True, 0, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Version(1, 0, "0")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Version(1, 0, 0, ["rc"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Version(1, 0, 0, (1,))  # type: ignore[arg-type]
        for bad in (("",), ("01",), ("a b",)):
            with self.subTest(prerelease=bad), self.assertRaises(ValueError):
                Version(1, 0, 0, bad)
        with self.assertRaises(ValueError):
            Version(1, 0, 0, build=("",))

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            Version(1, 0, 0).major = 2  # type: ignore[misc]

    def test_precedence_matches_spec_example(self) -> None:
        ordered = [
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
        versions = [parse_version(text) for text in reversed(ordered)]
        result = sorted(versions, key=Version.precedence_key)
        self.assertEqual([str(v) for v in result], ordered)

    def test_build_metadata_ignored_in_precedence(self) -> None:
        self.assertEqual(
            parse_version("1.0.0+a").precedence_key(), parse_version("1.0.0+b").precedence_key()
        )


class TestParseCommitTitle(unittest.TestCase):
    def test_full_title(self) -> None:
        self.assertEqual(
            parse_commit_title("feat(api/v2)!: drop legacy endpoint"),
            ConventionalCommit("feat", "api/v2", True, "drop legacy endpoint"),
        )

    def test_minimal_title(self) -> None:
        commit = parse_commit_title("fix: x")
        self.assertEqual(commit, ConventionalCommit("fix", None, False, "x"))
        self.assertIs(commit.level, BumpLevel.PATCH)

    def test_levels(self) -> None:
        cases = {
            "feat: a": BumpLevel.MINOR,
            "fix: a": BumpLevel.PATCH,
            "perf: a": BumpLevel.PATCH,
            "docs: a": BumpLevel.NONE,
            "chore(deps): a": BumpLevel.NONE,
            "docs!: a": BumpLevel.MAJOR,
            "feat(core)!: a": BumpLevel.MAJOR,
        }
        for title, level in cases.items():
            with self.subTest(title=title):
                self.assertIs(parse_commit_title(title).level, level)

    def test_rejects_malformed(self) -> None:
        for title in (
            "",
            "feat",
            "feat:",
            "feat: ",
            "feat:add",
            "feat:  add",
            "feat: add ",
            "feat: add\n",
            "feat: add\nmore",
            "feat: a\tb",
            "Feat: add",
            "FEAT: add",
            "1feat: add",
            "feat(): add",
            "feat( api): add",
            "feat(api: add",
            "feat(a)(b): add",
            "feat !: add",
            "feat!!: add",
            "feat(api)! : add",
            " feat: add",
            "Merge branch 'main'",
            "BREAKING CHANGE: add",
        ):
            with self.subTest(title=title), self.assertRaises(ValueError):
                parse_commit_title(title)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit_title(None)  # type: ignore[arg-type]


class TestBumpLevel(unittest.TestCase):
    def test_empty_is_none(self) -> None:
        self.assertIs(bump_level([]), BumpLevel.NONE)

    def test_takes_maximum(self) -> None:
        commits = [parse_commit_title(t) for t in ("fix: a", "feat: b", "docs: c")]
        self.assertIs(bump_level(commits), BumpLevel.MINOR)


class TestNextVersionRelease(unittest.TestCase):
    def test_basic_bumps(self) -> None:
        self.assertEqual(bump("1.2.3", "fix: a"), "1.2.4")
        self.assertEqual(bump("1.2.3", "perf: a"), "1.2.4")
        self.assertEqual(bump("1.2.3", "feat: a"), "1.3.0")
        self.assertEqual(bump("1.2.3", "feat!: a"), "2.0.0")
        self.assertEqual(bump("1.2.3", "chore!: a"), "2.0.0")

    def test_largest_bump_wins_regardless_of_order(self) -> None:
        titles = ["fix: a", "feat(x)!: b", "feat: c", "docs: d"]
        self.assertEqual(bump("1.2.3", *titles), "2.0.0")
        self.assertEqual(bump("1.2.3", *reversed(titles)), "2.0.0")

    def test_initial_development_breaking_bumps_minor(self) -> None:
        self.assertEqual(bump("0.4.7", "feat!: a"), "0.5.0")
        self.assertEqual(bump("0.4.7", "feat: a"), "0.5.0")
        self.assertEqual(bump("0.0.0", "fix: a"), "0.0.1")

    def test_no_release_commits_keeps_version(self) -> None:
        result = next_version("1.2.3+meta", ["docs: a", "chore: b"])
        self.assertEqual(result.next, parse_version("1.2.3+meta"))
        self.assertIs(result.level, BumpLevel.NONE)
        self.assertFalse(result.changed)

    def test_empty_titles(self) -> None:
        for titles in ([], (), iter([])):
            with self.subTest(titles=titles):
                result = next_version("1.0.0", titles)
                expected = BumpResult(Version(1, 0, 0), Version(1, 0, 0), BumpLevel.NONE, (), ())
                self.assertEqual(result, expected)

    def test_build_metadata_dropped(self) -> None:
        self.assertEqual(bump("1.2.3+build.5", "fix: a"), "1.2.4")

    def test_accepts_version_instance(self) -> None:
        result = next_version(Version(2, 0, 0), ["feat: a"])
        self.assertEqual(result.next, Version(2, 1, 0))
        self.assertTrue(result.changed)

    def test_large_numbers(self) -> None:
        big = 10**30
        self.assertEqual(bump(f"1.2.{big}", "fix: a"), f"1.2.{big + 1}")

    def test_result_records_commits_in_input_order(self) -> None:
        result = next_version("1.0.0", ["fix: b", "feat: a"])
        self.assertEqual([c.description for c in result.commits], ["b", "a"])
        self.assertEqual(result.ignored, ())
        self.assertEqual(result, next_version("1.0.0", ["fix: b", "feat: a"]))

    def test_result_is_frozen(self) -> None:
        result = next_version("1.0.0", [])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.level = BumpLevel.MAJOR  # type: ignore[misc]


class TestNextVersionPrerelease(unittest.TestCase):
    def test_finalize_pending_release(self) -> None:
        self.assertEqual(bump("1.2.0-rc.1", "fix: a"), "1.2.0")
        self.assertEqual(bump("1.2.0-rc.1", "feat: a"), "1.2.0")
        self.assertEqual(bump("2.0.0-rc.1", "feat!: a"), "2.0.0")
        self.assertEqual(bump("1.2.3-rc.1", "fix: a"), "1.2.3")

    def test_bump_past_pending_release(self) -> None:
        self.assertEqual(bump("1.2.1-rc.1", "feat: a"), "1.3.0")
        self.assertEqual(bump("1.2.0-rc.1", "feat!: a"), "2.0.0")
        self.assertEqual(bump("0.2.1-rc.1", "feat!: a"), "0.3.0")

    def test_start_prerelease_series(self) -> None:
        self.assertEqual(bump("1.2.3", "fix: a", prerelease="rc"), "1.2.4-rc.1")
        self.assertEqual(bump("1.2.3", "feat: a", prerelease="beta"), "1.3.0-beta.1")
        self.assertEqual(bump("1.2.3", "feat!: a", prerelease="alpha"), "2.0.0-alpha.1")

    def test_continue_prerelease_series(self) -> None:
        self.assertEqual(bump("1.3.0-rc.1", "fix: a", prerelease="rc"), "1.3.0-rc.2")
        self.assertEqual(bump("1.3.0-rc.9", "feat: a", prerelease="rc"), "1.3.0-rc.10")
        self.assertEqual(bump("1.3.0-rc", "fix: a", prerelease="rc"), "1.3.0-rc.1")

    def test_new_target_restarts_series(self) -> None:
        self.assertEqual(bump("1.3.0-rc.4", "feat!: a", prerelease="rc"), "2.0.0-rc.1")

    def test_switch_to_later_channel(self) -> None:
        self.assertEqual(bump("1.3.0-beta.3", "fix: a", prerelease="rc"), "1.3.0-rc.1")

    def test_lower_channel_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "does not sort after"):
            next_version("1.3.0-rc.2", ["fix: a"], prerelease="alpha")
        with self.assertRaises(ValueError):
            next_version("1.3.0-rc.x", ["fix: a"], prerelease="rc")

    def test_prerelease_without_release_commits_unchanged(self) -> None:
        result = next_version("1.3.0-rc.1", ["docs: a"], prerelease="rc")
        self.assertEqual(str(result.next), "1.3.0-rc.1")
        self.assertFalse(result.changed)

    def test_invalid_channel(self) -> None:
        for channel in ("", "1", "01", "rc.1", "r c", "rc\n", "rc+1", "ü"):
            with self.subTest(channel=channel), self.assertRaises(ValueError):
                next_version("1.0.0", ["fix: a"], prerelease=channel)
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["fix: a"], prerelease=1)  # type: ignore[arg-type]


class TestNextVersionErrors(unittest.TestCase):
    def test_malformed_title_strict(self) -> None:
        with self.assertRaisesRegex(ValueError, r"commit title #1 is not a conventional commit"):
            next_version("1.0.0", ["fix: a", "oops", "feat: b"])

    def test_malformed_title_lenient(self) -> None:
        result = next_version("1.0.0", ["oops", "fix: a", "Merge x"], strict=False)
        self.assertEqual(str(result.next), "1.0.1")
        self.assertEqual(result.ignored, ("oops", "Merge x"))

    def test_lenient_all_malformed(self) -> None:
        result = next_version("1.0.0", ["oops"], strict=False)
        self.assertFalse(result.changed)
        self.assertEqual(result.ignored, ("oops",))

    def test_non_string_title(self) -> None:
        for strict in (True, False):
            with self.subTest(strict=strict), self.assertRaisesRegex(TypeError, "#1"):
                next_version("1.0.0", ["fix: a", None], strict=strict)  # type: ignore[list-item]

    def test_single_string_rejected(self) -> None:
        for titles in ("fix: a", b"fix: a"):
            with self.subTest(titles=titles), self.assertRaises(TypeError):
                next_version("1.0.0", titles)  # type: ignore[arg-type]

    def test_invalid_current(self) -> None:
        with self.assertRaises(ValueError):
            next_version("v1.0.0", ["fix: a"])
        with self.assertRaises(TypeError):
            next_version((1, 0, 0), ["fix: a"])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
