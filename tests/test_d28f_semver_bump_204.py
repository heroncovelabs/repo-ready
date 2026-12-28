import itertools
import unittest

from repo_ready.d28f_semver_bump_204 import (
    BumpLevel,
    CommitTitle,
    SemverBumpError,
    Version,
    classify_commit,
    next_version,
    parse_commit_title,
)


def bump(current: str, titles: list[str], prerelease: str | None = None) -> str:
    return str(next_version(current, titles, prerelease=prerelease).next)


class TestVersion(unittest.TestCase):
    def test_parse_round_trips(self) -> None:
        for text in ("0.0.0", "1.2.3", "1.0.0-alpha", "1.0.0-rc.1+build.5", "1.0.0+20130313", "1.0.0-0.3.7", "1.0.0-x-y.0a"):
            with self.subTest(text=text):
                self.assertEqual(str(Version.parse(text)), text)

    def test_parse_fields(self) -> None:
        version = Version.parse("10.20.30-rc.1+sha.abc")
        self.assertEqual(version, Version(10, 20, 30, ("rc", "1"), ("sha", "abc")))
        self.assertEqual(version.release, Version(10, 20, 30))

    def test_large_numbers(self) -> None:
        big = 2**64
        self.assertEqual(Version.parse(f"{big}.0.0").major, big)

    def test_rejects_malformed_versions(self) -> None:
        for text in ("", "1", "1.2", "1.2.3.4", "v1.2.3", "01.2.3", "1.02.3", "1.2.03", " 1.2.3", "1.2.3\n",
                     "1.2.3-", "1.2.3-01", "1.2.3-a..b", "1.2.3+", "1.2.3+a_b", "-1.2.3", "1.2.3-é"):
            with self.subTest(text=text), self.assertRaises(SemverBumpError):
                Version.parse(text)

    def test_rejects_non_string(self) -> None:
        for value in (None, 1, b"1.2.3"):
            with self.subTest(value=value), self.assertRaises(SemverBumpError):
                Version.parse(value)

    def test_constructor_validation(self) -> None:
        cases = [
            lambda: Version(-1, 0, 0),
            lambda: Version(True, 0, 0),
            lambda: Version(1.0, 0, 0),
            lambda: Version(1, 0, 0, ["rc"]),
            lambda: Version(1, 0, 0, ("01",)),
            lambda: Version(1, 0, 0, ("",)),
            lambda: Version(1, 0, 0, (), ("a+b",)),
        ]
        for index, make in enumerate(cases):
            with self.subTest(index=index), self.assertRaises(SemverBumpError):
                make()

    def test_precedence_ordering(self) -> None:
        ordered = ["1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta", "1.0.0-beta.2",
                   "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0", "1.0.1", "1.1.0", "2.0.0"]
        versions = [Version.parse(text) for text in reversed(ordered)]
        self.assertEqual([str(v) for v in sorted(versions, key=Version.precedence_key)], ordered)
        self.assertEqual(Version.parse("1.0.0+a").precedence_key(), Version.parse("1.0.0+b").precedence_key())


class TestParseCommitTitle(unittest.TestCase):
    def test_full_title(self) -> None:
        self.assertEqual(
            parse_commit_title("feat(api)!: drop v1 endpoints"),
            CommitTitle(type="feat", scope="api", breaking=True, description="drop v1 endpoints"),
        )

    def test_minimal_title_and_normalisation(self) -> None:
        self.assertEqual(
            parse_commit_title("FIX: handle empty input  \n"),
            CommitTitle(type="fix", scope=None, breaking=False, description="handle empty input"),
        )

    def test_rejects_malformed_titles(self) -> None:
        for title in ("", "   ", "feat", "feat:", "feat: ", "feat:missing space", "feat:  leading space",
                      "feat(): empty scope", "feat(a b): spaced scope", "feat(api: unclosed", "1feat: x",
                      "feat !: x", "feat(api)(cli): x", "feat: one\ntwo", "Merge branch 'main'"):
            with self.subTest(title=title), self.assertRaises(SemverBumpError):
                parse_commit_title(title)

    def test_rejects_non_string(self) -> None:
        for value in (None, 3, b"feat: x"):
            with self.subTest(value=value), self.assertRaises(SemverBumpError):
                parse_commit_title(value)

    def test_classify(self) -> None:
        cases = {
            "feat: a": BumpLevel.MINOR,
            "fix: a": BumpLevel.PATCH,
            "perf: a": BumpLevel.PATCH,
            "docs: a": BumpLevel.NONE,
            "chore(deps): a": BumpLevel.NONE,
            "docs!: a": BumpLevel.MAJOR,
            "fix(core)!: a": BumpLevel.MAJOR,
        }
        for title, level in cases.items():
            with self.subTest(title=title):
                self.assertIs(classify_commit(parse_commit_title(title)), level)


class TestNextVersion(unittest.TestCase):
    def test_release_bumps(self) -> None:
        self.assertEqual(bump("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(bump("1.2.3", ["feat: a"]), "1.3.0")
        self.assertEqual(bump("1.2.3", ["refactor!: a"]), "2.0.0")
        self.assertEqual(bump("0.0.0", ["fix: a"]), "0.0.1")
        self.assertEqual(bump("0.9.9", ["feat!: a"]), "1.0.0")

    def test_highest_level_wins(self) -> None:
        result = next_version("1.2.3", ["fix: a", "feat: b", "docs: c"])
        self.assertIs(result.level, BumpLevel.MINOR)
        self.assertEqual(str(result.next), "1.3.0")
        self.assertTrue(result.changed)

    def test_result_is_order_independent(self) -> None:
        titles = ["fix: a", "feat(ui): b", "chore: c", "perf!: d"]
        outcomes = {bump("1.4.2", list(order)) for order in itertools.permutations(titles)}
        self.assertEqual(outcomes, {"2.0.0"})

    def test_commits_preserve_input_order(self) -> None:
        result = next_version("1.0.0", ["docs: z", "fix: a"])
        self.assertEqual([c.description for c in result.commits], ["z", "a"])

    def test_no_release_without_relevant_commits(self) -> None:
        for titles in ([], ["docs: a", "chore: b", "ci: c"]):
            with self.subTest(titles=titles):
                result = next_version("1.2.3-rc.1+b.7", titles, prerelease="rc")
                self.assertIs(result.level, BumpLevel.NONE)
                self.assertEqual(result.next, result.current)
                self.assertFalse(result.changed)

    def test_accepts_version_instance_and_generator(self) -> None:
        current = Version(1, 2, 3)
        result = next_version(current, (title for title in ["fix: a"]))
        self.assertIs(result.current, current)
        self.assertEqual(result.next, Version(1, 2, 4))

    def test_build_metadata_is_dropped(self) -> None:
        self.assertEqual(bump("1.2.3+build.9", ["fix: a"]), "1.2.4")

    def test_prerelease_to_release(self) -> None:
        self.assertEqual(bump("1.2.0-rc.1", ["fix: a"]), "1.2.0")
        self.assertEqual(bump("1.2.0-rc.1", ["feat: a"]), "1.2.0")
        self.assertEqual(bump("1.2.0-rc.1", ["feat!: a"]), "2.0.0")
        self.assertEqual(bump("1.2.3-rc.1", ["fix: a"]), "1.2.3")
        self.assertEqual(bump("1.2.3-rc.1", ["feat: a"]), "1.3.0")
        self.assertEqual(bump("2.0.0-beta", ["feat!: a"]), "2.0.0")

    def test_new_prerelease(self) -> None:
        self.assertEqual(bump("1.2.3", ["fix: a"], "rc"), "1.2.4-rc.1")
        self.assertEqual(bump("1.2.3", ["feat: a"], "alpha"), "1.3.0-alpha.1")
        self.assertEqual(bump("1.2.3", ["feat!: a"], "beta"), "2.0.0-beta.1")

    def test_prerelease_counter_increments(self) -> None:
        self.assertEqual(bump("1.3.0-rc.1", ["fix: a"], "rc"), "1.3.0-rc.2")
        self.assertEqual(bump("1.3.0-rc.9", ["feat: a"], "rc"), "1.3.0-rc.10")

    def test_prerelease_resets_on_new_channel_or_target(self) -> None:
        self.assertEqual(bump("1.3.0-beta.4", ["fix: a"], "rc"), "1.3.0-rc.1")
        self.assertEqual(bump("1.3.0-rc", ["fix: a"], "rc"), "1.3.0-rc.1")
        self.assertEqual(bump("1.3.0-rc.2", ["feat!: a"], "rc"), "2.0.0-rc.1")

    def test_results_increase_precedence(self) -> None:
        cases = [("1.2.3", ["fix: a"], None), ("1.3.0-rc.1", ["fix: a"], "rc"), ("1.3.0-rc.1", ["feat: a"], None),
                 ("1.3.0-rc.1", ["feat!: a"], "alpha")]
        for current, titles, channel in cases:
            with self.subTest(current=current, channel=channel):
                result = next_version(current, titles, prerelease=channel)
                self.assertGreater(result.next.precedence_key(), result.current.precedence_key())

    def test_malformed_title_reports_position(self) -> None:
        with self.assertRaisesRegex(SemverBumpError, r"^commit 1: malformed"):
            next_version("1.0.0", ["fix: ok", "not conventional"])
        with self.assertRaisesRegex(SemverBumpError, r"^commit 0: commit title must be a string"):
            next_version("1.0.0", [None])

    def test_rejects_invalid_arguments(self) -> None:
        cases = [
            ("1.0", ["fix: a"], None),
            (None, ["fix: a"], None),
            ("1.0.0", "fix: a", None),
            ("1.0.0", b"fix: a", None),
            ("1.0.0", None, None),
            ("1.0.0", 5, None),
            ("1.0.0", ["fix: a"], ""),
            ("1.0.0", ["fix: a"], "1"),
            ("1.0.0", ["fix: a"], "rc.1"),
            ("1.0.0", ["fix: a"], "rc_1"),
            ("1.0.0", ["fix: a"], 1),
        ]
        for current, titles, channel in cases:
            with self.subTest(current=current, titles=titles, channel=channel), self.assertRaises(SemverBumpError):
                next_version(current, titles, prerelease=channel)

    def test_is_deterministic(self) -> None:
        args = ("1.2.3-rc.4", ["feat(x): a", "fix: b"], "rc")
        self.assertEqual(next_version(*args), next_version(*args))


if __name__ == "__main__":
    unittest.main()
