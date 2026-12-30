import unittest

from repo_ready.d30a_semver_bump_124 import (
    MAX_VERSION_LENGTH,
    CommitTitle,
    SemverBumpError,
    Version,
    parse_commit_title,
    parse_version,
    semver_bump,
)


def bumped(current, titles, **kwargs):
    return str(semver_bump(current, titles, **kwargs).next)


class TestParse(unittest.TestCase):
    def test_version_round_trip(self) -> None:
        for text in ("0.0.0", "1.2.3-alpha.1", "1.0.0-0a.x-y+001.sha"):
            with self.subTest(text=text):
                self.assertEqual(str(parse_version(text)), text)

    def test_rejects_bad_versions(self) -> None:
        bad = ["", "1.2", "1.2.3.4", "v1.2.3", " 1.2.3", "1.2.3\n", "01.2.3", "1.2.3-01",
               "1.2.3-", "1.2.3-a..b", "1.2.3+", "-1.2.3", "\u0661.2.3", None, 123]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(SemverBumpError):
                parse_version(text)

    def test_length_limit(self) -> None:
        longest = "1.0.0+" + "a" * (MAX_VERSION_LENGTH - 6)
        self.assertEqual(str(parse_version(longest)), longest)
        with self.assertRaises(SemverBumpError):
            parse_version(longest + "a")

    def test_rejects_bad_version_fields(self) -> None:
        for args in ((-1, 0, 0), (True, 0, 0), (1.0, 0, 0), (10**5000, 0, 0),
                     (1, 0, 0, ["rc"]), (1, 0, 0, ("",)), (1, 0, 0, (), ("a.b",))):
            with self.subTest(args=args[1:]), self.assertRaises(SemverBumpError):
                Version(*args)

    def test_commit_title(self) -> None:
        self.assertEqual(
            parse_commit_title("Feat(api)!: drop v1"),
            CommitTitle("feat", "api", "drop v1", True),
        )
        self.assertEqual(parse_commit_title("fix: x").scope, None)

    def test_rejects_malformed_titles(self) -> None:
        bad = ["", "   ", "update readme", "feat:", "feat: ", "feat:x", "feat:  x", "feat : x",
               "feat(): x", "feat( a): x", "feat(a: x", "feat!!: x", " feat: x", "feat: x ",
               "feat: x\n", "feat: x\n\nbody", "feat: a\u2028b", "feat: a\tb",
               "BREAKING CHANGE: x", None, b"feat: x"]
        for title in bad:
            with self.subTest(title=title), self.assertRaises(SemverBumpError):
                parse_commit_title(title)


class TestSemverBump(unittest.TestCase):
    def test_levels(self) -> None:
        self.assertEqual(bumped("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(bumped("1.2.3", ["docs: a"]), "1.2.4")
        self.assertEqual(bumped("1.2.3", ["feat: a"]), "1.3.0")
        self.assertEqual(bumped("1.2.3", ["chore!: a"]), "2.0.0")
        self.assertEqual(bumped("0.2.3", ["feat!: a"]), "1.0.0")
        self.assertEqual(bumped("1.2.3+build", ["fix: a"]), "1.2.4")

    def test_near_misses_are_not_breaking_or_features(self) -> None:
        self.assertEqual(bumped("1.2.3", ["fix: wow! BREAKING CHANGE"]), "1.2.4")
        self.assertEqual(bumped("1.2.3", ["feature: a"]), "1.2.4")

    def test_highest_level_wins_in_any_order(self) -> None:
        titles = ["fix: a", "feat!: b", "feat: c"]
        self.assertEqual(bumped("1.2.3", titles), "2.0.0")
        self.assertEqual(bumped("1.2.3", titles[::-1]), "2.0.0")
        result = semver_bump("1.2.3", tuple(titles))
        self.assertEqual(result.level, "major")
        self.assertEqual([c.description for c in result.commits], ["a", "b", "c"])

    def test_empty_titles_keep_version(self) -> None:
        result = semver_bump("1.2.3-rc.1+b", [], prerelease="beta")
        self.assertEqual((str(result.next), result.level, result.commits), ("1.2.3-rc.1+b", "none", ()))

    def test_promotes_or_bumps_from_prerelease(self) -> None:
        cases = [
            ("2.0.0-rc.1", "feat!: a", "2.0.0"),
            ("2.1.0-rc.1", "feat!: a", "3.0.0"),
            ("1.3.0-rc.1", "feat: a", "1.3.0"),
            ("1.2.3-rc.1", "feat: a", "1.3.0"),
            ("1.2.3-rc.1", "fix: a", "1.2.3"),
        ]
        for current, title, expected in cases:
            with self.subTest(current=current, title=title):
                self.assertEqual(bumped(current, [title]), expected)

    def test_creates_and_advances_prereleases(self) -> None:
        cases = [
            ("1.2.3", "feat: a", "rc", "1.3.0-rc.1"),
            ("1.3.0-rc.1", "fix: a", "rc", "1.3.0-rc.2"),
            ("1.3.0-rc.9", "fix: a", "rc", "1.3.0-rc.10"),
            ("1.3.0-rc", "fix: a", "rc", "1.3.0-rc.1"),
            ("1.3.0-alpha.4", "fix: a", "beta", "1.3.0-beta.1"),
            ("1.3.0-rc.4", "feat!: a", "alpha", "2.0.0-alpha.1"),
        ]
        for current, title, label, expected in cases:
            with self.subTest(current=current, label=label):
                self.assertEqual(bumped(current, [title], prerelease=label), expected)

    def test_rejects_prerelease_that_goes_backwards(self) -> None:
        for current, label in (("1.3.0-rc.1", "beta"), ("1.3.0-rc.1.5", "rc"), ("1.3.0-rc", "1")):
            with self.subTest(current=current, label=label), self.assertRaises(SemverBumpError):
                semver_bump(current, ["fix: a"], prerelease=label)

    def test_rejects_invalid_inputs(self) -> None:
        for titles in ("fix: a", None, {"fix: a"}, ["fix: a", ""], [None]):
            with self.subTest(titles=titles), self.assertRaises(SemverBumpError):
                semver_bump("1.0.0", titles)
        for label in ("", "rc.", "01", "rc+1", "-rc\n", 1):
            with self.subTest(label=label), self.assertRaises(SemverBumpError):
                semver_bump("1.0.0", [], prerelease=label)

    def test_rejects_result_past_length_limit(self) -> None:
        with self.assertRaises(SemverBumpError):
            semver_bump("9" * (MAX_VERSION_LENGTH - 4) + ".0.0", ["feat!: a"])


if __name__ == "__main__":
    unittest.main()
