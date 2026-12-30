import dataclasses
import unittest

from repo_ready.d30a_semver_bump_194 import (
    MAX_VERSION_LENGTH,
    BumpLevel,
    Commit,
    SemverBumpError,
    Version,
    compute_next_version,
    parse_commit_title,
    parse_version,
)


def bump(current, titles, prerelease=None):
    return str(compute_next_version(current, titles, prerelease).next)


class TestBump(unittest.TestCase):
    def test_levels(self):
        for title, expected in (
            ("fix: a", "1.2.4"),
            ("perf(core): a", "1.2.4"),
            ("feat: a", "1.3.0"),
            ("FEAT: a", "1.3.0"),
            ("feat!: a", "2.0.0"),
            ("chore(api)!: a", "2.0.0"),
            ("docs: a", "1.2.3"),
            ("feature: a", "1.2.3"),
            ("fix: explain BREAKING CHANGE!", "1.2.4"),
        ):
            with self.subTest(title=title):
                self.assertEqual(bump("1.2.3", [title]), expected)

    def test_breaking_from_major_zero(self):
        self.assertEqual(bump("0.4.1", ["fix!: a"]), "1.0.0")

    def test_highest_level_wins_in_any_order(self):
        titles = ["fix: a", "feat: b", "docs: c"]
        result = compute_next_version("1.2.3", titles)
        self.assertEqual(result.level, BumpLevel.MINOR)
        self.assertEqual([c.description for c in result.commits], ["a", "b", "c"])
        self.assertEqual(str(result.next), bump("1.2.3", reversed(titles)))

    def test_nothing_releasable_keeps_version(self):
        self.assertEqual(bump("1.2.3+b.1", []), "1.2.3+b.1")
        self.assertEqual(bump("1.2.3-rc.1", ["docs: a"], "rc"), "1.2.3-rc.1")

    def test_build_metadata_dropped(self):
        self.assertEqual(bump("1.2.3+sha.001", ["fix: a"]), "1.2.4")


class TestPrerelease(unittest.TestCase):
    def test_cases(self):
        for current, title, label, expected in (
            ("1.2.3", "feat: a", "rc", "1.3.0-rc.0"),
            ("1.3.0-rc.0", "feat: a", "rc", "1.3.0-rc.1"),
            ("1.3.0-rc.9", "fix: a", "rc", "1.3.0-rc.10"),
            ("1.3.0-rc", "fix: a", "rc", "1.3.0-rc.0"),
            ("1.3.0-alpha.4", "fix: a", "beta", "1.3.0-beta.0"),
            ("1.2.3-rc.1", "feat: a", "rc", "1.3.0-rc.0"),
            ("1.3.0-rc.1", "feat!: a", "rc", "2.0.0-rc.0"),
            ("1.3.0-rc.1", "feat: a", None, "1.3.0"),
            ("2.0.0-rc.1", "feat!: a", None, "2.0.0"),
            ("1.2.3-rc.1", "fix: a", None, "1.2.3"),
            ("1.2.3-rc.1", "feat: a", None, "1.3.0"),
        ):
            with self.subTest(current=current, title=title, label=label):
                self.assertEqual(bump(current, [title], label), expected)

    def test_lower_precedence_rejected(self):
        for current, label in (("1.3.0-rc.1", "alpha"), ("1.3.0-rc.1.5", "rc")):
            with self.subTest(current=current), self.assertRaises(SemverBumpError):
                bump(current, ["fix: a"], label)


class TestInvalid(unittest.TestCase):
    def test_versions(self):
        for text in (
            "", "1.2", "v1.2.3", "01.2.3", "1.2.3-01", "1.2.3-", "1.2.3-a..b",
            "1.2.3+", " 1.2.3", "1.2.3\n", "\u0661.2.3", None, 123,
        ):
            with self.subTest(text=text), self.assertRaises(SemverBumpError):
                parse_version(text)

    def test_length_boundary(self):
        longest = "1.0.0+" + "a" * (MAX_VERSION_LENGTH - 6)
        self.assertEqual(str(parse_version(longest)), longest)
        with self.assertRaises(SemverBumpError):
            parse_version(longest + "a")
        with self.assertRaises(SemverBumpError):
            bump("9" * (MAX_VERSION_LENGTH - 4) + ".0.0", ["feat!: a"])

    def test_titles(self):
        for title in (
            "", "feat", "feat:", "feat: ", "feat:a", "feat:  a", "feat: a ", " feat: a",
            "feat(): a", "feat( ): a", "feat(a)(b): a", "feat!!: a", "feat : a",
            "feat: a\nb", "feat: a\n", "BREAKING CHANGE: a", "BREAKING-CHANGE: a", None,
        ):
            with self.subTest(title=title), self.assertRaises(SemverBumpError):
                parse_commit_title(title)

    def test_one_bad_record_fails_the_call(self):
        with self.assertRaises(SemverBumpError):
            compute_next_version("1.0.0", ["feat!: a", "oops"])

    def test_titles_container(self):
        for titles in ("feat: a", b"feat: a", None, 1):
            with self.subTest(titles=titles), self.assertRaises(SemverBumpError):
                compute_next_version("1.0.0", titles)

    def test_labels_validated_even_without_release(self):
        for label in ("", "rc.", "rc..1", "01", "r c", "rc+1", 1):
            with self.subTest(label=label), self.assertRaises(SemverBumpError):
                compute_next_version("1.0.0", [], label)

    def test_direct_construction(self):
        for make in (
            lambda: Version(-1, 0, 0),
            lambda: Version(True, 0, 0),
            lambda: Version(1, 0, 0, ("01",)),
            lambda: Version(1, 0, 0, "rc"),
            lambda: Commit("feat", ""),
            lambda: Commit("feat", "a", scope="(x)"),
            lambda: Commit("feat", "a", breaking="yes"),
        ):
            with self.assertRaises(SemverBumpError):
                make()

    def test_frozen(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            parse_version("1.0.0").major = 2


if __name__ == "__main__":
    unittest.main()
