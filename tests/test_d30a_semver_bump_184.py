import unittest

from repo_ready.d30a_semver_bump_184 import (
    Bump,
    CommitTitle,
    SemverBumpError,
    Version,
    determine_bump,
    next_version,
    parse_commit_title,
    parse_version,
    sort_versions,
)


class TestParseVersion(unittest.TestCase):
    def test_full_version(self) -> None:
        version = parse_version("1.2.3-rc.1+build.5")
        self.assertEqual(version, Version(1, 2, 3, ("rc", "1"), ("build", "5")))
        self.assertEqual(str(version), "1.2.3-rc.1+build.5")

    def test_round_trips(self) -> None:
        for text in ("0.0.0", "10.20.30", "1.0.0-alpha", "1.0.0-0.3.7", "1.0.0-x-y.0a", "1.0.0+001", "1.0.0--"):
            with self.subTest(text=text):
                self.assertEqual(str(parse_version(text)), text)

    def test_large_numbers(self) -> None:
        self.assertEqual(parse_version("0.0.99999999999999999999").patch, 99999999999999999999)

    def test_rejects_malformed(self) -> None:
        bad = [
            "",
            "1",
            "1.2",
            "1.2.3.4",
            "v1.2.3",
            "01.2.3",
            "1.02.3",
            "1.2.03",
            "1.2.3-",
            "1.2.3-01",
            "1.2.3-rc..1",
            "1.2.3-rc.",
            "1.2.3+",
            "1.2.3+a..b",
            "1.2.3-rc_1",
            " 1.2.3",
            "1.2.3 ",
            "1.2.3\n",
            "-1.2.3",
            "1.2.3-ä",
            "١.2.3",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(SemverBumpError):
                parse_version(text)

    def test_rejects_non_string(self) -> None:
        for value in (None, 1, b"1.2.3"):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_version(value)


class TestVersionDataclass(unittest.TestCase):
    def test_rejects_invalid_fields(self) -> None:
        with self.assertRaises(SemverBumpError):
            Version(-1, 0, 0)
        with self.assertRaises(SemverBumpError):
            Version(1, 0, 0, ("01",))
        with self.assertRaises(SemverBumpError):
            Version(1, 0, 0, ("",))
        with self.assertRaises(SemverBumpError):
            Version(1, 0, 0, (), ("a+b",))
        with self.assertRaises(TypeError):
            Version(True, 0, 0)
        with self.assertRaises(TypeError):
            Version(1.0, 0, 0)
        with self.assertRaises(TypeError):
            Version(1, 0, 0, ["rc"])
        with self.assertRaises(TypeError):
            Version(1, 0, 0, (1,))

    def test_precedence_follows_spec_example(self) -> None:
        ordered = [
            "1.0.0-alpha",
            "1.0.0-alpha.1",
            "1.0.0-alpha.beta",
            "1.0.0-beta",
            "1.0.0-beta.2",
            "1.0.0-beta.11",
            "1.0.0-rc.1",
            "1.0.0",
            "2.0.0",
            "2.1.0",
            "2.1.1",
        ]
        keys = [parse_version(text).precedence_key() for text in ordered]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(len(set(keys)), len(keys))

    def test_build_metadata_ignored_for_precedence(self) -> None:
        self.assertEqual(parse_version("1.0.0+a").precedence_key(), parse_version("1.0.0+b").precedence_key())


class TestParseCommitTitle(unittest.TestCase):
    def test_full_title(self) -> None:
        self.assertEqual(
            parse_commit_title("feat(api/v2)!: drop legacy endpoint"),
            CommitTitle(type="feat", scope="api/v2", breaking=True, description="drop legacy endpoint"),
        )

    def test_minimal_title_and_case(self) -> None:
        title = parse_commit_title("FIX: handle empty rows")
        self.assertEqual((title.type, title.scope, title.breaking), ("fix", None, False))
        self.assertEqual(title.description, "handle empty rows")

    def test_bump_per_type(self) -> None:
        cases = {
            "feat: a": Bump.MINOR,
            "fix: a": Bump.PATCH,
            "perf: a": Bump.PATCH,
            "docs: a": Bump.NONE,
            "chore(deps): a": Bump.NONE,
            "chore!: a": Bump.MAJOR,
            "fix(core)!: a": Bump.MAJOR,
        }
        for text, bump in cases.items():
            with self.subTest(text=text):
                self.assertIs(parse_commit_title(text).bump, bump)

    def test_rejects_malformed(self) -> None:
        bad = [
            "",
            "feat",
            "feat:",
            "feat: ",
            "feat:no space",
            "feat:  double space",
            "feat: trailing ",
            "feat: line\n",
            "feat: two\nlines",
            "feat: tab\there",
            "feat: next\x85line",
            "feat: line\N{LINE SEPARATOR}separator",
            "feat(): empty scope",
            "feat(a b): spaced scope",
            "feat(a)(b): two scopes",
            "feat!(a): marker before scope",
            "feat !: space before marker",
            " feat: leading space",
            "fe at: spaced type",
            "feat2: digit type",
            "Merge branch 'main'",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(SemverBumpError):
                parse_commit_title(text)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit_title(None)


class TestDetermineBump(unittest.TestCase):
    def test_empty_is_none(self) -> None:
        self.assertIs(determine_bump([]), Bump.NONE)

    def test_largest_wins_regardless_of_order(self) -> None:
        titles = ["docs: a", "fix: b", "feat: c", "chore: d"]
        self.assertIs(determine_bump(titles), Bump.MINOR)
        self.assertIs(determine_bump(reversed(titles)), Bump.MINOR)
        self.assertIs(determine_bump(iter(["fix: a", "refactor!: b"])), Bump.MAJOR)

    def test_one_malformed_title_fails_all(self) -> None:
        with self.assertRaises(SemverBumpError):
            determine_bump(["feat: ok", "oops"])
        with self.assertRaises(TypeError):
            determine_bump(["feat: ok", None])

    def test_rejects_single_string(self) -> None:
        with self.assertRaises(TypeError):
            determine_bump("feat: a")


class TestNextVersion(unittest.TestCase):
    def check(self, current: str, titles: list[str], expected: str, prerelease: str | None = None) -> None:
        self.assertEqual(str(next_version(current, titles, prerelease=prerelease)), expected)

    def test_release_bumps(self) -> None:
        self.check("1.2.3", ["fix: a"], "1.2.4")
        self.check("1.2.3", ["fix: a", "feat: b"], "1.3.0")
        self.check("1.2.3", ["feat: b", "fix!: c"], "2.0.0")
        self.check("0.0.0", ["fix: a"], "0.0.1")
        self.check("0.9.9", ["feat!: a"], "1.0.0")

    def test_no_bump_returns_current_unchanged(self) -> None:
        current = parse_version("1.2.3-rc.1+build.7")
        self.assertIs(next_version(current, []), current)
        self.assertIs(next_version(current, ["docs: a", "ci: b"], prerelease="rc"), current)

    def test_build_metadata_dropped(self) -> None:
        self.check("1.2.3+build.9", ["fix: a"], "1.2.4")

    def test_accepts_version_instance(self) -> None:
        self.assertEqual(next_version(Version(1, 0, 0), ["feat: a"]), Version(1, 1, 0))

    def test_releasing_a_prerelease(self) -> None:
        self.check("1.2.0-rc.1", ["feat: a"], "1.2.0")
        self.check("1.2.0-rc.1", ["fix: a"], "1.2.0")
        self.check("1.2.0-rc.1", ["feat!: a"], "2.0.0")
        self.check("2.0.0-rc.1", ["feat!: a"], "2.0.0")
        self.check("1.2.3-rc.1", ["fix: a"], "1.2.3")
        self.check("1.2.3-rc.1", ["feat: a"], "1.3.0")

    def test_starting_a_prerelease(self) -> None:
        self.check("1.2.3", ["fix: a"], "1.2.4-rc.1", "rc")
        self.check("1.2.3", ["feat: a"], "1.3.0-beta.1", "beta")
        self.check("1.2.3+meta", ["feat!: a"], "2.0.0-alpha.1", "alpha")

    def test_continuing_a_prerelease(self) -> None:
        self.check("1.3.0-rc.1", ["fix: a"], "1.3.0-rc.2", "rc")
        self.check("1.3.0-rc.9", ["feat: a"], "1.3.0-rc.10", "rc")
        self.check("1.3.0-alpha.4", ["fix: a"], "1.3.0-beta.1", "beta")
        self.check("1.3.0-rc", ["fix: a"], "1.3.0-rc.1", "rc")
        self.check("1.3.0-rc.1", ["feat!: a"], "2.0.0-rc.1", "rc")

    def test_rejects_regressing_prerelease(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.3.0-beta.2", ["fix: a"], prerelease="alpha")
        with self.assertRaises(SemverBumpError):
            next_version("1.3.0-rc.1.5", ["fix: a"], prerelease="rc")

    def test_rejects_invalid_arguments(self) -> None:
        for label in ("", "1", "rc.1", "rc ", "r_c", "rc\n"):
            with self.subTest(label=label), self.assertRaises(SemverBumpError):
                next_version("1.0.0", ["fix: a"], prerelease=label)
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["fix: a"], prerelease=1)
        with self.assertRaises(TypeError):
            next_version(None, ["fix: a"])
        with self.assertRaises(TypeError):
            next_version("1.0.0", "fix: a")
        with self.assertRaises(SemverBumpError):
            next_version("v1.0.0", ["fix: a"])
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["fix a"])

    def test_is_deterministic(self) -> None:
        titles = ["fix: a", "feat(x): b"]
        self.assertEqual(next_version("1.0.0", titles), next_version("1.0.0", list(reversed(titles))))


class TestSortVersions(unittest.TestCase):
    def test_sorts_by_precedence_with_stable_build_ties(self) -> None:
        result = sort_versions(["1.0.0+b", "1.0.0-rc.1", Version(0, 9, 0), "1.0.0+a", "1.0.0-alpha"])
        self.assertEqual([str(v) for v in result], ["0.9.0", "1.0.0-alpha", "1.0.0-rc.1", "1.0.0+a", "1.0.0+b"])

    def test_empty_and_invalid(self) -> None:
        self.assertEqual(sort_versions([]), [])
        with self.assertRaises(SemverBumpError):
            sort_versions(["1.0.0", "1.0"])
        with self.assertRaises(TypeError):
            sort_versions("1.0.0")


if __name__ == "__main__":
    unittest.main()
