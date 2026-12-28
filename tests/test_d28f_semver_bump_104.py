import unittest

from repo_ready.d28f_semver_bump_104 import (
    BumpLevel,
    Commit,
    SemverBumpError,
    Version,
    bump_level,
    next_version,
    parse_commit_title,
    parse_version,
    sort_versions,
)


def bump(current: str, titles: list[str], **kwargs) -> str:
    return str(next_version(current, titles, **kwargs))


class TestParseVersion(unittest.TestCase):
    def test_full_version_round_trips(self) -> None:
        version = parse_version("1.2.3-rc.1+build.5")
        self.assertEqual(version, Version(1, 2, 3, ("rc", "1"), ("build", "5")))
        self.assertEqual(str(version), "1.2.3-rc.1+build.5")
        self.assertTrue(version.is_prerelease)

    def test_v_prefix_and_boundaries(self) -> None:
        self.assertEqual(parse_version("v0.0.0"), Version(0, 0, 0))
        big = 2**64
        self.assertEqual(parse_version(f"{big}.0.{big}"), Version(big, 0, big))
        self.assertEqual(parse_version("1.0.0-0A.-x").prerelease, ("0A", "-x"))
        self.assertFalse(parse_version("1.0.0+001").is_prerelease)

    def test_rejects_malformed_versions(self) -> None:
        bad = ["", "1", "1.2", "1.2.3.4", "01.2.3", "1.02.3", "1.2.3-", "1.2.3-01", "1.2.3-a..b",
               "1.2.3+", "1.2.3+a_b", " 1.2.3", "1.2.3\n", "V1.2.3", "-1.2.3", "1.2.3-é"]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(SemverBumpError):
                parse_version(text)

    def test_rejects_non_string(self) -> None:
        for value in (None, 1, b"1.2.3"):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_version(value)


class TestVersionValidation(unittest.TestCase):
    def test_rejects_bad_fields(self) -> None:
        with self.assertRaises(SemverBumpError):
            Version(-1, 0, 0)
        with self.assertRaises(SemverBumpError):
            Version(1, 0, 0, prerelease=("01",))
        with self.assertRaises(SemverBumpError):
            Version(1, 0, 0, build=("",))
        for kwargs in ({"major": True}, {"minor": 1.0}, {"patch": "3"}):
            fields = {"major": 1, "minor": 0, "patch": 0, **kwargs}
            with self.subTest(kwargs=kwargs), self.assertRaises(TypeError):
                Version(**fields)
        with self.assertRaises(TypeError):
            Version(1, 0, 0, prerelease=["rc"])


class TestParseCommitTitle(unittest.TestCase):
    def test_happy_paths(self) -> None:
        self.assertEqual(parse_commit_title("feat: add exporter"), Commit("feat", "add exporter"))
        self.assertEqual(
            parse_commit_title("Fix(core api)!: drop legacy flag  "),
            Commit("fix", "drop legacy flag", scope="core api", breaking=True),
        )
        self.assertEqual(parse_commit_title("chore!: bump"), Commit("chore", "bump", breaking=True))

    def test_levels(self) -> None:
        cases = {
            "feat: a": BumpLevel.MINOR,
            "fix: a": BumpLevel.PATCH,
            "perf: a": BumpLevel.PATCH,
            "docs: a": BumpLevel.NONE,
            "refactor(x)!: a": BumpLevel.MAJOR,
        }
        for title, level in cases.items():
            with self.subTest(title=title):
                self.assertIs(parse_commit_title(title).level, level)

    def test_rejects_malformed_titles(self) -> None:
        bad = ["", "   ", "feat", "feat:", "feat: ", "feat:missing space", "feat(): empty scope",
               "feat(a)(b): two scopes", "1feat: digit", "feat !: space", "Merge branch 'main'",
               "feat: line\nbreak", "feat( x): leading space"]
        for title in bad:
            with self.subTest(title=title), self.assertRaises(SemverBumpError):
                parse_commit_title(title)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit_title(None)


class TestBumpLevel(unittest.TestCase):
    def test_empty_is_none(self) -> None:
        self.assertIs(bump_level([]), BumpLevel.NONE)
        self.assertIs(bump_level(iter(())), BumpLevel.NONE)

    def test_strongest_wins_regardless_of_order(self) -> None:
        titles = ["docs: x", "fix: y", "feat!: z", "feat: w"]
        self.assertIs(bump_level(titles), BumpLevel.MAJOR)
        self.assertIs(bump_level(reversed(titles)), BumpLevel.MAJOR)
        self.assertIs(bump_level(["fix: a", "feat: b"]), BumpLevel.MINOR)

    def test_strict_and_lenient_modes(self) -> None:
        titles = ["Merge pull request #1", "fix: a"]
        with self.assertRaises(SemverBumpError):
            bump_level(titles)
        self.assertIs(bump_level(titles, strict=False), BumpLevel.PATCH)
        with self.assertRaises(TypeError):
            bump_level(["fix: a", 7], strict=False)

    def test_rejects_single_string(self) -> None:
        with self.assertRaises(TypeError):
            bump_level("feat: a")


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        self.assertEqual(bump("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(bump("1.2.3", ["feat: a", "fix: b"]), "1.3.0")
        self.assertEqual(bump("1.2.3", ["feat(api)!: a"]), "2.0.0")
        self.assertEqual(bump("0.0.0", ["fix: a"]), "0.0.1")
        self.assertEqual(bump("v0.9.9", ["fix!: a"]), "1.0.0")

    def test_no_release_returns_current(self) -> None:
        current = parse_version("1.2.3-rc.1+meta")
        self.assertIs(next_version(current, []), current)
        self.assertIs(next_version(current, ["docs: a", "chore: b"], prerelease="rc"), current)

    def test_build_metadata_is_dropped(self) -> None:
        self.assertEqual(bump("1.2.3+build.9", ["fix: a"]), "1.2.4")

    def test_start_prerelease(self) -> None:
        self.assertEqual(bump("1.2.3", ["feat: a"], prerelease="rc"), "1.3.0-rc.1")
        self.assertEqual(bump("1.2.3", ["feat!: a"], prerelease="alpha"), "2.0.0-alpha.1")

    def test_continue_same_prerelease(self) -> None:
        self.assertEqual(bump("1.3.0-rc.1", ["fix: a"], prerelease="rc"), "1.3.0-rc.2")
        self.assertEqual(bump("1.3.0-rc.9", ["feat: a"], prerelease="rc"), "1.3.0-rc.10")
        self.assertEqual(bump("2.0.0-rc.1", ["feat!: a"], prerelease="rc"), "2.0.0-rc.2")

    def test_switch_prerelease_label(self) -> None:
        self.assertEqual(bump("1.3.0-alpha.4", ["fix: a"], prerelease="beta"), "1.3.0-beta.1")
        self.assertEqual(bump("1.3.0-rc", ["fix: a"], prerelease="rc"), "1.3.0-rc.1")

    def test_prerelease_escalates_base_when_needed(self) -> None:
        self.assertEqual(bump("1.2.4-rc.2", ["feat: a"], prerelease="rc"), "1.3.0-rc.1")
        self.assertEqual(bump("1.3.0-rc.2", ["feat!: a"], prerelease="rc"), "2.0.0-rc.1")
        self.assertEqual(bump("1.0.1-rc.1", ["feat!: a"]), "2.0.0")

    def test_graduate_prerelease(self) -> None:
        self.assertEqual(bump("1.3.0-rc.3", ["fix: a"]), "1.3.0")
        self.assertEqual(bump("2.0.0-beta.1", ["feat!: a"]), "2.0.0")
        self.assertEqual(bump("1.2.4-rc.1", ["feat: a"]), "1.3.0")

    def test_accepts_version_objects_and_generators(self) -> None:
        result = next_version(Version(1, 0, 0), (t for t in ["fix: a"]))
        self.assertEqual(result, Version(1, 0, 1))

    def test_lenient_mode(self) -> None:
        self.assertEqual(bump("1.0.0", ["WIP", "feat: a"], strict=False), "1.1.0")
        with self.assertRaises(SemverBumpError):
            bump("1.0.0", ["WIP", "feat: a"])

    def test_rejects_invalid_inputs(self) -> None:
        for label in ("", "1", "rc.1", "r c", "rc_1"):
            with self.subTest(label=label), self.assertRaises(SemverBumpError):
                next_version("1.0.0", ["fix: a"], prerelease=label)
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["fix: a"], prerelease=1)
        with self.assertRaises(TypeError):
            next_version((1, 0, 0), ["fix: a"])
        with self.assertRaises(TypeError):
            next_version("1.0.0", "fix: a")
        with self.assertRaises(SemverBumpError):
            next_version("1.0", ["fix: a"])

    def test_is_deterministic(self) -> None:
        titles = ["fix: a", "feat: b", "docs: c"]
        self.assertEqual(next_version("1.0.0", titles), next_version("1.0.0", list(reversed(titles))))


class TestSortVersions(unittest.TestCase):
    def test_semver_precedence(self) -> None:
        expected = [
            "1.0.0-alpha",
            "1.0.0-alpha.1",
            "1.0.0-alpha.beta",
            "1.0.0-beta",
            "1.0.0-beta.2",
            "1.0.0-beta.11",
            "1.0.0-rc.1",
            "1.0.0",
            "1.0.1",
            "1.10.0",
            "2.0.0",
        ]
        shuffled = [expected[i] for i in (7, 3, 10, 0, 5, 9, 1, 8, 4, 6, 2)]
        self.assertEqual([str(v) for v in sort_versions(shuffled)], expected)

    def test_build_metadata_ties_are_stable(self) -> None:
        first = [str(v) for v in sort_versions(["1.0.0+b", "1.0.0+a", "1.0.0"])]
        second = [str(v) for v in sort_versions(["1.0.0", "1.0.0+a", "1.0.0+b"])]
        self.assertEqual(first, ["1.0.0", "1.0.0+a", "1.0.0+b"])
        self.assertEqual(first, second)

    def test_empty_and_invalid(self) -> None:
        self.assertEqual(sort_versions([]), [])
        with self.assertRaises(TypeError):
            sort_versions("1.0.0")
        with self.assertRaises(TypeError):
            sort_versions([Version(1, 0, 0), (1, 0, 0)])
        with self.assertRaises(SemverBumpError):
            sort_versions(["1.0.0", "bogus"])


if __name__ == "__main__":
    unittest.main()
