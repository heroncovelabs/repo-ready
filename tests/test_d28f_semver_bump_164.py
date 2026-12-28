import itertools
import unittest

from repo_ready.d28f_semver_bump_164 import (
    BumpLevel,
    CommitTitle,
    SemverBumpError,
    Version,
    bump_level,
    next_version,
    parse_commit_title,
    parse_version,
)


def bump(current: str, titles: list[str], prerelease: str | None = None) -> str:
    return str(next_version(current, titles, prerelease))


class TestParseVersion(unittest.TestCase):
    def test_parses_full_version(self) -> None:
        version = parse_version("1.2.3-rc.1+build.5")
        self.assertEqual(version, Version(1, 2, 3, ("rc", "1"), ("build", "5")))
        self.assertTrue(version.is_prerelease)
        self.assertEqual(str(version), "1.2.3-rc.1+build.5")

    def test_boundary_values_round_trip(self) -> None:
        for text in ("0.0.0", "0.0.1", "999999999999.0.0", "1.0.0-0", "1.0.0-x-y.0a+001", "1.0.0+exp.sha.5114f85"):
            with self.subTest(text=text):
                self.assertEqual(str(parse_version(text)), text)

    def test_rejects_malformed_versions(self) -> None:
        for text in ("", "1", "1.2", "1.2.3.4", "v1.2.3", "01.2.3", "1.02.3", "1.2.03", " 1.2.3", "1.2.3 ",
                     "1.2.3-", "1.2.3-rc..1", "1.2.3-01", "1.2.3+", "1.2.3+a_b", "1.2.3\n", "1.2.3-rc\n", "-1.2.3"):
            with self.subTest(text=text), self.assertRaises(SemverBumpError):
                parse_version(text)

    def test_rejects_non_string(self) -> None:
        for value in (None, 123, b"1.2.3", ["1.2.3"]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_version(value)


class TestVersion(unittest.TestCase):
    def test_validates_fields(self) -> None:
        with self.assertRaises(SemverBumpError):
            Version(-1, 0, 0)
        with self.assertRaises(SemverBumpError):
            Version(1, 0, 0, ("",))
        with self.assertRaises(SemverBumpError):
            Version(1, 0, 0, ("007",))
        with self.assertRaises(SemverBumpError):
            Version(1, 0, 0, (), ("a+b",))
        for bad in ((True, 0, 0), (1.0, 0, 0), ("1", 0, 0)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                Version(*bad)
        with self.assertRaises(TypeError):
            Version(1, 0, 0, ["rc"])

    def test_build_metadata_may_have_leading_zeros(self) -> None:
        self.assertEqual(Version(1, 0, 0, (), ("007",)).build, ("007",))

    def test_precedence_follows_spec(self) -> None:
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
        shuffled = list(reversed(ordered))
        result = sorted((parse_version(text) for text in shuffled), key=lambda v: v.precedence)
        self.assertEqual([str(v) for v in result], ordered)

    def test_precedence_ignores_build(self) -> None:
        self.assertEqual(parse_version("1.0.0+a").precedence, parse_version("1.0.0+b").precedence)


class TestParseCommitTitle(unittest.TestCase):
    def test_parses_parts(self) -> None:
        self.assertEqual(
            parse_commit_title("feat(api)!: drop v1 endpoints"),
            CommitTitle(type="feat", scope="api", breaking=True, description="drop v1 endpoints"),
        )
        self.assertEqual(
            parse_commit_title("fix: handle empty rows"),
            CommitTitle(type="fix", scope=None, breaking=False, description="handle empty rows"),
        )

    def test_type_is_case_insensitive(self) -> None:
        self.assertEqual(parse_commit_title("FEAT(ui): add button").type, "feat")

    def test_levels(self) -> None:
        cases = {
            "feat: x": BumpLevel.MINOR,
            "fix: x": BumpLevel.PATCH,
            "perf: x": BumpLevel.PATCH,
            "docs: x": BumpLevel.NONE,
            "chore(deps): x": BumpLevel.NONE,
            "docs!: x": BumpLevel.MAJOR,
            "fix(core)!: x": BumpLevel.MAJOR,
        }
        for title, level in cases.items():
            with self.subTest(title=title):
                self.assertEqual(parse_commit_title(title).level, level)

    def test_rejects_malformed_titles(self) -> None:
        for title in ("", "feat", "feat:", "feat: ", "feat:x", "feat x", "feat(): x", "feat(a)(b): x",
                      "feat!(a): x", "feat-x: y", "1fix: x", " feat: x", "feat: x ", "feat: x\nbody",
                      "Merge branch 'main'", "BREAKING CHANGE: x"):
            with self.subTest(title=title), self.assertRaises(SemverBumpError):
                parse_commit_title(title)

    def test_rejects_non_string(self) -> None:
        for value in (None, 1, b"feat: x"):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_commit_title(value)


class TestBumpLevel(unittest.TestCase):
    def test_empty_input_is_none(self) -> None:
        self.assertEqual(bump_level([]), BumpLevel.NONE)
        self.assertEqual(bump_level(iter(())), BumpLevel.NONE)

    def test_highest_level_wins_in_any_order(self) -> None:
        titles = ["docs: a", "fix: b", "feat: c", "refactor!: d"]
        for order in itertools.permutations(titles):
            with self.subTest(order=order):
                self.assertEqual(bump_level(order), BumpLevel.MAJOR)
        self.assertEqual(bump_level(["fix: a", "feat: b", "docs: c"]), BumpLevel.MINOR)

    def test_rejects_single_string_and_bad_records(self) -> None:
        with self.assertRaises(TypeError):
            bump_level("feat: x")
        with self.assertRaises(TypeError):
            bump_level(["feat: x", None])
        with self.assertRaises(SemverBumpError):
            bump_level(["feat: x", "oops"])


class TestNextVersion(unittest.TestCase):
    def test_release_bumps(self) -> None:
        cases = [
            ("1.2.3", ["fix: a"], "1.2.4"),
            ("1.2.3", ["perf: a", "docs: b"], "1.2.4"),
            ("1.2.3", ["feat: a", "fix: b"], "1.3.0"),
            ("1.2.3", ["feat!: a"], "2.0.0"),
            ("0.0.0", ["fix: a"], "0.0.1"),
            ("0.9.9", ["chore!: a"], "1.0.0"),
            ("1.2.3+build.7", ["fix: a"], "1.2.4"),
        ]
        for current, titles, expected in cases:
            with self.subTest(current=current, titles=titles):
                self.assertEqual(bump(current, titles), expected)

    def test_no_release_returns_current(self) -> None:
        current = parse_version("1.2.3-rc.1+b")
        self.assertIs(next_version(current, []), current)
        self.assertIs(next_version(current, ["docs: a", "ci: b"], prerelease="rc"), current)

    def test_accepts_version_instance(self) -> None:
        self.assertEqual(next_version(Version(1, 0, 0), ["feat: a"]), Version(1, 1, 0))

    def test_prerelease_is_promoted_when_it_covers_the_bump(self) -> None:
        cases = [
            ("1.2.4-rc.1", ["fix: a"], "1.2.4"),
            ("1.3.0-rc.1", ["feat: a"], "1.3.0"),
            ("1.3.0-rc.1", ["fix: a"], "1.3.0"),
            ("2.0.0-beta.3", ["feat!: a"], "2.0.0"),
        ]
        for current, titles, expected in cases:
            with self.subTest(current=current, titles=titles):
                self.assertEqual(bump(current, titles), expected)

    def test_prerelease_is_bumped_when_it_does_not_cover(self) -> None:
        self.assertEqual(bump("1.2.4-rc.1", ["feat: a"]), "1.3.0")
        self.assertEqual(bump("1.3.0-rc.1", ["feat!: a"]), "2.0.0")

    def test_requested_prerelease(self) -> None:
        cases = [
            ("1.2.3", ["feat: a"], "rc", "1.3.0-rc.1"),
            ("1.2.3", ["fix!: a"], "alpha", "2.0.0-alpha.1"),
            ("1.3.0-rc.1", ["fix: a"], "rc", "1.3.0-rc.2"),
            ("1.3.0-rc.9", ["feat: a"], "rc", "1.3.0-rc.10"),
            ("1.3.0-rc", ["fix: a"], "rc", "1.3.0-rc.1"),
            ("1.3.0-alpha.4", ["fix: a"], "beta", "1.3.0-beta.1"),
            ("1.3.0-rc.2", ["feat!: a"], "rc", "2.0.0-rc.1"),
            ("1.3.0-rc.2+b.1", ["fix: a"], "rc", "1.3.0-rc.3"),
            ("1.3.0-rc.1", ["fix: a"], "x-y", "1.3.0-x-y.1"),
        ]
        for current, titles, label, expected in cases:
            with self.subTest(current=current, label=label):
                self.assertEqual(bump(current, titles, label), expected)

    def test_rejects_prerelease_going_backwards(self) -> None:
        for current in ("1.3.0-beta.2", "1.3.0-rc.1.x"):
            with self.subTest(current=current), self.assertRaises(SemverBumpError):
                next_version(current, ["fix: a"], prerelease="alpha" if "beta" in current else "rc")

    def test_rejects_invalid_labels(self) -> None:
        for label in ("", "1", "007", "rc.1", "r c", "rc+1", "rc\n"):
            with self.subTest(label=label), self.assertRaises(SemverBumpError):
                next_version("1.0.0", ["fix: a"], prerelease=label)
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["fix: a"], prerelease=1)

    def test_rejects_invalid_current_and_titles(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0", ["fix: a"])
        with self.assertRaises(TypeError):
            next_version(None, ["fix: a"])
        with self.assertRaises(TypeError):
            next_version("1.0.0", "fix: a")
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["fix: a", "not conventional"])

    def test_is_deterministic(self) -> None:
        titles = ["fix: a", "feat(x): b", "docs: c"]
        results = {bump("0.4.0", list(order), "rc") for order in itertools.permutations(titles)}
        self.assertEqual(results, {"0.5.0-rc.1"})


if __name__ == "__main__":
    unittest.main()
