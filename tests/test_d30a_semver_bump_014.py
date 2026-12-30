import dataclasses
import unittest

from repo_ready.d30a_semver_bump_014 import (
    BumpLevel,
    CommitTitle,
    SemverBumpError,
    Version,
    bump_level,
    next_version,
    parse_commit_title,
    parse_version,
)


class TestParseVersion(unittest.TestCase):
    def test_core_version(self) -> None:
        self.assertEqual(parse_version("1.2.3"), Version(1, 2, 3))

    def test_zero_and_large_components(self) -> None:
        self.assertEqual(parse_version("0.0.0"), Version(0, 0, 0))
        big = 10**30
        self.assertEqual(parse_version(f"{big}.0.{big}"), Version(big, 0, big))

    def test_prerelease_and_build(self) -> None:
        version = parse_version("1.0.0-rc.1+build.5.x-y")
        self.assertEqual(version.prerelease, ("rc", "1"))
        self.assertEqual(version.build, ("build", "5", "x-y"))
        self.assertEqual(str(version), "1.0.0-rc.1+build.5.x-y")

    def test_prerelease_identifier_forms(self) -> None:
        for text in ("1.0.0-0", "1.0.0-0a", "1.0.0--", "1.0.0-x-1.0.10", "1.0.0+001"):
            with self.subTest(text=text):
                self.assertEqual(str(parse_version(text)), text)

    def test_malformed_versions(self) -> None:
        bad = [
            "",
            "1",
            "1.2",
            "1.2.3.4",
            "v1.2.3",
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
            "1.2.3-r c",
            "1.2.3-rc_1",
            " 1.2.3",
            "1.2.3 ",
            "1.2.3\n",
            "1.2.3-rc\n",
            "1.2.3+b\n",
            "1.a.3",
            "١.2.3",
        ]
        for text in bad:
            with self.subTest(text=text):
                with self.assertRaises(SemverBumpError):
                    parse_version(text)

    def test_non_string(self) -> None:
        for value in (None, 1, b"1.2.3", Version(1, 2, 3)):
            with self.subTest(value=value):
                with self.assertRaises(SemverBumpError):
                    parse_version(value)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_version("nope")


class TestVersion(unittest.TestCase):
    def test_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            Version(1, 0, 0).major = 2  # type: ignore[misc]

    def test_constructor_validation(self) -> None:
        bad_calls = [
            lambda: Version(-1, 0, 0),
            lambda: Version(0, -1, 0),
            lambda: Version(0, 0, -1),
            lambda: Version(True, 0, 0),
            lambda: Version(1.0, 0, 0),  # type: ignore[arg-type]
            lambda: Version("1", 0, 0),  # type: ignore[arg-type]
            lambda: Version(1, 0, 0, ["rc"]),  # type: ignore[arg-type]
            lambda: Version(1, 0, 0, ("",)),
            lambda: Version(1, 0, 0, ("01",)),
            lambda: Version(1, 0, 0, ("rc.1",)),
            lambda: Version(1, 0, 0, ("rc\n",)),
            lambda: Version(1, 0, 0, (1,)),  # type: ignore[arg-type]
            lambda: Version(1, 0, 0, (), ("",)),
            lambda: Version(1, 0, 0, (), ("a+b",)),
        ]
        for index, call in enumerate(bad_calls):
            with self.subTest(index=index):
                with self.assertRaises(SemverBumpError):
                    call()

    def test_core_drops_metadata(self) -> None:
        self.assertEqual(parse_version("1.2.3-rc.1+b").core, Version(1, 2, 3))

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
        shuffled = [parse_version(text) for text in reversed(ordered)]
        result = sorted(shuffled, key=Version.precedence_key)
        self.assertEqual([str(v) for v in result], ordered)

    def test_precedence_ignores_build(self) -> None:
        a, b = parse_version("1.0.0+a"), parse_version("1.0.0+b")
        self.assertEqual(a.precedence_key(), b.precedence_key())


class TestParseCommitTitle(unittest.TestCase):
    def test_simple(self) -> None:
        self.assertEqual(
            parse_commit_title("fix: handle empty input"),
            CommitTitle("fix", None, False, "handle empty input"),
        )

    def test_scope_and_breaking(self) -> None:
        commit = parse_commit_title("feat(api/v2.core-x)!: drop legacy endpoints")
        self.assertEqual(commit.type, "feat")
        self.assertEqual(commit.scope, "api/v2.core-x")
        self.assertTrue(commit.breaking)
        self.assertEqual(commit.level, BumpLevel.MAJOR)

    def test_levels_by_type(self) -> None:
        expected = {
            "feat": BumpLevel.MINOR,
            "fix": BumpLevel.PATCH,
            "perf": BumpLevel.PATCH,
            "revert": BumpLevel.PATCH,
            "build": BumpLevel.NONE,
            "chore": BumpLevel.NONE,
            "ci": BumpLevel.NONE,
            "docs": BumpLevel.NONE,
            "refactor": BumpLevel.NONE,
            "style": BumpLevel.NONE,
            "test": BumpLevel.NONE,
        }
        for commit_type, level in expected.items():
            with self.subTest(type=commit_type):
                self.assertEqual(parse_commit_title(f"{commit_type}: x").level, level)
                self.assertEqual(parse_commit_title(f"{commit_type}!: x").level, BumpLevel.MAJOR)

    def test_malformed_titles(self) -> None:
        bad = [
            "",
            "fix",
            "fix:",
            "fix: ",
            "fix:no space",
            "fix:  leading space",
            "fix: trailing space ",
            "fix: line\n",
            "fix: two\nlines",
            "fix: carriage\rreturn",
            "fix: tab\tinside",
            "fix: line separator",
            "Fix: capitalised",
            "FEAT: shouting",
            " fix: leading",
            "fix (scope): space",
            "fix(): empty scope",
            "fix(a b): spaced scope",
            "fix((a)): nested",
            "fix(a)(b): two scopes",
            "fix!!: double bang",
            "fix!(scope): bang first",
            "fix : space before colon",
            "fe at: split type",
            "feat1: digit",
            "unknown: type",
            "feature: not a known type",
        ]
        for title in bad:
            with self.subTest(title=title):
                with self.assertRaises(SemverBumpError):
                    parse_commit_title(title)

    def test_non_string(self) -> None:
        for value in (None, 3, b"fix: x"):
            with self.subTest(value=value):
                with self.assertRaises(SemverBumpError):
                    parse_commit_title(value)  # type: ignore[arg-type]


class TestBumpLevel(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(bump_level([]), BumpLevel.NONE)
        self.assertEqual(bump_level(iter(())), BumpLevel.NONE)

    def test_highest_wins_regardless_of_order(self) -> None:
        titles = ["docs: readme", "fix: bug", "feat: thing", "chore: tidy"]
        self.assertEqual(bump_level(titles), BumpLevel.MINOR)
        self.assertEqual(bump_level(reversed(titles)), BumpLevel.MINOR)
        self.assertEqual(bump_level(titles + ["refactor!: rename"]), BumpLevel.MAJOR)

    def test_only_non_release_types(self) -> None:
        self.assertEqual(bump_level(["docs: a", "ci: b", "test: c"]), BumpLevel.NONE)

    def test_one_malformed_record_rejects_all(self) -> None:
        with self.assertRaises(SemverBumpError):
            bump_level(["feat: ok", "oops"])
        with self.assertRaises(SemverBumpError):
            bump_level(["feat: ok", None])  # type: ignore[list-item]

    def test_rejects_bare_string(self) -> None:
        for value in ("fix: x", b"fix: x"):
            with self.subTest(value=value):
                with self.assertRaises(SemverBumpError):
                    bump_level(value)  # type: ignore[arg-type]


class TestNextVersionStable(unittest.TestCase):
    def check(self, current: str, titles: list[str], expected: str) -> None:
        self.assertEqual(str(next_version(current, titles)), expected)

    def test_basic_bumps(self) -> None:
        self.check("1.2.3", ["fix: a"], "1.2.4")
        self.check("1.2.3", ["feat: a"], "1.3.0")
        self.check("1.2.3", ["fix!: a"], "2.0.0")
        self.check("0.0.0", ["fix: a"], "0.0.1")
        self.check("0.9.9", ["feat(x)!: a"], "1.0.0")

    def test_no_release_returns_current(self) -> None:
        current = parse_version("1.2.3-rc.1+b")
        self.assertIs(next_version(current, []), current)
        self.assertIs(next_version(current, ["docs: a"], prerelease="rc"), current)

    def test_accepts_version_object(self) -> None:
        self.assertEqual(next_version(Version(1, 0, 0), ["feat: a"]), Version(1, 1, 0))

    def test_build_metadata_dropped(self) -> None:
        self.check("1.2.3+build.7", ["fix: a"], "1.2.4")

    def test_large_numbers(self) -> None:
        big = 10**20
        self.check(f"{big}.0.0", ["fix: a"], f"{big}.0.1")

    def test_release_from_prerelease(self) -> None:
        self.check("1.2.3-rc.1", ["fix: a"], "1.2.3")
        self.check("1.2.3-rc.1", ["feat: a"], "1.3.0")
        self.check("1.2.3-rc.1", ["feat!: a"], "2.0.0")
        self.check("1.2.0-rc.1", ["fix: a"], "1.2.0")
        self.check("1.2.0-rc.1", ["feat: a"], "1.2.0")
        self.check("1.2.0-rc.1", ["feat!: a"], "2.0.0")
        self.check("2.0.0-rc.1", ["fix: a"], "2.0.0")
        self.check("2.0.0-rc.1", ["feat: a"], "2.0.0")
        self.check("2.0.0-rc.1", ["fix!: a"], "2.0.0")

    def test_deterministic(self) -> None:
        titles = ["fix: a", "feat: b", "docs: c"]
        results = {str(next_version("1.0.0", titles)) for _ in range(5)}
        results.add(str(next_version("1.0.0", list(reversed(titles)))))
        self.assertEqual(results, {"1.1.0"})


class TestNextVersionPrerelease(unittest.TestCase):
    def check(self, current: str, titles: list[str], label: str, expected: str) -> None:
        self.assertEqual(str(next_version(current, titles, prerelease=label)), expected)

    def test_start_prerelease(self) -> None:
        self.check("1.2.3", ["fix: a"], "rc", "1.2.4-rc.1")
        self.check("1.2.3", ["feat: a"], "beta", "1.3.0-beta.1")
        self.check("1.2.3", ["feat!: a"], "alpha", "2.0.0-alpha.1")
        self.check("1.2.3+b", ["fix: a"], "rc", "1.2.4-rc.1")

    def test_increment_counter(self) -> None:
        self.check("1.3.0-rc.1", ["fix: a"], "rc", "1.3.0-rc.2")
        self.check("1.3.0-rc.9", ["feat: a"], "rc", "1.3.0-rc.10")
        self.check("2.0.0-rc.4", ["fix!: a"], "rc", "2.0.0-rc.5")

    def test_escalate_target(self) -> None:
        self.check("1.2.4-rc.3", ["feat: a"], "rc", "1.3.0-rc.1")
        self.check("1.3.0-rc.3", ["feat!: a"], "rc", "2.0.0-rc.1")

    def test_switch_label_forwards(self) -> None:
        self.check("1.3.0-alpha.5", ["fix: a"], "beta", "1.3.0-beta.1")
        self.check("1.3.0-rc", ["fix: a"], "rc", "1.3.0-rc.1")

    def test_backwards_prerelease_rejected(self) -> None:
        for current, label in (("1.3.0-rc.2", "alpha"), ("1.3.0-rc.2.1", "rc"), ("1.3.0-rc.x", "rc")):
            with self.subTest(current=current, label=label):
                with self.assertRaises(SemverBumpError):
                    next_version(current, ["fix: a"], prerelease=label)

    def test_invalid_labels(self) -> None:
        for label in ("", "1", "01", "rc.1", "r c", "rc_1", "rc\n", "rc+b", 1, b"rc"):
            with self.subTest(label=label):
                with self.assertRaises(SemverBumpError):
                    next_version("1.0.0", ["fix: a"], prerelease=label)  # type: ignore[arg-type]

    def test_label_with_digits_and_hyphen(self) -> None:
        self.check("1.0.0", ["fix: a"], "rc-2", "1.0.1-rc-2.1")
        self.check("1.0.0", ["fix: a"], "2b", "1.0.1-2b.1")


class TestNextVersionErrors(unittest.TestCase):
    def test_invalid_current(self) -> None:
        for current in ("v1.0.0", "1.0", "", "1.0.0\n", None, 1, (1, 0, 0)):
            with self.subTest(current=current):
                with self.assertRaises(SemverBumpError):
                    next_version(current, ["fix: a"])  # type: ignore[arg-type]

    def test_invalid_titles(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", "fix: a")  # type: ignore[arg-type]
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["fix: a", "bad title"])
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["docs: a"], prerelease="rc.1")


if __name__ == "__main__":
    unittest.main()
