import unittest

from repo_ready.d28f_semver_bump_084 import (
    BumpLevel,
    ConventionalCommit,
    SemverBumpError,
    Version,
    bump_version,
    classify_commit,
    compare_versions,
    parse_commit_title,
    parse_version,
)


def bumped(current, titles, **kwargs) -> str:
    return str(bump_version(current, titles, **kwargs).version)


class TestParseVersion(unittest.TestCase):
    def test_round_trips_full_version(self) -> None:
        version = parse_version("1.2.3-rc.1+build.5")
        self.assertEqual(version, Version(1, 2, 3, ("rc", "1"), ("build", "5")))
        self.assertEqual(str(version), "1.2.3-rc.1+build.5")
        self.assertTrue(version.is_prerelease)

    def test_boundary_values(self) -> None:
        self.assertEqual(parse_version("0.0.0"), Version(0, 0, 0))
        big = 10**30
        self.assertEqual(parse_version(f"{big}.0.0").major, big)
        self.assertEqual(parse_version("1.0.0-0").prerelease, ("0",))
        self.assertEqual(parse_version("1.0.0+001").build, ("001",))
        self.assertEqual(parse_version("1.0.0-0a.-x").prerelease, ("0a", "-x"))

    def test_rejects_malformed(self) -> None:
        for text in (
            "",
            "1",
            "1.2",
            "1.2.3.4",
            "v1.2.3",
            " 1.2.3",
            "1.2.3\n",
            "01.2.3",
            "1.02.3",
            "1.2.03",
            "1.2.3-",
            "1.2.3-01",
            "1.2.3-rc..1",
            "1.2.3+",
            "1.2.3+a_b",
            "-1.2.3",
            "a.b.c",
        ):
            with self.subTest(text=text), self.assertRaises(SemverBumpError):
                parse_version(text)

    def test_rejects_non_string(self) -> None:
        for value in (None, 1, b"1.2.3", Version(1, 2, 3)):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_version(value)


class TestVersion(unittest.TestCase):
    def test_validates_fields(self) -> None:
        with self.assertRaises(SemverBumpError):
            Version(-1, 0, 0)
        with self.assertRaises(SemverBumpError):
            Version(1, 0, 0, ("01",))
        with self.assertRaises(SemverBumpError):
            Version(1, 0, 0, ("",))
        with self.assertRaises(SemverBumpError):
            Version(1, 0, 0, (), ("a b",))
        for kwargs in ({"major": True}, {"minor": 1.0}, {"patch": "3"}):
            fields = {"major": 1, "minor": 0, "patch": 0, **kwargs}
            with self.subTest(kwargs=kwargs), self.assertRaises(TypeError):
                Version(**fields)
        with self.assertRaises(TypeError):
            Version(1, 0, 0, ["rc"])
        with self.assertRaises(TypeError):
            Version(1, 0, 0, (), (1,))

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
            "1.0.1",
            "1.1.0",
            "2.0.0",
        ]
        shuffled = [ordered[i] for i in (5, 0, 10, 7, 2, 9, 1, 8, 4, 6, 3)]
        result = sorted((parse_version(v) for v in shuffled), key=Version.precedence_key)
        self.assertEqual([str(v) for v in result], ordered)

    def test_compare_ignores_build_metadata(self) -> None:
        self.assertEqual(compare_versions(parse_version("1.0.0+a"), parse_version("1.0.0+b")), 0)
        self.assertEqual(compare_versions(parse_version("1.0.0-rc.1"), parse_version("1.0.0")), -1)
        self.assertEqual(compare_versions(parse_version("1.10.0"), parse_version("1.9.0")), 1)
        with self.assertRaises(TypeError):
            compare_versions("1.0.0", parse_version("1.0.0"))


class TestParseCommitTitle(unittest.TestCase):
    def test_parses_type_scope_and_breaking(self) -> None:
        self.assertEqual(
            parse_commit_title("feat(api)!: drop v1 endpoints"),
            ConventionalCommit("feat", "api", True, "drop v1 endpoints"),
        )
        self.assertEqual(
            parse_commit_title("Fix: handle empty input"),
            ConventionalCommit("fix", None, False, "handle empty input"),
        )
        self.assertEqual(parse_commit_title("chore(deps-dev): bump x").scope, "deps-dev")
        self.assertEqual(parse_commit_title("docs(read me): typo").scope, "read me")

    def test_rejects_malformed_titles(self) -> None:
        for title in (
            "",
            "update stuff",
            "feat:",
            "feat: ",
            "feat:missing space",
            "feat : space before colon",
            "feat(): empty scope",
            "feat( api): padded scope",
            "feat(a(b)): nested scope",
            "feat!!: double bang",
            "!: no type",
            "1feat: digit first",
            " feat: leading space",
            "feat: trailing space ",
            "feat: two\nlines",
            "feat: trailing newline\n",
            "Merge branch 'main'",
        ):
            with self.subTest(title=title), self.assertRaises(SemverBumpError):
                parse_commit_title(title)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit_title(None)


class TestClassifyCommit(unittest.TestCase):
    def test_levels(self) -> None:
        cases = {
            "feat: a": BumpLevel.MINOR,
            "fix: a": BumpLevel.PATCH,
            "perf: a": BumpLevel.PATCH,
            "docs: a": BumpLevel.NONE,
            "chore(ci): a": BumpLevel.NONE,
            "docs!: a": BumpLevel.MAJOR,
            "FEAT: a": BumpLevel.MINOR,
        }
        for title, level in cases.items():
            with self.subTest(title=title):
                self.assertIs(classify_commit(parse_commit_title(title)), level)

    def test_rejects_non_commit(self) -> None:
        with self.assertRaises(TypeError):
            classify_commit("feat: a")


class TestBumpRelease(unittest.TestCase):
    def test_happy_paths(self) -> None:
        self.assertEqual(bumped("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(bumped("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(bumped("1.2.3", ["feat: b", "refactor!: c"]), "2.0.0")
        self.assertEqual(bumped("0.0.0", ["fix: a"]), "0.0.1")
        self.assertEqual(bumped("0.9.9", ["feat!: a"]), "1.0.0")

    def test_result_fields(self) -> None:
        result = bump_version(Version(1, 2, 3), ["docs: a", "feat(cli): b"])
        self.assertEqual(result.previous, Version(1, 2, 3))
        self.assertEqual(result.version, Version(1, 3, 0))
        self.assertIs(result.level, BumpLevel.MINOR)
        self.assertEqual([c.type for c in result.commits], ["docs", "feat"])
        self.assertEqual(result.ignored, ())
        self.assertTrue(result.changed)

    def test_empty_and_non_releasing_commits_keep_version(self) -> None:
        for titles in ([], (), iter([]), ["docs: a", "chore: b"]):
            with self.subTest(titles=titles):
                result = bump_version("1.2.3+build.7", titles)
                self.assertEqual(str(result.version), "1.2.3+build.7")
                self.assertIs(result.level, BumpLevel.NONE)
                self.assertFalse(result.changed)

    def test_build_metadata_is_dropped(self) -> None:
        self.assertEqual(bumped("1.2.3+build.7", ["fix: a"]), "1.2.4")

    def test_order_does_not_change_result(self) -> None:
        titles = ["fix: a", "feat: b", "docs: c", "perf: d"]
        expected = bumped("3.4.5", titles)
        for rotation in range(len(titles)):
            rotated = titles[rotation:] + titles[:rotation]
            with self.subTest(rotated=rotated):
                self.assertEqual(bumped("3.4.5", rotated), expected)
        self.assertEqual(bumped("3.4.5", list(reversed(titles))), expected)

    def test_accepts_generator_input(self) -> None:
        self.assertEqual(bumped("1.0.0", (t for t in ["fix: a"])), "1.0.1")


class TestBumpPrerelease(unittest.TestCase):
    def test_release_from_prerelease(self) -> None:
        self.assertEqual(bumped("1.2.3-rc.1", ["fix: a"]), "1.2.3")
        self.assertEqual(bumped("1.2.0-rc.1", ["feat: a"]), "1.2.0")
        self.assertEqual(bumped("1.2.3-rc.1", ["feat: a"]), "1.3.0")
        self.assertEqual(bumped("2.0.0-rc.1", ["feat!: a"]), "2.0.0")
        self.assertEqual(bumped("1.2.0-rc.1", ["feat!: a"]), "2.0.0")

    def test_enters_prerelease_channel(self) -> None:
        self.assertEqual(bumped("1.2.3", ["fix: a"], prerelease="rc"), "1.2.4-rc.1")
        self.assertEqual(bumped("1.2.3", ["feat: a"], prerelease="beta"), "1.3.0-beta.1")
        self.assertEqual(bumped("1.2.3", ["fix!: a"], prerelease="alpha"), "2.0.0-alpha.1")

    def test_continues_counter_on_same_channel_and_target(self) -> None:
        self.assertEqual(bumped("1.3.0-rc.1", ["fix: a"], prerelease="rc"), "1.3.0-rc.2")
        self.assertEqual(bumped("1.3.0-rc.9", ["feat: a"], prerelease="rc"), "1.3.0-rc.10")

    def test_restarts_counter_on_new_target_or_channel(self) -> None:
        self.assertEqual(bumped("1.2.3-rc.4", ["feat: a"], prerelease="rc"), "1.3.0-rc.1")
        self.assertEqual(bumped("1.3.0-beta.4", ["fix: a"], prerelease="rc"), "1.3.0-rc.1")
        self.assertEqual(bumped("1.3.0-rc", ["fix: a"], prerelease="rc"), "1.3.0-rc.1")

    def test_rejects_result_without_higher_precedence(self) -> None:
        for current, channel in (("1.3.0-beta.2", "alpha"), ("1.3.0-rc.1.5", "rc"), ("1.3.0-rc.x", "rc")):
            with self.subTest(current=current), self.assertRaises(SemverBumpError):
                bump_version(current, ["fix: a"], prerelease=channel)

    def test_no_release_ignores_channel(self) -> None:
        self.assertEqual(bumped("1.2.3", ["docs: a"], prerelease="rc"), "1.2.3")

    def test_rejects_invalid_channel(self) -> None:
        for channel in ("", "1", "rc.1", "r c", "rc_1", "rc+1"):
            with self.subTest(channel=channel), self.assertRaises(SemverBumpError):
                bump_version("1.0.0", ["fix: a"], prerelease=channel)
        with self.assertRaises(TypeError):
            bump_version("1.0.0", ["fix: a"], prerelease=1)


class TestBumpInvalidInput(unittest.TestCase):
    def test_strict_rejects_malformed_titles(self) -> None:
        with self.assertRaises(SemverBumpError):
            bump_version("1.0.0", ["feat: a", "wip"])

    def test_lenient_collects_malformed_titles(self) -> None:
        result = bump_version("1.0.0", ["wip", "fix: a", "Merge branch 'x'"], strict=False)
        self.assertEqual(str(result.version), "1.0.1")
        self.assertEqual(result.ignored, ("wip", "Merge branch 'x'"))
        self.assertEqual(len(result.commits), 1)

    def test_rejects_bad_types(self) -> None:
        cases = [
            (("1.0.0", "fix: a"), {}),
            (("1.0.0", b"fix: a"), {}),
            (("1.0.0", None), {}),
            (("1.0.0", [None]), {}),
            (("1.0.0", ["fix: a", 3]), {"strict": False}),
            ((None, []), {}),
            (((1, 0, 0), []), {}),
            (("1.0.0", []), {"strict": "yes"}),
        ]
        for args, kwargs in cases:
            with self.subTest(args=args, kwargs=kwargs), self.assertRaises(TypeError):
                bump_version(*args, **kwargs)

    def test_rejects_malformed_current_version(self) -> None:
        for current in ("", "v1.0.0", "1.0"):
            with self.subTest(current=current), self.assertRaises(SemverBumpError):
                bump_version(current, ["fix: a"])


if __name__ == "__main__":
    unittest.main()
