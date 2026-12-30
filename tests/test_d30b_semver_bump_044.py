import unittest

from repo_ready.d30b_semver_bump_044 import (
    BumpLevel,
    Commit,
    SemverBumpError,
    Version,
    bump_level,
    next_version,
    parse_commit_title,
    parse_version,
)


def bump(current: str, titles: list[str], **kwargs) -> str:
    return str(next_version(current, titles, **kwargs).next)


class TestParseVersion(unittest.TestCase):
    def test_parses_full_version(self) -> None:
        version = parse_version("1.2.3-rc.1+build.007")
        self.assertEqual(version, Version(1, 2, 3, ("rc", "1"), ("build", "007")))
        self.assertEqual(str(version), "1.2.3-rc.1+build.007")

    def test_boundary_values(self) -> None:
        self.assertEqual(parse_version("0.0.0"), Version(0, 0, 0))
        big = "18446744073709551616"
        self.assertEqual(str(parse_version(f"{big}.0.{big}")), f"{big}.0.{big}")
        self.assertEqual(parse_version("1.0.0-0A.is.legal").prerelease, ("0A", "is", "legal"))
        self.assertEqual(parse_version("1.0.0--").prerelease, ("-",))

    def test_rejects_malformed_versions(self) -> None:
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
            " 1.2.3",
            "1.2.3 ",
            "1.2.3\n",
            "1.2.3-",
            "1.2.3-rc..1",
            "1.2.3-rc.01",
            "1.2.3-rc.",
            "1.2.3+",
            "1.2.3+build..1",
            "1.2.3-rc_1",
            "1.2.3-rc.1+",
            "1.2.3-١",
            "١.2.3",
            "1.x.3",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(SemverBumpError):
                parse_version(text)

    def test_rejects_non_strings(self) -> None:
        for value in (None, 1, b"1.2.3", (1, 2, 3)):
            with self.subTest(value=value), self.assertRaises(SemverBumpError):
                parse_version(value)

    def test_dataclass_validation(self) -> None:
        bad = [
            (-1, 0, 0),
            (True, 0, 0),
            (1.0, 0, 0),
            (0, "1", 0),
            (0, 0, 0, ["rc"]),
            (0, 0, 0, ("01",)),
            (0, 0, 0, ("",)),
            (0, 0, 0, (), ("a b",)),
        ]
        for args in bad:
            with self.subTest(args=args), self.assertRaises(SemverBumpError):
                Version(*args)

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
        keys = [parse_version(text).precedence_key() for text in ordered]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(len(set(keys)), len(keys))
        self.assertEqual(
            parse_version("1.0.0+a").precedence_key(),
            parse_version("1.0.0+b").precedence_key(),
        )


class TestParseCommitTitle(unittest.TestCase):
    def test_parses_parts(self) -> None:
        self.assertEqual(
            parse_commit_title("feat(api/v2)!: drop legacy endpoints"),
            Commit(type="feat", scope="api/v2", breaking=True, description="drop legacy endpoints"),
        )
        self.assertEqual(
            parse_commit_title("fix: handle  empty: input"),
            Commit(type="fix", scope=None, breaking=False, description="handle  empty: input"),
        )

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
        bad = [
            "",
            "feat",
            "feat:",
            "feat: ",
            "feat:x",
            "feat:  x",
            "feat: x ",
            "feat: x\n",
            "feat: x\ny",
            "feat: x\ty",
            " feat: x",
            "Feat: x",
            "FEAT: x",
            "feat(): x",
            "feat( api): x",
            "feat(api: x",
            "feat(a)(b): x",
            "feat!!: x",
            "feat !: x",
            "feat (api): x",
            "feature: x",
            "wip: x",
            "BREAKING CHANGE: x",
        ]
        for title in bad:
            with self.subTest(title=title), self.assertRaises(SemverBumpError):
                parse_commit_title(title)

    def test_rejects_non_strings(self) -> None:
        for value in (None, 3, b"feat: x"):
            with self.subTest(value=value), self.assertRaises(SemverBumpError):
                parse_commit_title(value)


class TestBumpLevel(unittest.TestCase):
    def test_empty_is_none(self) -> None:
        self.assertEqual(bump_level([]), BumpLevel.NONE)

    def test_highest_wins_regardless_of_order(self) -> None:
        titles = ["fix: a", "feat: b", "docs: c"]
        self.assertEqual(bump_level(titles), BumpLevel.MINOR)
        self.assertEqual(bump_level(reversed(titles)), BumpLevel.MINOR)
        self.assertEqual(bump_level(iter(["docs: a", "refactor!: b"])), BumpLevel.MAJOR)

    def test_rejects_bad_iterables(self) -> None:
        for value in ("feat: x", b"feat: x", None, 5):
            with self.subTest(value=value), self.assertRaises(SemverBumpError):
                bump_level(value)


class TestNextVersion(unittest.TestCase):
    def test_release_bumps(self) -> None:
        self.assertEqual(bump("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(bump("1.2.3", ["feat: a", "fix: b"]), "1.3.0")
        self.assertEqual(bump("1.2.3", ["fix!: a"]), "2.0.0")
        self.assertEqual(bump("0.0.0", ["feat: a"]), "0.1.0")
        self.assertEqual(bump("0.9.9", ["perf!: a"]), "1.0.0")

    def test_no_release_when_nothing_relevant(self) -> None:
        for titles in ([], ["docs: a", "chore: b"]):
            with self.subTest(titles=titles):
                result = next_version("1.2.3-rc.1", titles, prerelease="rc")
                self.assertFalse(result.changed)
                self.assertEqual(result.next, result.current)
                self.assertEqual(result.level, BumpLevel.NONE)
                self.assertEqual(result.drivers, ())

    def test_result_details_and_drivers_in_input_order(self) -> None:
        result = next_version("1.0.0", ["feat(b): two", "fix: one", "feat(a): three"])
        self.assertTrue(result.changed)
        self.assertEqual(result.current, Version(1, 0, 0))
        self.assertEqual(result.level, BumpLevel.MINOR)
        self.assertEqual(len(result.commits), 3)
        self.assertEqual([c.scope for c in result.drivers], ["b", "a"])

    def test_order_independent(self) -> None:
        titles = ["docs: a", "fix: b", "feat: c"]
        self.assertEqual(bump("2.4.6", titles), bump("2.4.6", list(reversed(titles))))

    def test_build_metadata_is_dropped(self) -> None:
        self.assertEqual(bump("1.2.3+sha.abc", ["fix: a"]), "1.2.4")

    def test_accepts_version_instance(self) -> None:
        self.assertEqual(str(next_version(Version(1, 0, 0), ["feat: a"]).next), "1.1.0")

    def test_start_prerelease_from_release(self) -> None:
        self.assertEqual(bump("1.2.3", ["fix: a"], prerelease="rc"), "1.2.4-rc.1")
        self.assertEqual(bump("1.2.3", ["feat: a"], prerelease="beta"), "1.3.0-beta.1")
        self.assertEqual(bump("1.2.3", ["feat!: a"], prerelease="alpha"), "2.0.0-alpha.1")

    def test_prerelease_counter_advances_when_covered(self) -> None:
        self.assertEqual(bump("1.3.0-rc.1", ["fix: a"], prerelease="rc"), "1.3.0-rc.2")
        self.assertEqual(bump("1.3.0-rc.9", ["feat: a"], prerelease="rc"), "1.3.0-rc.10")
        self.assertEqual(bump("2.0.0-rc.1", ["feat!: a"], prerelease="rc"), "2.0.0-rc.2")
        self.assertEqual(bump("1.2.4-rc.1", ["fix: a"], prerelease="rc"), "1.2.4-rc.2")

    def test_prerelease_moves_base_when_not_covered(self) -> None:
        self.assertEqual(bump("1.2.4-rc.3", ["feat: a"], prerelease="rc"), "1.3.0-rc.1")
        self.assertEqual(bump("1.3.0-rc.3", ["feat!: a"], prerelease="rc"), "2.0.0-rc.1")

    def test_channel_change_and_bare_channel(self) -> None:
        self.assertEqual(bump("1.3.0-beta.4", ["fix: a"], prerelease="rc"), "1.3.0-rc.1")
        self.assertEqual(bump("1.3.0-rc", ["fix: a"], prerelease="rc"), "1.3.0-rc.1")
    def test_graduates_prerelease(self) -> None:
        self.assertEqual(bump("1.3.0-rc.2", ["fix: a"]), "1.3.0")
        self.assertEqual(bump("1.3.0-rc.2", ["feat: a"]), "1.3.0")
        self.assertEqual(bump("1.2.4-rc.2", ["feat: a"]), "1.3.0")
        self.assertEqual(bump("1.3.0-rc.2", ["feat!: a"]), "2.0.0")
        self.assertEqual(bump("2.0.0-rc.2", ["feat!: a"]), "2.0.0")

    def test_refuses_lower_precedence(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.3.0-rc.1", ["fix: a"], prerelease="beta")
        with self.assertRaises(SemverBumpError):
            next_version("1.3.0-rc.1.2", ["fix: a"], prerelease="rc")

    def test_rejects_invalid_channels(self) -> None:
        for channel in ("", "1", "rc.1", "rc ", "rc\n", "r_c", "-rc", 1, b"rc"):
            with self.subTest(channel=channel), self.assertRaises(SemverBumpError):
                next_version("1.0.0", ["fix: a"], prerelease=channel)

    def test_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("v1.0.0", ["fix: a"])
        with self.assertRaises(SemverBumpError):
            next_version(None, ["fix: a"])
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", "fix: a")
        with self.assertRaisesRegex(SemverBumpError, r"^commit 1: "):
            next_version("1.0.0", ["fix: a", "oops", "feat: b"])
        with self.assertRaisesRegex(SemverBumpError, r"^commit 0: "):
            next_version("1.0.0", [None])

    def test_is_deterministic(self) -> None:
        args = ("1.2.3-beta.2", ["fix: a", "feat(x): b"])
        self.assertEqual(next_version(*args, prerelease="rc"), next_version(*args, prerelease="rc"))


if __name__ == "__main__":
    unittest.main()
