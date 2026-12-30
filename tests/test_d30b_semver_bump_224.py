import unittest

from repo_ready.d30b_semver_bump_224 import (
    BumpLevel,
    ConventionalCommit,
    SemverBumpError,
    Version,
    bump_level,
    next_version,
    parse_commit_title,
    parse_version,
)


class TestParseVersion(unittest.TestCase):
    def test_round_trips(self) -> None:
        texts = (
            "0.0.0", "1.2.3", "10.20.30", "1.0.0-rc.1", "1.0.0-alpha-1.0.x",
            "1.0.0+build.7", "1.0.0-0.3.7+exp.sha.5114f85",
        )
        for text in texts:
            with self.subTest(text=text):
                self.assertEqual(str(parse_version(text)), text)

    def test_fields(self) -> None:
        self.assertEqual(
            parse_version("1.2.3-rc.1+b.5"),
            Version(1, 2, 3, ("rc", "1"), ("b", "5")),
        )

    def test_large_numbers(self) -> None:
        self.assertEqual(parse_version("99999999999999999999.0.0").major, 99999999999999999999)

    def test_rejects_malformed(self) -> None:
        bad = [
            "", "1", "1.2", "1.2.3.4", "v1.2.3", " 1.2.3", "1.2.3 ", "1.2.3\n",
            "01.2.3", "1.02.3", "1.2.03", "-1.2.3", "1.2.3-", "1.2.3+", "1.2.3-rc..1",
            "1.2.3-01", "1.2.3-rc.01", "1.2.3+b..1", "1.2.3-rc_1", "a.b.c", "１.2.3",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(SemverBumpError):
                parse_version(text)

    def test_rejects_non_string(self) -> None:
        for value in (None, 1, b"1.2.3"):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_version(value)


class TestVersion(unittest.TestCase):
    def test_rejects_invalid_fields(self) -> None:
        cases = [
            (-1, 0, 0), (True, 0, 0), (1.0, 0, 0), ("1", 0, 0),
            (1, 0, 0, ("01",)), (1, 0, 0, ("",)), (1, 0, 0, ["rc"]), (1, 0, 0, (), ("a b",)),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(SemverBumpError):
                Version(*args)

    def test_precedence_follows_spec(self) -> None:
        ordered = [
            "1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta",
            "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0", "1.0.1", "1.1.0", "2.0.0",
        ]
        shuffled = list(reversed(ordered))
        result = sorted((parse_version(v) for v in shuffled), key=Version.precedence_key)
        self.assertEqual([str(v) for v in result], ordered)

    def test_build_metadata_ignored_for_precedence(self) -> None:
        self.assertEqual(parse_version("1.0.0+a").precedence_key(), parse_version("1.0.0+b").precedence_key())


class TestParseCommitTitle(unittest.TestCase):
    def test_happy_paths(self) -> None:
        self.assertEqual(parse_commit_title("feat: add x"), ConventionalCommit("feat", None, False, "add x"))
        self.assertEqual(
            parse_commit_title("Fix(api/v2)!: drop old field"),
            ConventionalCommit("fix", "api/v2", True, "drop old field"),
        )

    def test_levels(self) -> None:
        cases = {
            "feat: a": BumpLevel.MINOR,
            "fix: a": BumpLevel.PATCH,
            "perf: a": BumpLevel.PATCH,
            "docs: a": BumpLevel.NONE,
            "chore(deps): a": BumpLevel.NONE,
            "docs!: a": BumpLevel.MAJOR,
        }
        for title, level in cases.items():
            with self.subTest(title=title):
                self.assertIs(parse_commit_title(title).level, level)

    def test_rejects_malformed(self) -> None:
        bad = [
            "", "feat", "feat:", "feat: ", "feat:x", "feat : x", " feat: x", "feat: x ",
            "feat: x\n", "feat:  x", "feat(): x", "feat(a b): x", "feat(a)(b): x", "feat!!: x",
            "fe at: x", "feat1: x", "feat: a\nb", "feat: a\tb", "feat(\x00): x",
        ]
        for title in bad:
            with self.subTest(title=title), self.assertRaises(SemverBumpError):
                parse_commit_title(title)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit_title(None)


class TestBumpLevel(unittest.TestCase):
    def test_empty_is_none(self) -> None:
        self.assertIs(bump_level([]), BumpLevel.NONE)

    def test_takes_maximum_regardless_of_order(self) -> None:
        titles = ["docs: a", "fix: b", "feat: c", "chore: d"]
        self.assertIs(bump_level(titles), BumpLevel.MINOR)
        self.assertIs(bump_level(reversed(titles)), BumpLevel.MINOR)
        self.assertIs(bump_level(titles + ["refactor!: e"]), BumpLevel.MAJOR)

    def test_reports_index_of_malformed_title(self) -> None:
        with self.assertRaisesRegex(SemverBumpError, r"^commit 1: "):
            bump_level(["fix: ok", "oops"])

    def test_rejects_bad_containers_and_items(self) -> None:
        for titles in ("feat: x", b"feat: x", ["fix: a", 3]):
            with self.subTest(titles=titles), self.assertRaises(TypeError):
                bump_level(titles)


class TestNextVersion(unittest.TestCase):
    def check(self, current: str, titles: list[str], expected: str, prerelease: str | None = None) -> None:
        self.assertEqual(str(next_version(current, titles, prerelease)), expected)

    def test_stable_bumps(self) -> None:
        self.check("1.2.3", ["fix: a"], "1.2.4")
        self.check("1.2.3", ["fix: a", "feat: b"], "1.3.0")
        self.check("1.2.3", ["feat: b", "fix(x)!: c"], "2.0.0")
        self.check("0.0.0", ["fix: a"], "0.0.1")
        self.check("0.9.9", ["feat!: a"], "1.0.0")

    def test_no_release_returns_current(self) -> None:
        self.assertEqual(next_version("1.2.3", []), parse_version("1.2.3"))
        self.assertEqual(next_version("1.2.3-rc.1", ["docs: a", "ci: b"], "rc"), parse_version("1.2.3-rc.1"))

    def test_drops_build_metadata(self) -> None:
        self.check("1.2.3+build.9", ["fix: a"], "1.2.4")

    def test_accepts_version_instance(self) -> None:
        self.assertEqual(next_version(Version(1, 0, 0), ["feat: a"]), Version(1, 1, 0))

    def test_start_prerelease_from_stable(self) -> None:
        self.check("1.2.3", ["feat: a"], "1.3.0-rc.1", "rc")
        self.check("1.2.3", ["fix!: a"], "2.0.0-beta.1", "beta")

    def test_increment_prerelease_counter(self) -> None:
        self.check("1.3.0-rc.1", ["fix: a"], "1.3.0-rc.2", "rc")
        self.check("1.3.0-rc.9", ["feat: a"], "1.3.0-rc.10", "rc")

    def test_switch_prerelease_label_resets_counter(self) -> None:
        self.check("1.3.0-beta.4", ["fix: a"], "1.3.0-rc.1", "rc")
        self.check("1.3.0-rc", ["fix: a"], "1.3.0-rc.1", "rc")

    def test_prerelease_escalates_when_bump_exceeds_carried_level(self) -> None:
        self.check("1.2.4-rc.1", ["feat: a"], "1.3.0-rc.1", "rc")
        self.check("1.3.0-rc.2", ["feat!: a"], "2.0.0-rc.1", "rc")
        self.check("2.0.0-rc.2", ["feat!: a"], "2.0.0-rc.3", "rc")

    def test_graduates_prerelease(self) -> None:
        self.check("1.3.0-rc.2", ["fix: a"], "1.3.0")
        self.check("1.3.0-rc.2", ["feat: a"], "1.3.0")
        self.check("1.2.4-rc.2", ["feat: a"], "1.3.0")
        self.check("1.3.0-rc.2", ["fix!: a"], "2.0.0")

    def test_refuses_backward_prerelease(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.3.0-rc.1", ["fix: a"], "alpha")

    def test_rejects_invalid_prerelease_label(self) -> None:
        for label in ("", "1", "01", "rc.1", "rc ", "rc\n", "r_c", "ŕc"):
            with self.subTest(label=label), self.assertRaises(SemverBumpError):
                next_version("1.0.0", ["fix: a"], label)
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["fix: a"], 1)

    def test_rejects_invalid_current_and_titles(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0", ["fix: a"])
        with self.assertRaises(TypeError):
            next_version((1, 0, 0), ["fix: a"])
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["fix: a", "not conventional"])

    def test_deterministic(self) -> None:
        titles = ["fix: a", "feat(ui): b", "docs: c"]
        self.assertEqual(next_version("1.0.0", titles, "rc"), next_version("1.0.0", list(reversed(titles)), "rc"))


if __name__ == "__main__":
    unittest.main()
