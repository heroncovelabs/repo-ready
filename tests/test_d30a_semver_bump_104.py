import unittest

from repo_ready.d30a_semver_bump_104 import (
    BumpLevel,
    CommitTitle,
    Version,
    bump_level,
    next_version,
    parse_commit_title,
    parse_version,
)


class TestParseVersion(unittest.TestCase):
    def test_parses_core_prerelease_and_build(self) -> None:
        self.assertEqual(parse_version("1.2.3"), Version(1, 2, 3))
        self.assertEqual(
            parse_version("1.0.0-rc.1+build.5"),
            Version(1, 0, 0, ("rc", "1"), ("build", "5")),
        )
        self.assertEqual(parse_version("0.0.0-0.x-y.0a"), Version(0, 0, 0, ("0", "x-y", "0a")))
        self.assertEqual(parse_version("1.0.0+001"), Version(1, 0, 0, (), ("001",)))

    def test_round_trips_to_string(self) -> None:
        for text in ("0.0.0", "10.20.30", "1.0.0-alpha.1", "1.0.0-x.7.z.92+exp.sha.5114f85", "1.0.0+20130313144700"):
            with self.subTest(text=text):
                self.assertEqual(str(parse_version(text)), text)

    def test_large_numbers(self) -> None:
        big = "99999999999999999999"
        self.assertEqual(parse_version(f"{big}.0.1").major, int(big))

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
            "-1.2.3",
            " 1.2.3",
            "1.2.3 ",
            "1.2.3\n",
            "1.2.3-",
            "1.2.3+",
            "1.2.3-01",
            "1.2.3-rc..1",
            "1.2.3-rc.",
            "1.2.3-.rc",
            "1.2.3+build..1",
            "1.2.3-rc_1",
            "1.2.3+a+b",
            "1.2.3-é",
            "1.2.3-١",
            "a.b.c",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_version(text)

    def test_rejects_non_string(self) -> None:
        for value in (None, 1, b"1.2.3", Version(1, 2, 3)):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_version(value)


class TestVersion(unittest.TestCase):
    def test_validates_fields(self) -> None:
        with self.assertRaises(ValueError):
            Version(-1, 0, 0)
        with self.assertRaises(TypeError):
            Version(True, 0, 0)
        with self.assertRaises(TypeError):
            Version(1.0, 0, 0)
        with self.assertRaises(TypeError):
            Version(1, 0, 0, ["rc"])
        with self.assertRaises(TypeError):
            Version(1, 0, 0, (1,))
        for prerelease in (("",), ("01",), ("a.b",), ("rc+1",)):
            with self.subTest(prerelease=prerelease), self.assertRaises(ValueError):
                Version(1, 0, 0, prerelease)
        for build in (("",), ("a b",), ("x.y",)):
            with self.subTest(build=build), self.assertRaises(ValueError):
                Version(1, 0, 0, (), build)

    def test_core_drops_prerelease_and_build(self) -> None:
        self.assertEqual(parse_version("2.1.0-rc.1+b").core, Version(2, 1, 0))

    def test_precedence_matches_semver_spec(self) -> None:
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
        versions = [parse_version(text) for text in reversed(ordered)]
        self.assertEqual([str(v) for v in sorted(versions, key=Version.precedence_key)], ordered)

    def test_precedence_ignores_build(self) -> None:
        self.assertEqual(
            parse_version("1.0.0+a").precedence_key(),
            parse_version("1.0.0+b").precedence_key(),
        )


class TestParseCommitTitle(unittest.TestCase):
    def test_parses_parts(self) -> None:
        self.assertEqual(
            parse_commit_title("feat(api/v2): add endpoint"),
            CommitTitle(type="feat", scope="api/v2", breaking=False, description="add endpoint"),
        )
        self.assertEqual(
            parse_commit_title("FIX!: drop python 3.8"),
            CommitTitle(type="fix", scope=None, breaking=True, description="drop python 3.8"),
        )
        self.assertEqual(parse_commit_title("refactor(core)!: x").scope, "core")

    def test_levels(self) -> None:
        cases = {
            "feat: a": BumpLevel.MINOR,
            "fix: a": BumpLevel.PATCH,
            "perf: a": BumpLevel.PATCH,
            "docs: a": BumpLevel.NONE,
            "chore(deps): a": BumpLevel.NONE,
            "docs!: a": BumpLevel.MAJOR,
            "feat(x)!: a": BumpLevel.MAJOR,
        }
        for title, level in cases.items():
            with self.subTest(title=title):
                self.assertIs(parse_commit_title(title).level, level)

    def test_rejects_malformed(self) -> None:
        bad = [
            "",
            "feat",
            "feat:",
            "feat: ",
            "feat:add",
            "feat:  add",
            "feat: add ",
            " feat: add",
            "feat : add",
            "feat(): add",
            "feat( api): add",
            "feat(a b): add",
            "feat(api: add",
            "feat(a)(b): add",
            "feat!!: add",
            "feat!(api): add",
            "feat-x: add",
            "fe at: add",
            "1feat: add",
            "feat: add\n",
            "feat: add\nbody",
            "feat: add\r",
            "Merge branch 'main'",
        ]
        for title in bad:
            with self.subTest(title=title), self.assertRaises(ValueError):
                parse_commit_title(title)

    def test_rejects_non_string(self) -> None:
        for value in (None, 3, b"feat: a"):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_commit_title(value)


class TestBumpLevel(unittest.TestCase):
    def test_empty_is_none(self) -> None:
        self.assertIs(bump_level([]), BumpLevel.NONE)
        self.assertIs(bump_level(iter(())), BumpLevel.NONE)

    def test_highest_wins_regardless_of_order(self) -> None:
        titles = ["docs: a", "fix: b", "feat: c", "chore: d"]
        self.assertIs(bump_level(titles), BumpLevel.MINOR)
        self.assertIs(bump_level(reversed(titles)), BumpLevel.MINOR)
        self.assertIs(bump_level(titles + ["fix!: e"]), BumpLevel.MAJOR)

    def test_reports_index_of_malformed_title(self) -> None:
        with self.assertRaisesRegex(ValueError, "commit 1"):
            bump_level(["feat: ok", "not conventional"])
        with self.assertRaisesRegex(TypeError, "commit 0"):
            bump_level([None])

    def test_rejects_single_string(self) -> None:
        with self.assertRaises(TypeError):
            bump_level("feat: a")
        with self.assertRaises(TypeError):
            bump_level(None)


class TestNextVersion(unittest.TestCase):
    def check(self, current: str, titles: list[str], expected: str, **kwargs) -> None:
        self.assertEqual(str(next_version(current, titles, **kwargs)), expected)

    def test_release_bumps(self) -> None:
        self.check("1.2.3", ["fix: a"], "1.2.4")
        self.check("1.2.3", ["perf: a", "docs: b"], "1.2.4")
        self.check("1.2.3", ["fix: a", "feat: b"], "1.3.0")
        self.check("1.2.3", ["feat: a", "fix(x)!: b"], "2.0.0")
        self.check("0.0.0", ["fix: a"], "0.0.1")
        self.check("0.9.9", ["feat!: a"], "1.0.0")

    def test_no_bump_returns_current_unchanged(self) -> None:
        for current in ("1.2.3", "1.2.3-rc.1+b.1"):
            with self.subTest(current=current):
                self.assertEqual(next_version(current, []), parse_version(current))
                self.assertEqual(next_version(current, ["docs: a", "chore: b"], prerelease="rc"), parse_version(current))

    def test_accepts_version_instance_and_drops_build(self) -> None:
        self.assertEqual(next_version(Version(1, 0, 0, (), ("sha",)), ["fix: a"]), Version(1, 0, 1))

    def test_start_prerelease_from_release(self) -> None:
        self.check("1.2.3", ["feat: a"], "1.3.0-rc.1", prerelease="rc")
        self.check("1.2.3", ["fix!: a"], "2.0.0-beta.1", prerelease="beta")

    def test_increment_prerelease_counter(self) -> None:
        self.check("1.3.0-rc.1", ["fix: a"], "1.3.0-rc.2", prerelease="rc")
        self.check("1.3.0-rc.9", ["feat: a"], "1.3.0-rc.10", prerelease="rc")
        self.check("1.3.0-rc", ["fix: a"], "1.3.0-rc.1", prerelease="rc")

    def test_change_prerelease_label(self) -> None:
        self.check("1.3.0-beta.4", ["fix: a"], "1.3.0-rc.1", prerelease="rc")
        with self.assertRaises(ValueError):
            next_version("1.3.0-beta.4", ["fix: a"], prerelease="alpha")

    def test_prerelease_core_moves_only_for_larger_bump(self) -> None:
        self.check("1.2.4-rc.1", ["fix: a"], "1.2.4-rc.2", prerelease="rc")
        self.check("1.2.4-rc.1", ["feat: a"], "1.3.0-rc.1", prerelease="rc")
        self.check("1.3.0-rc.2", ["feat!: a"], "2.0.0-rc.1", prerelease="rc")
        self.check("2.0.0-rc.1", ["feat!: a"], "2.0.0-rc.2", prerelease="rc")

    def test_finalise_prerelease(self) -> None:
        self.check("1.3.0-rc.2", ["fix: a"], "1.3.0")
        self.check("1.3.0-rc.2", ["feat: a"], "1.3.0")
        self.check("1.3.0-rc.2", ["feat!: a"], "2.0.0")
        self.check("2.0.0-alpha", ["feat!: a"], "2.0.0")

    def test_is_deterministic(self) -> None:
        titles = ["fix: a", "feat(x): b", "docs: c"]
        self.assertEqual(next_version("1.0.0", titles), next_version("1.0.0", list(reversed(titles))))

    def test_rejects_invalid_current(self) -> None:
        with self.assertRaises(ValueError):
            next_version("v1.0.0", ["fix: a"])
        for current in (None, 1, (1, 0, 0)):
            with self.subTest(current=current), self.assertRaises(TypeError):
                next_version(current, ["fix: a"])

    def test_rejects_invalid_prerelease_label(self) -> None:
        for label in ("", "1", "01", "rc.1", "rc+1", "rc ", "rc\n", "é"):
            with self.subTest(label=label), self.assertRaises(ValueError):
                next_version("1.0.0", ["fix: a"], prerelease=label)
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["fix: a"], prerelease=1)

    def test_rejects_malformed_titles(self) -> None:
        with self.assertRaises(ValueError):
            next_version("1.0.0", ["fix: a", "wip"])
        with self.assertRaises(TypeError):
            next_version("1.0.0", "fix: a")


if __name__ == "__main__":
    unittest.main()
