import itertools
import unittest

from repo_ready.d30a_semver_bump_224 import (
    Bump,
    CommitTitle,
    SemverBumpError,
    Version,
    determine_bump,
    next_version,
    parse_commit_title,
    parse_version,
)


class TestParseVersion(unittest.TestCase):
    def test_parses_full_version(self) -> None:
        version = parse_version("1.2.3-rc.1+build.5")
        self.assertEqual(version, Version(1, 2, 3, ("rc", "1"), ("build", "5")))
        self.assertEqual(str(version), "1.2.3-rc.1+build.5")

    def test_boundary_values(self) -> None:
        self.assertEqual(parse_version("0.0.0"), Version(0, 0, 0))
        big = "9" * 30
        self.assertEqual(str(parse_version(f"{big}.0.{big}")), f"{big}.0.{big}")
        self.assertEqual(parse_version("1.0.0-0").prerelease, ("0",))
        self.assertEqual(parse_version("1.0.0-x-y.0a+001").build, ("001",))

    def test_rejects_malformed_versions(self) -> None:
        bad = [
            "",
            "1",
            "1.2",
            "1.2.3.4",
            "v1.2.3",
            " 1.2.3",
            "1.2.3 ",
            "1.2.3\n",
            "01.2.3",
            "1.02.3",
            "1.2.03",
            "-1.2.3",
            "1.2.3-",
            "1.2.3+",
            "1.2.3-rc..1",
            "1.2.3-rc.01",
            "1.2.3-rc_1",
            "1.2.3+bu ild",
            "1.2.3+a..b",
            "a.b.c",
            "1.2." + chr(0x663),
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(SemverBumpError):
                parse_version(text)

    def test_rejects_non_string(self) -> None:
        for value in (None, 1, b"1.2.3", ["1.2.3"]):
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
            Version(1, 0, 0, (), ("a+b",))
        for kwargs in ({"major": True}, {"minor": 1.0}, {"patch": "3"}):
            fields = {"major": 1, "minor": 0, "patch": 0, **kwargs}
            with self.subTest(kwargs=kwargs), self.assertRaises(TypeError):
                Version(**fields)
        with self.assertRaises(TypeError):
            Version(1, 0, 0, ["rc"])
        with self.assertRaises(TypeError):
            Version(1, 0, 0, (1,))

    def test_precedence_order_matches_spec(self) -> None:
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

    def test_build_metadata_ignored_in_precedence(self) -> None:
        self.assertEqual(
            parse_version("1.0.0+a").precedence_key(),
            parse_version("1.0.0+b").precedence_key(),
        )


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

    def test_bump_per_type(self) -> None:
        cases = {
            "feat: x": Bump.MINOR,
            "fix: x": Bump.PATCH,
            "perf(db): x": Bump.PATCH,
            "docs: x": Bump.NONE,
            "chore(deps): x": Bump.NONE,
            "refactor!: x": Bump.MAJOR,
        }
        for title, bump in cases.items():
            with self.subTest(title=title):
                self.assertIs(parse_commit_title(title).bump, bump)

    def test_rejects_malformed_titles(self) -> None:
        bad = [
            "",
            "feat",
            "feat:",
            "feat: ",
            "feat:no space",
            "feat:  leading space",
            "feat: trailing space ",
            "feat: x\n",
            "feat: line\nbreak",
            "feat: tab\there",
            "feat: line" + chr(0x2028) + "separator",
            "feat: next" + chr(0x85) + "line",
            "Feat: capitalised",
            "feature: unknown type",
            "feat(): empty scope",
            "feat(a b): spaced scope",
            "feat(api: unclosed",
            "feat!(api): marker before scope",
            "feat!!: double marker",
            " feat: leading space",
            "Merge branch 'main'",
        ]
        for title in bad:
            with self.subTest(title=title), self.assertRaises(SemverBumpError):
                parse_commit_title(title)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_commit_title(None)


class TestDetermineBump(unittest.TestCase):
    def test_empty_is_none(self) -> None:
        self.assertIs(determine_bump([]), Bump.NONE)
        self.assertIs(determine_bump(iter(())), Bump.NONE)

    def test_largest_bump_wins_in_any_order(self) -> None:
        titles = ["docs: readme", "fix: crash", "feat: export", "chore: tidy"]
        for order in itertools.permutations(titles):
            with self.subTest(order=order):
                self.assertIs(determine_bump(order), Bump.MINOR)
        self.assertIs(determine_bump(titles + ["fix(core)!: rename"]), Bump.MAJOR)

    def test_reports_index_of_malformed_commit(self) -> None:
        with self.assertRaisesRegex(SemverBumpError, r"^commit 1: "):
            determine_bump(["fix: ok", "oops"])

    def test_rejects_bad_containers(self) -> None:
        for value in ("feat: x", b"feat: x", None, ["feat: x", 3]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                determine_bump(value)


class TestNextVersion(unittest.TestCase):
    def check(self, current: str, titles: list[str], expected: str, prerelease: str | None = None) -> None:
        self.assertEqual(str(next_version(current, titles, prerelease)), expected)

    def test_release_bumps(self) -> None:
        self.check("1.2.3", ["fix: a"], "1.2.4")
        self.check("1.2.3", ["feat: a", "fix: b"], "1.3.0")
        self.check("1.2.3", ["feat!: a"], "2.0.0")
        self.check("0.0.0", ["fix: a"], "0.0.1")
        self.check("0.9.9", ["feat(x)!: a"], "1.0.0")

    def test_accepts_version_instance(self) -> None:
        self.assertEqual(next_version(Version(1, 0, 0), ["fix: a"]), Version(1, 0, 1))

    def test_no_release_returns_current(self) -> None:
        self.check("1.2.3+meta", [], "1.2.3+meta")
        self.check("1.2.3", ["docs: a", "ci: b"], "1.2.3")
        self.check("1.2.0-rc.1", ["test: a"], "1.2.0-rc.1", prerelease="rc")

    def test_build_metadata_dropped_on_bump(self) -> None:
        self.check("1.2.3+exp.sha.5114f85", ["fix: a"], "1.2.4")

    def test_finishes_pending_prerelease(self) -> None:
        self.check("1.2.3-rc.1", ["fix: a"], "1.2.3")
        self.check("1.2.0-rc.1", ["feat: a"], "1.2.0")
        self.check("1.2.3-rc.1", ["feat: a"], "1.3.0")
        self.check("2.0.0-beta", ["feat!: a"], "2.0.0")
        self.check("2.1.0-beta", ["feat!: a"], "3.0.0")

    def test_starts_prerelease(self) -> None:
        self.check("1.2.3", ["fix: a"], "1.2.4-rc.1", prerelease="rc")
        self.check("1.2.3", ["feat: a"], "1.3.0-beta.1", prerelease="beta")
        self.check("1.2.3", ["feat!: a"], "2.0.0-alpha.1", prerelease="alpha")
        self.check("1.2.3-rc.4", ["feat: a"], "1.3.0-rc.1", prerelease="rc")

    def test_increments_prerelease_counter(self) -> None:
        self.check("1.3.0-rc.1", ["fix: a"], "1.3.0-rc.2", prerelease="rc")
        self.check("1.3.0-rc.9", ["feat: a"], "1.3.0-rc.10", prerelease="rc")
        self.check("2.0.0-rc.1", ["feat!: a"], "2.0.0-rc.2", prerelease="rc")

    def test_advances_prerelease_label(self) -> None:
        self.check("1.3.0-alpha.3", ["fix: a"], "1.3.0-beta.1", prerelease="beta")
        self.check("1.3.0-rc", ["fix: a"], "1.3.0-rc.1", prerelease="rc")

    def test_rejects_backward_prerelease(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.3.0-rc.1", ["fix: a"], "beta")
        with self.assertRaises(SemverBumpError):
            next_version("1.3.0-rc.1.x", ["fix: a"], "rc")

    def test_rejects_invalid_arguments(self) -> None:
        for label in ("", "1", "01", "rc.1", "r c", "rc\n", "rc_1"):
            with self.subTest(label=label), self.assertRaises(SemverBumpError):
                next_version("1.0.0", ["fix: a"], label)
        with self.assertRaises(TypeError):
            next_version("1.0.0", ["fix: a"], 1)
        with self.assertRaises(TypeError):
            next_version(None, ["fix: a"])
        with self.assertRaises(TypeError):
            next_version("1.0.0", "fix: a")
        with self.assertRaises(SemverBumpError):
            next_version("1.0", ["fix: a"])
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["fix: a", "bad title"])

    def test_is_deterministic(self) -> None:
        titles = ["fix: a", "feat: b", "docs: c"]
        results = {str(next_version("1.0.0", order, "rc")) for order in itertools.permutations(titles)}
        self.assertEqual(results, {"1.1.0-rc.1"})


if __name__ == "__main__":
    unittest.main()
