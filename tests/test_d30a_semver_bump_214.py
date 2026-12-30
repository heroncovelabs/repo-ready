import dataclasses
import unittest

from repo_ready.d30a_semver_bump_214 import (
    BumpLevel,
    CommitTitle,
    SemverBumpError,
    Version,
    bump_level,
    compare_versions,
    next_version,
    parse_commit_title,
    parse_version,
    sort_versions,
)


class TestParseVersion(unittest.TestCase):
    def test_plain_release(self) -> None:
        self.assertEqual(parse_version("1.2.3"), Version(1, 2, 3))

    def test_prerelease_and_build(self) -> None:
        version = parse_version("1.0.0-rc.1+build.5")
        self.assertEqual(version.prerelease, ("rc", "1"))
        self.assertEqual(version.build, ("build", "5"))
        self.assertEqual(str(version), "1.0.0-rc.1+build.5")

    def test_boundary_values(self) -> None:
        self.assertEqual(parse_version("0.0.0"), Version(0, 0, 0))
        big = "999999999999999999999"
        self.assertEqual(parse_version(f"{big}.0.0").major, int(big))
        self.assertEqual(parse_version("1.0.0-0").prerelease, ("0",))
        self.assertEqual(parse_version("1.0.0-0a.-x").prerelease, ("0a", "-x"))
        self.assertEqual(parse_version("1.0.0+001").build, ("001",))

    def test_round_trip(self) -> None:
        for text in ("0.1.0", "10.20.30", "1.0.0-alpha.beta.1", "1.0.0+exp.sha.5114f85"):
            self.assertEqual(str(parse_version(text)), text)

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
            "1.2.3-",
            "1.2.3+",
            "1.2.3-rc..1",
            "1.2.3-rc.",
            "1.2.3-.rc",
            "1.2.3-01",
            "1.2.3-rc.01",
            "1.2.3+build..1",
            "1.2.3-rc_1",
            " 1.2.3",
            "1.2.3 ",
            "1.2.3\n",
            "1.2.3-rc\n",
            "1.2.3+b\n",
            "١.2.3",
            "1.2.x",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(SemverBumpError):
                parse_version(text)

    def test_rejects_non_string(self) -> None:
        for value in (None, 1, b"1.2.3", Version(1, 2, 3)):
            with self.subTest(value=value), self.assertRaises(SemverBumpError):
                parse_version(value)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_version("nope")


class TestVersionDataclass(unittest.TestCase):
    def test_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            Version(1, 2, 3).major = 2  # type: ignore[misc]

    def test_rejects_invalid_fields(self) -> None:
        cases = [
            lambda: Version(-1, 0, 0),
            lambda: Version(True, 0, 0),
            lambda: Version(1.0, 0, 0),  # type: ignore[arg-type]
            lambda: Version(1, "2", 0),  # type: ignore[arg-type]
            lambda: Version(1, 0, 0, ("01",)),
            lambda: Version(1, 0, 0, ("",)),
            lambda: Version(1, 0, 0, ("rc\n",)),
            lambda: Version(1, 0, 0, ["rc"]),  # type: ignore[arg-type]
            lambda: Version(1, 0, 0, (1,)),  # type: ignore[arg-type]
            lambda: Version(1, 0, 0, (), ("a b",)),
            lambda: Version(1, 0, 0, (), ("",)),
        ]
        for index, make in enumerate(cases):
            with self.subTest(index=index), self.assertRaises(SemverBumpError):
                make()


class TestParseCommitTitle(unittest.TestCase):
    def test_full_header(self) -> None:
        self.assertEqual(
            parse_commit_title("feat(api)!: drop v1 endpoints"),
            CommitTitle("feat", "api", True, "drop v1 endpoints"),
        )

    def test_minimal_header(self) -> None:
        commit = parse_commit_title("fix: x")
        self.assertEqual(commit, CommitTitle("fix", None, False, "x"))
        self.assertEqual(commit.level, BumpLevel.PATCH)

    def test_type_is_case_insensitive(self) -> None:
        self.assertEqual(parse_commit_title("FEAT: add").type, "feat")

    def test_levels(self) -> None:
        cases = {
            "feat: a": BumpLevel.MINOR,
            "fix: a": BumpLevel.PATCH,
            "perf: a": BumpLevel.PATCH,
            "docs: a": BumpLevel.NONE,
            "chore(deps): a": BumpLevel.NONE,
            "docs!: a": BumpLevel.MAJOR,
            "fix(core)!: a": BumpLevel.MAJOR,
        }
        for title, level in cases.items():
            with self.subTest(title=title):
                self.assertEqual(parse_commit_title(title).level, level)

    def test_rejects_malformed(self) -> None:
        bad = [
            "",
            "feat",
            "feat:",
            "feat: ",
            "feat:add",
            "feat:  add",
            "feat: add ",
            "feat: add\n",
            "feat: add\nmore",
            "feat(): add",
            "feat(api: add",
            "feat(a b): add",
            "feat !: add",
            "feat!!: add",
            "!: add",
            "1feat: add",
            " feat: add",
            "fe at: add",
            "BREAKING CHANGE: add",
        ]
        for title in bad:
            with self.subTest(title=title), self.assertRaises(SemverBumpError):
                parse_commit_title(title)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title(None)  # type: ignore[arg-type]


class TestBumpLevel(unittest.TestCase):
    def test_empty_is_none(self) -> None:
        self.assertEqual(bump_level([]), BumpLevel.NONE)

    def test_strongest_wins_regardless_of_order(self) -> None:
        titles = ["docs: a", "fix: b", "feat: c", "chore: d"]
        self.assertEqual(bump_level(titles), BumpLevel.MINOR)
        self.assertEqual(bump_level(reversed(titles)), BumpLevel.MINOR)
        self.assertEqual(bump_level(iter(titles + ["refactor!: e"])), BumpLevel.MAJOR)

    def test_rejects_single_string(self) -> None:
        with self.assertRaises(SemverBumpError):
            bump_level("feat: add")

    def test_reports_index_of_malformed_title(self) -> None:
        with self.assertRaises(SemverBumpError) as ctx:
            bump_level(["feat: ok", "oops"])
        self.assertTrue(str(ctx.exception).startswith("commit 1: "))

    def test_rejects_non_string_record(self) -> None:
        with self.assertRaises(SemverBumpError):
            bump_level(["fix: ok", 3])  # type: ignore[list-item]


class TestNextVersion(unittest.TestCase):
    def check(self, current: str, titles: list[str], expected: str, **kwargs: str) -> None:
        self.assertEqual(str(next_version(current, titles, **kwargs)), expected)

    def test_stable_bumps(self) -> None:
        self.check("1.2.3", ["fix: a"], "1.2.4")
        self.check("1.2.3", ["fix: a", "feat: b"], "1.3.0")
        self.check("1.2.3", ["feat: b", "fix!: c"], "2.0.0")
        self.check("0.0.0", ["fix: a"], "0.0.1")
        self.check("0.9.9", ["feat!: a"], "1.0.0")

    def test_no_releasable_commits_returns_current(self) -> None:
        current = parse_version("1.2.3+build.7")
        self.assertIs(next_version(current, []), current)
        self.assertIs(next_version(current, ["docs: a", "chore: b"], prerelease="rc"), current)

    def test_accepts_version_instance_and_drops_build(self) -> None:
        self.assertEqual(next_version(Version(1, 0, 0, build=("x",)), ["fix: a"]), Version(1, 0, 1))

    def test_finalises_prerelease_when_covered(self) -> None:
        self.check("1.2.0-rc.1", ["fix: a"], "1.2.0")
        self.check("1.2.0-rc.1", ["feat: a"], "1.2.0")
        self.check("2.0.0-rc.1", ["feat!: a"], "2.0.0")
        self.check("1.2.3-rc.1", ["fix: a"], "1.2.3")

    def test_bumps_prerelease_release_when_not_covered(self) -> None:
        self.check("1.2.3-rc.1", ["feat: a"], "1.3.0")
        self.check("1.2.0-rc.1", ["fix!: a"], "2.0.0")
        self.check("1.0.1-beta", ["feat!: a"], "2.0.0")

    def test_starts_prerelease_series(self) -> None:
        self.check("1.2.3", ["feat: a"], "1.3.0-rc.1", prerelease="rc")
        self.check("1.2.3", ["fix!: a"], "2.0.0-beta.1", prerelease="beta")

    def test_increments_matching_prerelease_counter(self) -> None:
        self.check("1.3.0-rc.1", ["fix: a"], "1.3.0-rc.2", prerelease="rc")
        self.check("1.3.0-rc.9", ["feat: a"], "1.3.0-rc.10", prerelease="rc")
        self.check("1.3.0-rc", ["fix: a"], "1.3.0-rc.1", prerelease="rc")

    def test_new_label_or_release_restarts_counter(self) -> None:
        self.check("1.3.0-beta.4", ["fix: a"], "1.3.0-rc.1", prerelease="rc")
        self.check("1.3.1-rc.4", ["feat: a"], "1.4.0-rc.1", prerelease="rc")

    def test_rejects_result_not_greater(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.3.0-beta.2", ["fix: a"], prerelease="alpha")
        with self.assertRaises(SemverBumpError):
            next_version("1.3.0-rc.1.5", ["fix: a"], prerelease="rc")

    def test_rejects_invalid_prerelease_label(self) -> None:
        for label in ("", "1", "01", "rc.1", "rc_1", "rc\n", " rc", 5):
            with self.subTest(label=label), self.assertRaises(SemverBumpError):
                next_version("1.0.0", ["fix: a"], prerelease=label)  # type: ignore[arg-type]

    def test_rejects_invalid_current(self) -> None:
        for current in ("v1.0.0", "1.0", "1.0.0\n", None, (1, 0, 0)):
            with self.subTest(current=current), self.assertRaises(SemverBumpError):
                next_version(current, ["fix: a"])  # type: ignore[arg-type]

    def test_rejects_malformed_titles(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["fix: a", "not conventional"])
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", "fix: a")

    def test_deterministic(self) -> None:
        titles = ["chore: a", "feat(x): b", "fix: c"]
        results = {str(next_version("0.4.2", titles, prerelease="rc")) for _ in range(5)}
        self.assertEqual(results, {"0.5.0-rc.1"})


class TestOrdering(unittest.TestCase):
    def test_spec_precedence_chain(self) -> None:
        chain = [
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
        versions = [parse_version(v) for v in chain]
        for lower, higher in zip(versions, versions[1:]):
            with self.subTest(lower=str(lower), higher=str(higher)):
                self.assertEqual(compare_versions(lower, higher), -1)
                self.assertEqual(compare_versions(higher, lower), 1)
        self.assertEqual([str(v) for v in sort_versions(reversed(versions))], chain)

    def test_build_metadata_ignored_but_ties_are_stable(self) -> None:
        a, b = parse_version("1.0.0+b"), parse_version("1.0.0+a")
        self.assertEqual(compare_versions(a, b), 0)
        self.assertEqual(sort_versions([a, b]), [b, a])
        self.assertEqual(sort_versions([b, a]), [b, a])

    def test_sort_empty(self) -> None:
        self.assertEqual(sort_versions([]), [])


if __name__ == "__main__":
    unittest.main()
