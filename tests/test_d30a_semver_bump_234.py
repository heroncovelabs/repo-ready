import dataclasses
import unittest

from repo_ready.d30a_semver_bump_234 import (
    BumpLevel,
    ConventionalCommit,
    SemverBumpError,
    Version,
    compare_versions,
    next_version,
    parse_commit_title,
    parse_version,
    sort_versions,
)


def bump(current: str, titles: list[str], prerelease: str | None = None) -> str:
    return str(next_version(current, titles, prerelease).next)


class TestParseVersion(unittest.TestCase):
    def test_full_version(self) -> None:
        version = parse_version("1.2.3-rc.1+build.7")
        self.assertEqual(version, Version(1, 2, 3, ("rc", "1"), ("build", "7")))
        self.assertEqual(str(version), "1.2.3-rc.1+build.7")
        self.assertTrue(version.is_prerelease)
        self.assertEqual(version.core, (1, 2, 3))

    def test_boundary_values(self) -> None:
        self.assertEqual(parse_version("0.0.0"), Version(0, 0, 0))
        big = "9" * 30
        self.assertEqual(str(parse_version(f"{big}.0.0")), f"{big}.0.0")
        self.assertEqual(parse_version("1.0.0-0").prerelease, ("0",))
        self.assertEqual(parse_version("1.0.0-0a.x-y--z").prerelease, ("0a", "x-y--z"))
        self.assertEqual(parse_version("1.0.0+001").build, ("001",))

    def test_malformed_versions(self) -> None:
        bad = [
            "", "1", "1.2", "1.2.3.4", "v1.2.3", " 1.2.3", "1.2.3 ", "1.2.3\n",
            "01.2.3", "1.02.3", "1.2.03", "-1.2.3", "1.2.3-", "1.2.3+", "1.2.3-rc..1",
            "1.2.3-rc.", "1.2.3-.rc", "1.2.3-01", "1.2.3-rc.01", "1.2.3+a..b",
            "1.2.3-rc_1", "1.2.3+b@1", "1.2.x", "١.2.3", "1.2.3-rc+",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(SemverBumpError):
                parse_version(text)

    def test_non_string(self) -> None:
        for value in (None, 1, b"1.2.3", ["1.2.3"]):
            with self.subTest(value=value), self.assertRaises(SemverBumpError):
                parse_version(value)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_version("nope")


class TestVersionValidation(unittest.TestCase):
    def test_invalid_fields(self) -> None:
        cases = [
            lambda: Version(-1, 0, 0),
            lambda: Version(1, True, 0),  # type: ignore[arg-type]
            lambda: Version(1, 0, 1.5),  # type: ignore[arg-type]
            lambda: Version(1, 0, 0, ("01",)),
            lambda: Version(1, 0, 0, ("",)),
            lambda: Version(1, 0, 0, ["rc"]),  # type: ignore[arg-type]
            lambda: Version(1, 0, 0, (), ("a+b",)),
            lambda: Version(1, 0, 0, (), (1,)),  # type: ignore[arg-type]
        ]
        for index, make in enumerate(cases):
            with self.subTest(index=index), self.assertRaises(SemverBumpError):
                make()

    def test_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            Version(1, 0, 0).major = 2  # type: ignore[misc]


class TestParseCommitTitle(unittest.TestCase):
    def test_parts(self) -> None:
        self.assertEqual(
            parse_commit_title("feat(cli)!: drop legacy flag"),
            ConventionalCommit("feat", "cli", True, "drop legacy flag"),
        )
        self.assertEqual(
            parse_commit_title("Fix: handle empty input"),
            ConventionalCommit("fix", None, False, "handle empty input"),
        )
        self.assertEqual(parse_commit_title("docs(api/v2.x): a").scope, "api/v2.x")

    def test_levels(self) -> None:
        expected = {
            "feat: x": BumpLevel.MINOR,
            "fix: x": BumpLevel.PATCH,
            "perf: x": BumpLevel.PATCH,
            "docs: x": BumpLevel.NONE,
            "chore(deps): x": BumpLevel.NONE,
            "docs!: x": BumpLevel.MAJOR,
            "refactor(core)!: x": BumpLevel.MAJOR,
        }
        for title, level in expected.items():
            with self.subTest(title=title):
                self.assertEqual(parse_commit_title(title).level, level)

    def test_malformed_titles(self) -> None:
        bad = [
            "", "feat", "feat:", "feat: ", "feat:x", "feat:  x", "feat : x", " feat: x",
            "feat: x ", "feat: x\n", "feat: a\nb", "feat(): x", "feat(a b): x",
            "feat(cli: x", "feat(cli)): x", "feat!!: x", "feat(cli)!x: y", "fe at: x",
            "feat2: x", "Merge branch 'main'", "feat: \tx", "(cli): x", "!: x",
        ]
        for title in bad:
            with self.subTest(title=title), self.assertRaises(SemverBumpError):
                parse_commit_title(title)

    def test_non_string(self) -> None:
        with self.assertRaises(SemverBumpError):
            parse_commit_title(None)  # type: ignore[arg-type]


class TestNextVersionRelease(unittest.TestCase):
    def test_happy_paths(self) -> None:
        self.assertEqual(bump("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(bump("1.2.3", ["perf: a"]), "1.2.4")
        self.assertEqual(bump("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(bump("1.2.3", ["fix: a", "feat!: b", "docs: c"]), "2.0.0")
        self.assertEqual(bump("0.0.0", ["fix: a"]), "0.0.1")
        self.assertEqual(bump("0.9.9", ["feat(x)!: a"]), "1.0.0")

    def test_result_fields(self) -> None:
        result = next_version(Version(1, 0, 0), ["docs: a", "feat: b"])
        self.assertEqual(result.current, Version(1, 0, 0))
        self.assertEqual(result.next, Version(1, 1, 0))
        self.assertEqual(result.level, BumpLevel.MINOR)
        self.assertEqual([c.type for c in result.commits], ["docs", "feat"])

    def test_empty_and_non_releasable(self) -> None:
        for titles in ([], (), ["docs: a", "chore: b"]):
            with self.subTest(titles=titles):
                result = next_version("1.2.3-rc.1+b", titles)
                self.assertEqual(result.level, BumpLevel.NONE)
                self.assertEqual(result.next, result.current)

    def test_build_metadata_dropped(self) -> None:
        self.assertEqual(bump("1.2.3+build.5", ["fix: a"]), "1.2.4")

    def test_order_independent(self) -> None:
        titles = ["fix: a", "feat: b", "docs: c", "perf!: d"]
        orderings = (titles, titles[::-1], titles[1:] + titles[:1])
        results = {bump("1.4.2", ordering) for ordering in orderings}
        self.assertEqual(results, {"2.0.0"})

    def test_accepts_generator(self) -> None:
        self.assertEqual(bump("1.0.0", (t for t in ["feat: a"])), "1.1.0")  # type: ignore[arg-type]

    def test_finalises_covering_prerelease(self) -> None:
        self.assertEqual(bump("1.3.0-rc.2", ["fix: a"]), "1.3.0")
        self.assertEqual(bump("1.3.0-rc.2", ["feat: a"]), "1.3.0")
        self.assertEqual(bump("2.0.0-beta", ["feat!: a"]), "2.0.0")
        self.assertEqual(bump("1.2.4-rc.1", ["fix: a"]), "1.2.4")

    def test_bumps_past_non_covering_prerelease(self) -> None:
        self.assertEqual(bump("1.2.4-rc.1", ["feat: a"]), "1.3.0")
        self.assertEqual(bump("1.3.0-rc.1", ["fix!: a"]), "2.0.0")


class TestNextVersionPrerelease(unittest.TestCase):
    def test_from_release(self) -> None:
        self.assertEqual(bump("1.2.3", ["fix: a"], "rc"), "1.2.4-rc.1")
        self.assertEqual(bump("1.2.3", ["feat: a"], "beta"), "1.3.0-beta.1")
        self.assertEqual(bump("1.2.3", ["feat!: a"], "alpha"), "2.0.0-alpha.1")

    def test_increments_counter(self) -> None:
        self.assertEqual(bump("1.3.0-rc.1", ["fix: a"], "rc"), "1.3.0-rc.2")
        self.assertEqual(bump("1.3.0-rc.9", ["feat: a"], "rc"), "1.3.0-rc.10")
        self.assertEqual(bump("2.0.0-rc.1.5", ["feat!: a"], "rc"), "2.0.0-rc.2")
        self.assertEqual(bump("1.3.0-rc", ["fix: a"], "rc"), "1.3.0-rc.1")

    def test_new_label_restarts_counter(self) -> None:
        self.assertEqual(bump("1.3.0-beta.4", ["fix: a"], "rc"), "1.3.0-rc.1")

    def test_core_bump_restarts_counter(self) -> None:
        self.assertEqual(bump("1.2.4-rc.3", ["feat: a"], "rc"), "1.3.0-rc.1")
        self.assertEqual(bump("1.3.0-rc.3", ["feat!: a"], "rc"), "2.0.0-rc.1")

    def test_label_that_does_not_advance(self) -> None:
        for current, label in (("1.3.0-rc.1", "beta"), ("1.3.0-rc.x", "rc")):
            with self.subTest(current=current, label=label), self.assertRaises(SemverBumpError):
                next_version(current, ["fix: a"], label)

    def test_invalid_labels(self) -> None:
        for label in ("", "1", "01", "rc.1", "rc 1", "rc\n", "r_c", "rc+1", 5):
            with self.subTest(label=label), self.assertRaises(SemverBumpError):
                next_version("1.0.0", ["fix: a"], label)  # type: ignore[arg-type]

    def test_invalid_label_rejected_without_releasable_commits(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", [], "bad.label")


class TestNextVersionErrors(unittest.TestCase):
    def test_malformed_title_reports_index(self) -> None:
        with self.assertRaises(SemverBumpError) as ctx:
            next_version("1.0.0", ["fix: a", "oops"])
        self.assertIn("index 1", str(ctx.exception))

    def test_non_string_title(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["fix: a", None])  # type: ignore[list-item]

    def test_single_string_rejected(self) -> None:
        for titles in ("fix: a", b"fix: a"):
            with self.subTest(titles=titles), self.assertRaises(SemverBumpError):
                next_version("1.0.0", titles)  # type: ignore[arg-type]

    def test_malformed_current(self) -> None:
        for current in ("v1.0.0", "1.0", "", None):
            with self.subTest(current=current), self.assertRaises(SemverBumpError):
                next_version(current, ["fix: a"])  # type: ignore[arg-type]


class TestOrdering(unittest.TestCase):
    SPEC_ORDER = [
        "1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta",
        "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0", "1.0.1", "1.1.0", "2.0.0",
    ]

    def test_spec_precedence(self) -> None:
        versions = [parse_version(v) for v in self.SPEC_ORDER]
        for low, high in zip(versions, versions[1:]):
            with self.subTest(low=str(low), high=str(high)):
                self.assertEqual(compare_versions(low, high), -1)
                self.assertEqual(compare_versions(high, low), 1)

    def test_build_metadata_ignored_in_precedence(self) -> None:
        self.assertEqual(compare_versions(parse_version("1.0.0+a"), parse_version("1.0.0+b")), 0)

    def test_sort_is_deterministic(self) -> None:
        texts = self.SPEC_ORDER + ["1.0.0+b", "1.0.0+a"]
        expected = self.SPEC_ORDER[:7] + ["1.0.0", "1.0.0+a", "1.0.0+b"] + self.SPEC_ORDER[8:]
        for ordering in (texts, texts[::-1]):
            sorted_texts = [str(v) for v in sort_versions(parse_version(t) for t in ordering)]
            self.assertEqual(sorted_texts, expected)

    def test_sort_empty(self) -> None:
        self.assertEqual(sort_versions([]), [])

    def test_rejects_non_versions(self) -> None:
        with self.assertRaises(SemverBumpError):
            compare_versions("1.0.0", Version(1, 0, 0))  # type: ignore[arg-type]
        with self.assertRaises(SemverBumpError):
            sort_versions(["1.0.0"])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
