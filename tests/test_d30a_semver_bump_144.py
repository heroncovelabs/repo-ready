import itertools
import unittest

from repo_ready.d30a_semver_bump_144 import (
    BumpLevel,
    CommitTitle,
    SemverBumpError,
    Version,
    compare_versions,
    parse_commit_title,
    parse_version,
    plan_bump,
)


def bump(current: str, titles: list[str], prerelease: str | None = None) -> str:
    return str(plan_bump(current, titles, prerelease).next)


class TestParseVersion(unittest.TestCase):
    def test_parses_all_parts(self) -> None:
        version = parse_version("1.2.3-rc.1+build.5")
        self.assertEqual(version, Version(1, 2, 3, ("rc", "1"), ("build", "5")))
        self.assertEqual(str(version), "1.2.3-rc.1+build.5")

    def test_round_trips_valid_versions(self) -> None:
        for text in ("0.0.0", "10.20.30", "1.0.0-alpha", "1.0.0-0.3.7", "1.0.0-x-y.7z.92", "1.0.0+001", "1.0.0-a-1"):
            with self.subTest(text=text):
                self.assertEqual(str(parse_version(text)), text)

    def test_large_numbers(self) -> None:
        self.assertEqual(parse_version("99999999999999999999.0.0").major, 99999999999999999999)

    def test_rejects_malformed(self) -> None:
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
            "1.2.3-01",
            "1.2.3-rc..1",
            "1.2.3-rc.",
            "1.2.3+b..1",
            "1.2.3-rc_1",
            "1.2.3-é",
            "١.2.3",
            "a.b.c",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(SemverBumpError):
                parse_version(text)

    def test_rejects_non_string(self) -> None:
        for value in (None, 1, b"1.2.3", (1, 2, 3)):
            with self.subTest(value=value), self.assertRaises(SemverBumpError):
                parse_version(value)


class TestCompareVersions(unittest.TestCase):
    def test_spec_precedence_order(self) -> None:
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
        versions = [parse_version(text) for text in ordered]
        for left, right in itertools.combinations(versions, 2):
            with self.subTest(left=str(left), right=str(right)):
                self.assertEqual(compare_versions(left, right), -1)
                self.assertEqual(compare_versions(right, left), 1)
        shuffled = list(reversed(versions))
        self.assertEqual([str(v) for v in sorted(shuffled, key=Version.precedence_key)], ordered)

    def test_build_metadata_is_ignored(self) -> None:
        self.assertEqual(compare_versions(parse_version("1.0.0+a"), parse_version("1.0.0+b")), 0)


class TestParseCommitTitle(unittest.TestCase):
    def test_parses_type_scope_and_breaking(self) -> None:
        self.assertEqual(
            parse_commit_title("feat(api)!: drop v1 endpoints"),
            CommitTitle("feat", "api", True, "drop v1 endpoints"),
        )
        self.assertEqual(parse_commit_title("fix: typo"), CommitTitle("fix", None, False, "typo"))

    def test_type_is_case_insensitive(self) -> None:
        self.assertEqual(parse_commit_title("FEAT: shout").type, "feat")

    def test_levels(self) -> None:
        cases = {
            "feat: a": BumpLevel.MINOR,
            "fix: a": BumpLevel.PATCH,
            "perf: a": BumpLevel.PATCH,
            "revert: a": BumpLevel.PATCH,
            "docs: a": BumpLevel.NONE,
            "chore(deps): a": BumpLevel.NONE,
            "docs!: a": BumpLevel.MAJOR,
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
            "feat:no space",
            "feat:  leading space",
            "feat: trailing space ",
            "feat: line\n",
            "feat: a\nb",
            "feat: tab\there",
            "feat: next\x85line",
            "feat: line\N{LINE SEPARATOR}break",
            "feat(): empty scope",
            "feat( api): spaced scope",
            "feat(a)(b): two scopes",
            "feat!!: double bang",
            "feat !: space",
            "(api): no type",
            "f3at: digit",
            "feature: unknown type",
            "BREAKING CHANGE: not a title",
            " feat: leading",
        ]
        for title in bad:
            with self.subTest(title=title), self.assertRaises(SemverBumpError):
                parse_commit_title(title)

    def test_rejects_non_string(self) -> None:
        for value in (None, 3, b"feat: x"):
            with self.subTest(value=value), self.assertRaises(SemverBumpError):
                parse_commit_title(value)


class TestPlanBump(unittest.TestCase):
    def test_release_bumps(self) -> None:
        self.assertEqual(bump("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(bump("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(bump("1.2.3", ["fix: a", "feat!: b"]), "2.0.0")
        self.assertEqual(bump("0.0.0", ["fix: a"]), "0.0.1")
        self.assertEqual(bump("0.9.9", ["refactor(core)!: rename"]), "1.0.0")

    def test_plan_fields(self) -> None:
        plan = plan_bump("1.2.3+meta", ["docs: a", "feat: b"])
        self.assertEqual(plan.current, parse_version("1.2.3+meta"))
        self.assertEqual(plan.next, Version(1, 3, 0))
        self.assertEqual(plan.level, BumpLevel.MINOR)
        self.assertEqual([c.type for c in plan.commits], ["docs", "feat"])

    def test_no_release_keeps_version(self) -> None:
        for titles in ([], ["docs: a", "chore: b"]):
            with self.subTest(titles=titles):
                plan = plan_bump("1.2.3-rc.1+b", titles, "rc")
                self.assertEqual(str(plan.next), "1.2.3-rc.1+b")
                self.assertEqual(plan.level, BumpLevel.NONE)

    def test_accepts_tuple_and_version_instance(self) -> None:
        self.assertEqual(str(plan_bump(Version(1, 0, 0), ("fix: a",)).next), "1.0.1")

    def test_order_independent(self) -> None:
        titles = ["fix: a", "feat: b", "docs: c", "perf: d"]
        results = {bump("1.2.3", list(order)) for order in itertools.permutations(titles)}
        self.assertEqual(results, {"1.3.0"})

    def test_build_metadata_dropped(self) -> None:
        self.assertEqual(bump("1.2.3+build.7", ["fix: a"]), "1.2.4")

    def test_finalizes_prerelease(self) -> None:
        self.assertEqual(bump("1.2.0-rc.1", ["fix: a"]), "1.2.0")
        self.assertEqual(bump("1.2.0-rc.1", ["feat: a"]), "1.2.0")
        self.assertEqual(bump("1.2.0-rc.1", ["feat!: a"]), "2.0.0")
        self.assertEqual(bump("1.2.3-rc.1", ["feat: a"]), "1.3.0")
        self.assertEqual(bump("1.2.3-rc.1", ["fix: a"]), "1.2.3")
        self.assertEqual(bump("2.0.0-rc.1", ["feat!: a"]), "2.0.0")

    def test_starts_prerelease(self) -> None:
        self.assertEqual(bump("1.2.3", ["feat: a"], "rc"), "1.3.0-rc.1")
        self.assertEqual(bump("1.2.3", ["fix!: a"], "beta"), "2.0.0-beta.1")

    def test_increments_prerelease_counter(self) -> None:
        self.assertEqual(bump("1.3.0-rc.1", ["fix: a"], "rc"), "1.3.0-rc.2")
        self.assertEqual(bump("1.3.0-rc.9", ["feat: a"], "rc"), "1.3.0-rc.10")
        self.assertEqual(bump("1.3.0-rc", ["fix: a"], "rc"), "1.3.0-rc.1")

    def test_prerelease_moves_to_new_target_or_label(self) -> None:
        self.assertEqual(bump("1.3.0-rc.4", ["feat!: a"], "rc"), "2.0.0-rc.1")
        self.assertEqual(bump("1.3.0-beta.2", ["fix: a"], "rc"), "1.3.0-rc.1")
        self.assertEqual(bump("1.3.0-alpha.1", ["fix: a"], "rc"), "1.3.0-rc.1")

    def test_rejects_backwards_prerelease(self) -> None:
        for current, label in (("1.3.0-rc.1", "beta"), ("1.3.0-rc.x", "rc"), ("1.3.0-rc.1.5", "rc")):
            with self.subTest(current=current, label=label), self.assertRaises(SemverBumpError):
                plan_bump(current, ["fix: a"], label)

    def test_rejects_bad_prerelease_label(self) -> None:
        for label in ("", "1", "01", "rc.1", "rc ", "rc\n", "r_c", 1, b"rc"):
            with self.subTest(label=label), self.assertRaises(SemverBumpError):
                plan_bump("1.0.0", ["fix: a"], label)

    def test_rejects_bad_current(self) -> None:
        for current in ("1.0", "v1.0.0", None, Version(-1, 0, 0), Version(1, 0, 0, ("01",))):
            with self.subTest(current=current), self.assertRaises(SemverBumpError):
                plan_bump(current, ["fix: a"])

    def test_rejects_bad_titles_container(self) -> None:
        for titles in ("fix: a", b"fix: a", None, {"fix: a"}, iter(["fix: a"])):
            with self.subTest(titles=titles), self.assertRaises(SemverBumpError):
                plan_bump("1.0.0", titles)

    def test_reports_index_of_malformed_title(self) -> None:
        with self.assertRaisesRegex(SemverBumpError, r"titles\[1\]"):
            plan_bump("1.0.0", ["fix: a", "oops", "feat: b"])
        with self.assertRaisesRegex(SemverBumpError, r"titles\[0\]"):
            plan_bump("1.0.0", [None])


if __name__ == "__main__":
    unittest.main()
