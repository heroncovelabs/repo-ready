import unittest

from repo_ready.d30b_semver_bump_244 import (
    Bump,
    Commit,
    SemverBumpError,
    Version,
    determine_bump,
    next_version,
    parse_commit_title,
    parse_version,
    sort_versions,
)

NBSP = chr(0xA0)
E_ACUTE = chr(0xE9)
ARABIC_ONE = chr(0x661)


class TestParseVersion(unittest.TestCase):
    def test_full_version(self) -> None:
        version = parse_version("1.2.3-rc.1+build.005")
        self.assertEqual(version, Version(1, 2, 3, ("rc", 1), ("build", "005")))
        self.assertTrue(version.is_prerelease)
        self.assertEqual(version.core, Version(1, 2, 3))
        self.assertEqual(str(version), "1.2.3-rc.1+build.005")

    def test_round_trip(self) -> None:
        for text in ("0.0.0", "10.20.30", "1.0.0-alpha", "1.0.0-0.3.7", "1.0.0-x-y.7z.92", "1.0.0+21AF26D3"):
            with self.subTest(text=text):
                self.assertEqual(str(parse_version(text)), text)

    def test_large_numbers(self) -> None:
        big = "99999999999999999999"
        self.assertEqual(parse_version(f"{big}.0.0").major, int(big))

    def test_rejects_numbers_beyond_int_digit_limit(self) -> None:
        huge = "9" * 5000
        for text in (f"{huge}.0.0", f"1.0.0-rc.{huge}"):
            with self.subTest(text=text[:12]), self.assertRaises(SemverBumpError):
                parse_version(text)

    def test_rejects_malformed(self) -> None:
        bad = [
            "", "1", "1.2", "1.2.3.4", "v1.2.3", " 1.2.3", "1.2.3 ", "1.2.3\n",
            "01.2.3", "1.02.3", "1.2.03", "-1.2.3", "1.2.3-", "1.2.3+", "1.2.3-rc..1",
            "1.2.3-rc.01", "1.2.3-.rc", "1.2.3+a..b", "1.2.3-rc_1", "1.a.3",
            "1.2.3-" + E_ACUTE, ARABIC_ONE + ".2.3",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(SemverBumpError):
                parse_version(text)

    def test_rejects_non_string(self) -> None:
        for value in (None, 1, b"1.2.3", ["1.2.3"]):
            with self.subTest(value=value), self.assertRaises(SemverBumpError):
                parse_version(value)

    def test_dataclass_validation(self) -> None:
        bad = [
            {"major": -1, "minor": 0, "patch": 0},
            {"major": True, "minor": 0, "patch": 0},
            {"major": 1.0, "minor": 0, "patch": 0},
            {"major": 1, "minor": 0, "patch": 0, "prerelease": ("01",)},
            {"major": 1, "minor": 0, "patch": 0, "prerelease": ("1",)},
            {"major": 1, "minor": 0, "patch": 0, "prerelease": ("",)},
            {"major": 1, "minor": 0, "patch": 0, "prerelease": (-1,)},
            {"major": 1, "minor": 0, "patch": 0, "prerelease": ["rc"]},
            {"major": 1, "minor": 0, "patch": 0, "build": ("a.b",)},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(SemverBumpError):
                Version(**kwargs)


class TestParseCommitTitle(unittest.TestCase):
    def test_variants(self) -> None:
        self.assertEqual(parse_commit_title("feat: add x"), Commit("feat", None, False, "add x"))
        self.assertEqual(
            parse_commit_title("Fix(api/v2)!: drop old route"),
            Commit("fix", "api/v2", True, "drop old route"),
        )
        self.assertEqual(parse_commit_title("chore!: bump"), Commit("chore", None, True, "bump"))

    def test_bump_per_commit(self) -> None:
        cases = {
            "feat: a": Bump.MINOR,
            "fix: a": Bump.PATCH,
            "perf: a": Bump.PATCH,
            "docs: a": Bump.NONE,
            "refactor(core): a": Bump.NONE,
            "docs!: a": Bump.MAJOR,
        }
        for title, bump in cases.items():
            with self.subTest(title=title):
                self.assertIs(parse_commit_title(title).bump, bump)

    def test_rejects_malformed(self) -> None:
        bad = [
            "", "feat", "feat:", "feat: ", "feat:x", "feat : x", " feat: x", "feat: x ",
            "feat: x\n", "feat: a\nb", "feat:  x", "feat(): x", "feat(a b): x", "feat(x: y",
            "feat!!: x", "feat(x)(y): x", "fe-at: x", "feat1: x", "feat: \tx",
            "feat:" + NBSP + "x", "feat: \x00x",
        ]
        for title in bad:
            with self.subTest(title=title), self.assertRaises(SemverBumpError):
                parse_commit_title(title)

    def test_rejects_non_string(self) -> None:
        for value in (None, 3, b"feat: x"):
            with self.subTest(value=value), self.assertRaises(SemverBumpError):
                parse_commit_title(value)


class TestDetermineBump(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertIs(determine_bump([]), Bump.NONE)

    def test_strongest_wins_regardless_of_order(self) -> None:
        titles = ["docs: a", "fix: b", "feat: c"]
        self.assertIs(determine_bump(titles), Bump.MINOR)
        self.assertIs(determine_bump(reversed(titles)), Bump.MINOR)
        self.assertIs(determine_bump(iter(["fix: a", "feat(x)!: b", "chore: c"])), Bump.MAJOR)

    def test_reports_malformed_index(self) -> None:
        with self.assertRaisesRegex(SemverBumpError, r"commit 1:"):
            determine_bump(["feat: ok", "nope"])

    def test_rejects_single_string_and_non_iterables(self) -> None:
        with self.assertRaises(SemverBumpError):
            determine_bump("feat: x")
        with self.assertRaises(SemverBumpError):
            determine_bump([None])
        for value in (None, 5):
            with self.subTest(value=value), self.assertRaises(SemverBumpError):
                determine_bump(value)


class TestNextVersion(unittest.TestCase):
    def check(self, current: str, titles: list[str], expected: str, **kwargs) -> None:
        self.assertEqual(str(next_version(current, titles, **kwargs)), expected)

    def test_release_bumps(self) -> None:
        self.check("1.2.3", ["fix: a"], "1.2.4")
        self.check("1.2.3", ["feat: a", "fix: b"], "1.3.0")
        self.check("1.2.3", ["feat!: a"], "2.0.0")
        self.check("0.0.0", ["fix: a"], "0.0.1")
        self.check("0.9.9", ["refactor!: a"], "1.0.0")

    def test_no_releasable_commits(self) -> None:
        self.check("1.2.3", [], "1.2.3")
        self.check("1.2.3+build.1", ["docs: a", "chore: b"], "1.2.3")
        self.check("1.2.3-rc.1", ["docs: a"], "1.2.3-rc.1", prerelease="rc")

    def test_accepts_version_instance_and_drops_build(self) -> None:
        self.assertEqual(next_version(Version(1, 0, 0, (), ("sha",)), ["fix: a"]), Version(1, 0, 1))

    def test_finishing_prerelease(self) -> None:
        self.check("1.2.3-rc.1", ["fix: a"], "1.2.3")
        self.check("1.2.0-rc.1", ["feat: a"], "1.2.0")
        self.check("1.2.3-rc.1", ["feat: a"], "1.3.0")
        self.check("2.0.0-rc.1", ["feat!: a"], "2.0.0")
        self.check("2.1.0-rc.1", ["feat!: a"], "3.0.0")

    def test_prerelease_from_release(self) -> None:
        self.check("1.2.3", ["feat: a"], "1.3.0-rc.1", prerelease="rc")
        self.check("1.2.3", ["fix!: a"], "2.0.0-beta.1", prerelease="beta")
        self.check("1.2.3", ["fix: a"], "1.2.4-0a.1", prerelease="0a")

    def test_prerelease_series_continues(self) -> None:
        self.check("1.3.0-rc.1", ["fix: a"], "1.3.0-rc.2", prerelease="rc")
        self.check("1.3.0-rc.9", ["feat: a"], "1.3.0-rc.10", prerelease="rc")
        self.check("1.3.0-beta.4", ["fix: a"], "1.3.0-rc.1", prerelease="rc")
        self.check("1.3.0-rc", ["fix: a"], "1.3.0-rc.1", prerelease="rc")

    def test_prerelease_escalates_target(self) -> None:
        self.check("1.3.1-rc.2", ["feat: a"], "1.4.0-rc.1", prerelease="rc")
        self.check("1.3.0-rc.2", ["feat!: a"], "2.0.0-rc.1", prerelease="rc")

    def test_rejects_regressing_prerelease(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.3.0-rc.1", ["fix: a"], prerelease="beta")
        with self.assertRaises(SemverBumpError):
            next_version("1.3.0-rc.1.5", ["fix: a"], prerelease="rc")

    def test_rejects_bad_label(self) -> None:
        for label in ("", "1", "rc.1", "rc ", "rc\n", "r_c", 1, b"rc"):
            with self.subTest(label=label), self.assertRaises(SemverBumpError):
                next_version("1.0.0", ["fix: a"], prerelease=label)

    def test_rejects_bad_current_and_titles(self) -> None:
        for current in ("v1.0.0", "1.0", None, 1, (1, 0, 0)):
            with self.subTest(current=current), self.assertRaises(SemverBumpError):
                next_version(current, ["fix: a"])
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", ["fix: a", "bad title"])
        with self.assertRaises(SemverBumpError):
            next_version("1.0.0", "fix: a")

    def test_deterministic(self) -> None:
        titles = ["fix: a", "feat: b"]
        self.assertEqual(next_version("1.0.0", titles), next_version("1.0.0", list(reversed(titles))))


class TestSortVersions(unittest.TestCase):
    def test_spec_precedence(self) -> None:
        ordered = [
            "1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta", "1.0.0-beta.2",
            "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0", "1.0.1", "1.1.0", "2.0.0", "10.0.0",
        ]
        shuffled = ordered[5:] + ordered[:5][::-1]
        self.assertEqual([str(v) for v in sort_versions(shuffled)], ordered)

    def test_numeric_before_alphanumeric(self) -> None:
        self.assertEqual([str(v) for v in sort_versions(["1.0.0-a", "1.0.0-1"])], ["1.0.0-1", "1.0.0-a"])

    def test_build_ties_are_deterministic(self) -> None:
        versions = ["1.0.0+b", "1.0.0+a", "1.0.0"]
        expected = ["1.0.0", "1.0.0+a", "1.0.0+b"]
        self.assertEqual([str(v) for v in sort_versions(versions)], expected)
        self.assertEqual([str(v) for v in sort_versions(reversed(versions))], expected)

    def test_empty_and_invalid(self) -> None:
        self.assertEqual(sort_versions([]), [])
        with self.assertRaises(SemverBumpError):
            sort_versions(["1.0.0", "1.0"])
        with self.assertRaises(SemverBumpError):
            sort_versions("1.0.0")
        with self.assertRaises(SemverBumpError):
            sort_versions([None])
        with self.assertRaises(SemverBumpError):
            sort_versions(None)


if __name__ == "__main__":
    unittest.main()
