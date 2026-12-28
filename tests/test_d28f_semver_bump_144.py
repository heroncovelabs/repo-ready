import unittest

from repo_ready.d28f_semver_bump_144 import (
    Bump,
    Commit,
    ReleasePlan,
    SemverBumpError,
    Version,
    compare_versions,
    parse_commit_title,
    parse_version,
    plan_release,
)


def next_of(current: str, titles: list[str], prerelease: str | None = None) -> str:
    return str(plan_release(current, titles, prerelease=prerelease).next)


class TestParseVersion(unittest.TestCase):
    def test_full_version_round_trips(self) -> None:
        version = parse_version("1.2.3-rc.1+build.5")
        self.assertEqual(version, Version(1, 2, 3, ("rc", "1"), ("build", "5")))
        self.assertEqual(str(version), "1.2.3-rc.1+build.5")
        self.assertTrue(version.is_prerelease)
        self.assertEqual(version.core, Version(1, 2, 3))

    def test_boundary_values(self) -> None:
        self.assertEqual(parse_version("0.0.0"), Version(0, 0, 0))
        huge = "99999999999999999999"
        self.assertEqual(str(parse_version(f"{huge}.0.{huge}")), f"{huge}.0.{huge}")
        self.assertEqual(parse_version("1.0.0-0").prerelease, ("0",))
        self.assertEqual(parse_version("1.0.0-x-y.0a").prerelease, ("x-y", "0a"))
        self.assertEqual(parse_version("1.0.0+001").build, ("001",))

    def test_rejects_malformed_versions(self) -> None:
        bad = [
            "", " 1.0.0", "1.0.0 ", "v1.0.0", "1.0", "1.0.0.0", "01.0.0", "1.00.0", "1.0.0-",
            "1.0.0-01", "1.0.0-rc..1", "1.0.0+", "1.0.0+a..b", "1.0.0-rc_1", "a.b.c", "1.0.0\n",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(SemverBumpError):
                parse_version(text)

    def test_rejects_non_strings(self) -> None:
        for value in (None, 1, b"1.0.0", ["1.0.0"]):
            with self.subTest(value=value), self.assertRaises(SemverBumpError):
                parse_version(value)

    def test_dataclass_validation(self) -> None:
        bad = [
            (-1, 0, 0),
            (True, 0, 0),
            (1.0, 0, 0),
            (1, 0, 0, ("01",)),
            (1, 0, 0, ("a.b",)),
            (1, 0, 0, ("",)),
            (1, 0, 0, (1,)),
            (1, 0, 0, ["rc"]),
            (1, 0, 0, (), ("bad+",)),
        ]
        for args in bad:
            with self.subTest(args=args), self.assertRaises(SemverBumpError):
                Version(*args)

    def test_is_value_error(self) -> None:
        self.assertTrue(issubclass(SemverBumpError, ValueError))


class TestCompareVersions(unittest.TestCase):
    def test_spec_precedence_order(self) -> None:
        ordered = [
            "1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta", "1.0.0-beta.2",
            "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0", "1.0.1", "1.1.0", "2.0.0",
        ]
        for low, high in zip(ordered, ordered[1:]):
            with self.subTest(low=low, high=high):
                self.assertEqual(compare_versions(low, high), -1)
                self.assertEqual(compare_versions(high, low), 1)

    def test_sorting_is_deterministic(self) -> None:
        texts = ["1.0.0", "1.0.0-rc.1", "0.9.9", "1.0.0-beta.11", "1.0.0-beta.2"]
        ordered = sorted((parse_version(t) for t in texts), key=Version.precedence_key)
        self.assertEqual(
            [str(v) for v in ordered], ["0.9.9", "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0"]
        )

    def test_build_metadata_is_ignored(self) -> None:
        self.assertEqual(compare_versions("1.0.0+a", "1.0.0+b"), 0)
        self.assertEqual(compare_versions(Version(1, 0, 0), "1.0.0"), 0)

    def test_rejects_invalid(self) -> None:
        with self.assertRaises(SemverBumpError):
            compare_versions("1.0", "1.0.0")


class TestParseCommitTitle(unittest.TestCase):
    def test_parses_parts(self) -> None:
        self.assertEqual(
            parse_commit_title("feat(api)!: drop v1 endpoints"),
            Commit(type="feat", scope="api", breaking=True, description="drop v1 endpoints"),
        )
        self.assertEqual(
            parse_commit_title("  Fix: handle empty input  "),
            Commit(type="fix", scope=None, breaking=False, description="handle empty input"),
        )

    def test_bump_levels(self) -> None:
        cases = {
            "feat: x": Bump.MINOR,
            "fix: x": Bump.PATCH,
            "perf(db): x": Bump.PATCH,
            "docs: x": Bump.NONE,
            "chore(deps): x": Bump.NONE,
            "chore!: x": Bump.MAJOR,
            "fix(core)!: x": Bump.MAJOR,
        }
        for title, bump in cases.items():
            with self.subTest(title=title):
                self.assertIs(parse_commit_title(title).bump, bump)

    def test_rejects_malformed_titles(self) -> None:
        bad = [
            "", "   ", "add feature", "feat:", "feat: ", "feat:x", "feat x: y", "feat(): x",
            "feat(a)(b): x", "feat!!: x", "1feat: x", "feat: x\nmore", "Merge branch 'main'", None, 3,
        ]
        for title in bad:
            with self.subTest(title=title), self.assertRaises(SemverBumpError):
                parse_commit_title(title)


class TestPlanRelease(unittest.TestCase):
    def test_release_bumps(self) -> None:
        self.assertEqual(next_of("1.2.3", ["fix: a"]), "1.2.4")
        self.assertEqual(next_of("1.2.3", ["fix: a", "feat: b"]), "1.3.0")
        self.assertEqual(next_of("1.2.3", ["feat: b", "refactor!: c"]), "2.0.0")
        self.assertEqual(next_of("0.0.0", ["fix: a"]), "0.0.1")
        self.assertEqual(next_of("0.9.9", ["feat!: a"]), "1.0.0")

    def test_plan_fields(self) -> None:
        plan = plan_release("1.0.0+build.7", ["docs: a", "feat(cli): b"])
        self.assertIsInstance(plan, ReleasePlan)
        self.assertEqual(plan.current, Version(1, 0, 0, (), ("build", "7")))
        self.assertEqual(plan.next, Version(1, 1, 0))
        self.assertIs(plan.bump, Bump.MINOR)
        self.assertEqual([c.type for c in plan.commits], ["docs", "feat"])
        self.assertTrue(plan.changed)

    def test_no_releasable_commits_keeps_version(self) -> None:
        for titles in ([], ["docs: a", "chore: b"]):
            with self.subTest(titles=titles):
                plan = plan_release("1.2.3-rc.1", titles, prerelease="rc")
                self.assertIs(plan.bump, Bump.NONE)
                self.assertEqual(str(plan.next), "1.2.3-rc.1")
                self.assertFalse(plan.changed)

    def test_order_does_not_matter(self) -> None:
        titles = ["fix: a", "feat!: b", "feat: c"]
        expected = next_of("1.4.2", titles)
        self.assertEqual(next_of("1.4.2", list(reversed(titles))), expected)
        self.assertEqual(next_of("1.4.2", iter(titles)), expected)

    def test_accepts_version_instance(self) -> None:
        self.assertEqual(plan_release(Version(2, 0, 0), ["fix: a"]).next, Version(2, 0, 1))

    def test_start_prerelease(self) -> None:
        self.assertEqual(next_of("1.2.3", ["fix: a"], "rc"), "1.2.4-rc.1")
        self.assertEqual(next_of("1.2.3", ["feat: a"], "beta"), "1.3.0-beta.1")
        self.assertEqual(next_of("1.2.3", ["feat!: a"], "alpha"), "2.0.0-alpha.1")

    def test_continue_prerelease(self) -> None:
        self.assertEqual(next_of("1.3.0-rc.1", ["fix: a"], "rc"), "1.3.0-rc.2")
        self.assertEqual(next_of("1.3.0-rc.9", ["feat: a"], "rc"), "1.3.0-rc.10")
        self.assertEqual(next_of("2.0.0-rc.1", ["feat!: a"], "rc"), "2.0.0-rc.2")
        self.assertEqual(next_of("1.3.0-rc", ["fix: a"], "rc"), "1.3.0-rc.1")
        self.assertEqual(next_of("1.3.0-beta.4", ["fix: a"], "rc"), "1.3.0-rc.1")

    def test_prerelease_core_too_small_is_bumped(self) -> None:
        self.assertEqual(next_of("1.2.4-rc.2", ["feat: a"], "rc"), "1.3.0-rc.1")
        self.assertEqual(next_of("1.3.0-rc.2", ["feat!: a"], "rc"), "2.0.0-rc.1")
        self.assertEqual(next_of("1.2.4-rc.2", ["feat!: a"]), "2.0.0")

    def test_promote_prerelease(self) -> None:
        self.assertEqual(next_of("1.3.0-rc.2", ["fix: a"]), "1.3.0")
        self.assertEqual(next_of("2.0.0-beta.1+sha.1", ["feat!: a"]), "2.0.0")

    def test_rejects_downgrading_label(self) -> None:
        with self.assertRaises(SemverBumpError):
            plan_release("1.3.0-rc.1", ["fix: a"], prerelease="beta")

    def test_rejects_invalid_inputs(self) -> None:
        cases = [
            ("1.0", ["fix: a"], None),
            (None, ["fix: a"], None),
            ("1.0.0", "fix: a", None),
            ("1.0.0", ["fix: a", "oops"], None),
            ("1.0.0", ["fix: a", None], None),
            ("1.0.0", ["fix: a"], ""),
            ("1.0.0", ["fix: a"], "1"),
            ("1.0.0", ["fix: a"], "rc.1"),
            ("1.0.0", ["fix: a"], "rc_1"),
            ("1.0.0", ["fix: a"], 3),
        ]
        for current, titles, label in cases:
            with self.subTest(current=current, titles=titles, label=label), self.assertRaises(SemverBumpError):
                plan_release(current, titles, prerelease=label)

    def test_malformed_record_error_names_index(self) -> None:
        with self.assertRaisesRegex(SemverBumpError, r"commit #1: "):
            plan_release("1.0.0", ["fix: a", "wip"])


if __name__ == "__main__":
    unittest.main()
