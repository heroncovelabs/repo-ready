import unittest

from repo_ready.d30a_semver_bump_164 import (
    BumpLevel,
    BumpPlan,
    CommitTitle,
    SemverBumpError,
    Version,
    classify_commit,
    next_version,
    parse_commit_title,
    parse_version,
    plan_bump,
)


class TestParseVersion(unittest.TestCase):
    def test_parses_full_version(self) -> None:
        version = parse_version("1.2.3-rc.1.x-y+build.007")
        self.assertEqual(version, Version(1, 2, 3, ("rc", "1", "x-y"), ("build", "007")))
        self.assertEqual(str(version), "1.2.3-rc.1.x-y+build.007")
        self.assertEqual(version.core, Version(1, 2, 3))

    def test_boundary_values(self) -> None:
        self.assertEqual(parse_version("0.0.0"), Version(0, 0, 0))
        big = 10**30
        self.assertEqual(parse_version(f"{big}.0.{big}"), Version(big, 0, big))
        self.assertEqual(parse_version("1.0.0-0").prerelease, ("0",))
        self.assertEqual(parse_version("1.0.0-0a").prerelease, ("0a",))

    def test_rejects_malformed(self) -> None:
        bad = [
            "", "1", "1.2", "1.2.3.4", "v1.2.3", " 1.2.3", "1.2.3 ", "1.2.3\n",
            "01.2.3", "1.02.3", "1.2.03", "-1.2.3", "1.2.3-", "1.2.3+", "1.2.3-rc..1",
            "1.2.3-01", "1.2.3-rc.01", "1.2.3+a..b", "1.2.3-rc_1", "1.2.3-é", "1.2.٣",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(SemverBumpError):
                parse_version(text)

    def test_rejects_non_string(self) -> None:
        for value in (None, 123, b"1.2.3", ["1.2.3"]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_version(value)

    def test_precedence_follows_spec(self) -> None:
        ordered = [
            "1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta",
            "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0", "1.0.1", "1.1.0", "2.0.0",
        ]
        shuffled = list(reversed(ordered))
        result = sorted((parse_version(v) for v in shuffled), key=Version.precedence_key)
        self.assertEqual([str(v) for v in result], ordered)
        self.assertEqual(
            parse_version("1.0.0+a").precedence_key(), parse_version("1.0.0+b").precedence_key()
        )


class TestVersionValidation(unittest.TestCase):
    def test_rejects_bad_fields(self) -> None:
        with self.assertRaises(SemverBumpError):
            Version(-1, 0, 0)
        with self.assertRaises(TypeError):
            Version(True, 0, 0)
        with self.assertRaises(TypeError):
            Version(1, "2", 3)
        with self.assertRaises(TypeError):
            Version(1, 2, 3, ["rc"])
        for prerelease in (("",), ("01",), ("a.b",), (1,)):
            with self.subTest(prerelease=prerelease), self.assertRaises(SemverBumpError):
                Version(1, 2, 3, prerelease)
        with self.assertRaises(SemverBumpError):
            Version(1, 2, 3, (), ("",))


class TestParseCommitTitle(unittest.TestCase):
    def test_happy_paths(self) -> None:
        self.assertEqual(
            parse_commit_title("feat(api)!: drop v1 endpoints"),
            CommitTitle(type="feat", scope="api", breaking=True, description="drop v1 endpoints"),
        )
        self.assertEqual(
            parse_commit_title("FIX: handle empty list"),
            CommitTitle(type="fix", scope=None, breaking=False, description="handle empty list"),
        )
        self.assertEqual(parse_commit_title("build(deps/npm-1.x): x").scope, "deps/npm-1.x")

    def test_rejects_malformed(self) -> None:
        bad = [
            "", "feat", "feat:", "feat: ", "feat:no space", "feat:  two spaces",
            "feat: trailing ", "feat: line\n", "feat: a\nb", "feat: tab\t", "feat(): x",
            "feat(a b): x", "feat(api: x", "feat!!: x", "feat !: x", " feat: x",
            "1feat: x", "-feat: x", "feat_x: x", "feat(api)(b): x", "!: x",
        ]
        for title in bad:
            with self.subTest(title=title), self.assertRaises(SemverBumpError):
                parse_commit_title(title)

    def test_rejects_non_string(self) -> None:
        for value in (None, 1, b"feat: x"):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_commit_title(value)

    def test_classification(self) -> None:
        cases = {
            "feat: x": BumpLevel.MINOR,
            "fix: x": BumpLevel.PATCH,
            "docs: x": BumpLevel.NONE,
            "chore(ci): x": BumpLevel.NONE,
            "docs!: x": BumpLevel.MAJOR,
            "fix(core)!: x": BumpLevel.MAJOR,
        }
        for title, level in cases.items():
            with self.subTest(title=title):
                self.assertIs(classify_commit(parse_commit_title(title)), level)


class TestNextVersion(unittest.TestCase):
    def test_stable_bumps(self) -> None:
        cases = [
            (["fix: a"], "1.2.4"),
            (["feat: a", "fix: b"], "1.3.0"),
            (["docs: a", "feat!: b", "fix: c"], "2.0.0"),
            (["chore: a", "docs: b"], "1.2.3"),
            ([], "1.2.3"),
        ]
        for titles, expected in cases:
            with self.subTest(titles=titles):
                self.assertEqual(next_version("1.2.3", titles), expected)

    def test_zero_versions(self) -> None:
        self.assertEqual(next_version("0.0.0", ["fix: a"]), "0.0.1")
        self.assertEqual(next_version("0.1.9", ["feat: a"]), "0.2.0")
        self.assertEqual(next_version("0.9.9", ["feat!: a"]), "1.0.0")

    def test_build_metadata_is_dropped(self) -> None:
        self.assertEqual(next_version("1.2.3+sha.abc", ["fix: a"]), "1.2.4")

    def test_finalises_covering_prerelease(self) -> None:
        self.assertEqual(next_version("1.2.0-rc.1", ["fix: a"]), "1.2.0")
        self.assertEqual(next_version("1.2.0-rc.1", ["feat: a"]), "1.2.0")
        self.assertEqual(next_version("1.2.0-rc.1", ["feat!: a"]), "2.0.0")
        self.assertEqual(next_version("2.0.0-rc.1", ["feat!: a"]), "2.0.0")
        self.assertEqual(next_version("1.2.3-rc.1", ["feat: a"]), "1.3.0")
        self.assertEqual(next_version("1.2.3-rc.1", ["fix: a"]), "1.2.3")

    def test_prerelease_label(self) -> None:
        self.assertEqual(next_version("1.2.3", ["feat: a"], prerelease="rc"), "1.3.0-rc.1")
        self.assertEqual(next_version("1.3.0-rc.1", ["fix: a"], prerelease="rc"), "1.3.0-rc.2")
        self.assertEqual(next_version("1.3.0-rc.9", ["feat: a"], prerelease="rc"), "1.3.0-rc.10")
        self.assertEqual(next_version("1.3.0-beta.4", ["fix: a"], prerelease="rc"), "1.3.0-rc.1")
        self.assertEqual(next_version("1.3.0-rc", ["fix: a"], prerelease="rc"), "1.3.0-rc.1")
        self.assertEqual(next_version("1.3.0-rc.2", ["feat!: a"], prerelease="rc"), "2.0.0-rc.1")
        self.assertEqual(next_version("1.2.3", ["fix: a"], prerelease="alpha-2"), "1.2.4-alpha-2.1")

    def test_prerelease_never_goes_backwards(self) -> None:
        with self.assertRaises(SemverBumpError):
            next_version("1.3.0-rc.1", ["fix: a"], prerelease="beta")

    def test_prerelease_without_release_commits_is_unchanged(self) -> None:
        self.assertEqual(next_version("1.3.0-rc.1", ["docs: a"], prerelease="rc"), "1.3.0-rc.1")

    def test_accepts_version_instance_and_generator(self) -> None:
        titles = (t for t in ["fix: a", "feat: b"])
        self.assertEqual(next_version(Version(1, 0, 0), titles), "1.1.0")

    def test_is_deterministic(self) -> None:
        titles = ["fix: a", "feat: b", "docs: c"]
        self.assertEqual(plan_bump("1.0.0", titles), plan_bump("1.0.0", titles))


class TestPlanBump(unittest.TestCase):
    def test_plan_reports_triggers_in_input_order(self) -> None:
        plan = plan_bump("1.0.0", ["feat: b", "fix: a", "docs: x", "feat(ui): c"])
        self.assertIsInstance(plan, BumpPlan)
        self.assertEqual(plan.current, Version(1, 0, 0))
        self.assertEqual(plan.next, Version(1, 1, 0))
        self.assertIs(plan.level, BumpLevel.MINOR)
        self.assertEqual([c.description for c in plan.triggers], ["b", "c"])

    def test_empty_plan(self) -> None:
        plan = plan_bump("1.0.0", [])
        self.assertEqual((plan.next, plan.level, plan.triggers), (Version(1, 0, 0), BumpLevel.NONE, ()))

    def test_malformed_record_reports_index(self) -> None:
        with self.assertRaisesRegex(SemverBumpError, r"^commit 1: malformed commit title"):
            plan_bump("1.0.0", ["fix: a", "oops", "feat: b"])

    def test_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(SemverBumpError):
            plan_bump("1.0", ["fix: a"])
        with self.assertRaises(TypeError):
            plan_bump("1.0.0", "fix: a")
        with self.assertRaises(TypeError):
            plan_bump("1.0.0", ["fix: a", None])
        with self.assertRaises(TypeError):
            plan_bump("1.0.0", ["fix: a"], prerelease=1)
        for label in ("", "1", "01", "rc.1", "rc ", "rc\n", "r_c", "+rc"):
            with self.subTest(label=label), self.assertRaises(SemverBumpError):
                plan_bump("1.0.0", ["fix: a"], prerelease=label)


if __name__ == "__main__":
    unittest.main()
