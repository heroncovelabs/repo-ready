import json
import unittest

from repo_ready.lockfile_reconciler_l23_d01 import (
    DriftReport,
    LockedPin,
    LockfileParseError,
    detect_drift,
    parse_lockfile,
    render_json,
    render_markdown,
)
from repo_ready.semver_solver_l23_d01 import (
    InvalidSpecifier,
    InvalidVersion,
    ResolutionError,
    Specifier,
    SpecifierSet,
    Version,
    resolve,
)

SHA_A = "sha256:" + "a" * 64
SHA_B = "sha256:" + "b" * 64
SHA_C = "sha256:" + "c" * 64


def v(text: str) -> Version:
    return Version.parse(text)


def matches(spec: str, version: str) -> bool:
    return SpecifierSet.parse(spec).contains(v(version))


class TestVersion(unittest.TestCase):
    def test_parse_components(self) -> None:
        version = v("1!2.3.4rc2.post5.dev6+local.7")
        self.assertEqual(version.epoch, 1)
        self.assertEqual(version.release, (2, 3, 4))
        self.assertEqual(version.pre, ("rc", 2))
        self.assertEqual(version.post, 5)
        self.assertEqual(version.dev, 6)
        self.assertEqual(version.local, ("local", 7))
        self.assertEqual(str(version), "1!2.3.4rc2.post5.dev6+local.7")

    def test_normalises_aliases(self) -> None:
        self.assertEqual(str(v("V1.0-Alpha1")), "1.0a1")
        self.assertEqual(str(v("1.0c3")), "1.0rc3")
        self.assertEqual(str(v("1.0-2")), "1.0.post2")
        self.assertEqual(str(v("1.0.rev")), "1.0.post0")

    def test_ordering_follows_pep440(self) -> None:
        ordered = ["1.0.dev0", "1.0a1", "1.0b1", "1.0rc1", "1.0", "1.0+abc", "1.0.post1", "1.1", "1!0.1"]
        parsed = [v(text) for text in ordered]
        self.assertEqual(sorted(reversed(parsed)), parsed)

    def test_trailing_zeros_are_equal(self) -> None:
        self.assertEqual(v("1.0"), v("1.0.0"))
        self.assertEqual(hash(v("1.0")), hash(v("1.0.0")))

    def test_invalid_version(self) -> None:
        with self.assertRaises(InvalidVersion):
            v("not-a-version")


class TestSpecifier(unittest.TestCase):
    def test_comparison_operators(self) -> None:
        self.assertTrue(matches("==1.2", "1.2.0"))
        self.assertFalse(matches("==1.2", "1.2.1"))
        self.assertTrue(matches("!=1.2", "1.3"))
        self.assertFalse(matches("!=1.2", "1.2"))
        self.assertTrue(matches(">=1.2", "1.2"))
        self.assertTrue(matches("<=1.2", "1.2"))
        self.assertFalse(matches(">1.2", "1.2"))
        self.assertFalse(matches("<1.2", "1.2"))
        self.assertTrue(matches(">1.2", "1.2.1"))
        self.assertTrue(matches("<1.2", "1.1.9"))

    def test_exclusive_bounds_skip_pre_and_post_releases(self) -> None:
        self.assertFalse(matches("<1.7", "1.7rc1"))
        self.assertTrue(matches("<1.7rc2", "1.7rc1"))
        self.assertFalse(matches(">1.7", "1.7.post1"))
        self.assertTrue(matches(">1.7.post1", "1.7.post2"))

    def test_wildcards_and_local(self) -> None:
        self.assertTrue(matches("==1.2.*", "1.2.9"))
        self.assertFalse(matches("==1.2.*", "1.3"))
        self.assertTrue(matches("!=1.2.*", "1.3"))
        self.assertTrue(matches("==1.2", "1.2+local"))
        self.assertFalse(matches("==1.2+other", "1.2+local"))

    def test_compatible_release_two_segments(self) -> None:
        self.assertTrue(matches("~=2.2", "2.2"))
        self.assertTrue(matches("~=2.2", "2.9"))
        self.assertFalse(matches("~=2.2", "3.0"))
        self.assertFalse(matches("~=2.2", "2.1"))

    def test_compatible_release_three_segments(self) -> None:
        self.assertTrue(matches("~=1.4.5", "1.4.5"))
        self.assertTrue(matches("~=1.4.5", "1.4.99"))
        self.assertFalse(matches("~=1.4.5", "1.5.0"))
        self.assertFalse(matches("~=1.4.5", "1.4.4"))

    def test_compatible_release_with_suffixes(self) -> None:
        self.assertTrue(matches("~=2.2.post3", "2.3"))
        self.assertFalse(matches("~=2.2.post3", "2.2"))
        self.assertTrue(matches("~=1.0rc1", "1.0"))
        self.assertFalse(matches("~=1.0rc1", "2.0"))

    def test_specifier_set_is_conjunction(self) -> None:
        self.assertTrue(matches(">=1.0, <2.0, !=1.5", "1.4"))
        self.assertFalse(matches(">=1.0, <2.0, !=1.5", "1.5"))
        self.assertTrue(matches("", "0.0.1"))
        self.assertEqual(str(SpecifierSet.parse(" >=1.0 , <2 ")), ">=1.0,<2")

    def test_invalid_specifiers(self) -> None:
        for text in ("~=1", ">=1.*", "=>1.0", "==bogus"):
            with self.subTest(text=text), self.assertRaises(InvalidSpecifier):
                Specifier.parse(text)


class TestResolve(unittest.TestCase):
    def test_selects_highest_compatible_transitive_versions(self) -> None:
        index = {
            "app": {"1.0": {"lib": ">=1.0"}, "2.0": {"lib": "~=2.1"}},
            "lib": {"1.0": {}, "2.1": {"Util_Pkg": "<3"}, "2.4": {"util-pkg": "<3"}, "3.0": {}},
            "util.pkg": {"1.0": {}, "2.5": {}, "3.0": {}},
        }
        result = resolve({"app": ""}, index)
        self.assertEqual(result, {"app": v("2.0"), "lib": v("2.4"), "util-pkg": v("2.5")})
        self.assertEqual(list(result), ["app", "lib", "util-pkg"])

    def test_diamond_conflict_backtracks_to_older_version(self) -> None:
        index = {
            "a": {"1.0": {"shared": "<2"}, "2.0": {"shared": ">=2"}},
            "b": {"1.0": {"shared": "<2"}},
            "shared": {"1.0": {}, "1.5": {}, "2.0": {}},
        }
        result = resolve({"a": "", "b": ""}, index)
        self.assertEqual(result, {"a": v("1.0"), "b": v("1.0"), "shared": v("1.5")})

    def test_backtracks_across_levels(self) -> None:
        index = {
            "top": {"1.0": {"mid": ""}, "2.0": {"mid": ">=2"}},
            "mid": {"1.0": {"leaf": "==1.0"}, "2.0": {"leaf": "==9.0"}},
            "leaf": {"1.0": {}},
        }
        self.assertEqual(resolve({"top": ""}, index), {"leaf": v("1.0"), "mid": v("1.0"), "top": v("1.0")})

    def test_unsatisfiable_diamond_explains_conflict(self) -> None:
        index = {
            "a": {"2.0": {"shared": ">=2"}},
            "b": {"1.0": {"shared": "<2"}},
            "shared": {"1.0": {}, "2.0": {}},
        }
        with self.assertRaises(ResolutionError) as ctx:
            resolve({"a": "", "b": ""}, index)
        conflict = ctx.exception.conflict
        self.assertEqual(conflict.package, "shared")
        self.assertEqual({req.required_by for req in conflict.requirements}, {"a==2.0", "b==1.0"})
        message = str(ctx.exception)
        self.assertIn("cannot satisfy requirements on 'shared'", message)
        self.assertIn(">=2 (required by a==2.0)", message)
        self.assertIn("<2 (required by b==1.0)", message)
        self.assertIn("available versions: 2.0, 1.0", message)

    def test_conflict_with_already_pinned_package(self) -> None:
        index = {"a": {"1.0": {"b": ">=2"}}, "b": {"1.0": {}}}
        with self.assertRaises(ResolutionError) as ctx:
            resolve({"a": "", "b": "==1.0"}, index)
        self.assertEqual(ctx.exception.conflict.package, "b")
        self.assertIn("==1.0 (required by <root>)", str(ctx.exception))

    def test_missing_package(self) -> None:
        with self.assertRaises(ResolutionError) as ctx:
            resolve({"ghost": ">=1"}, {})
        self.assertIn("available versions: none", str(ctx.exception))

    def test_resolution_is_deterministic(self) -> None:
        index = {
            "x": {"1.0": {"z": "<2"}, "1.1": {"z": ">=2"}},
            "y": {"1.0": {"z": "<2"}, "1.1": {"z": "<3"}},
            "z": {"1.0": {}, "2.0": {}},
        }
        reordered = {name: dict(reversed(list(releases.items()))) for name, releases in reversed(list(index.items()))}
        self.assertEqual(resolve({"x": "", "y": ""}, index), resolve({"y": "", "x": ""}, reordered))


BASELINE = f"""\
# generated lockfile
--index-url https://example.invalid/simple
alpha==1.0 \\
    --hash={SHA_A}
Beta_Pkg==2.0
gamma[extra]==3.1 ; python_version >= "3.11" --hash={SHA_B}
removed-pkg==0.1
"""

CURRENT = f"""\
alpha==1.0 --hash={SHA_C}
beta-pkg==1.9  # pinned back
gamma==3.2 --hash={SHA_C}
new.pkg===4.0
"""


class TestParseLockfile(unittest.TestCase):
    def test_parses_pins_hashes_and_continuations(self) -> None:
        pins = parse_lockfile(BASELINE)
        self.assertEqual(list(pins), ["alpha", "beta-pkg", "gamma", "removed-pkg"])
        self.assertEqual(pins["alpha"], LockedPin("alpha", v("1.0"), frozenset({SHA_A})))
        self.assertEqual(pins["gamma"].version, v("3.1"))
        self.assertEqual(pins["gamma"].hashes, frozenset({SHA_B}))
        self.assertEqual(pins["beta-pkg"].hashes, frozenset())

    def test_rejects_unpinned_requirement(self) -> None:
        with self.assertRaisesRegex(LockfileParseError, "line 2"):
            parse_lockfile("alpha==1.0\nbeta>=2\n")

    def test_rejects_invalid_version_and_duplicates(self) -> None:
        with self.assertRaisesRegex(LockfileParseError, "invalid version"):
            parse_lockfile("alpha==oops\n")
        with self.assertRaisesRegex(LockfileParseError, "duplicate"):
            parse_lockfile("alpha==1.0\nAlpha==1.1\n")


class TestDetectDrift(unittest.TestCase):
    def setUp(self) -> None:
        self.report = detect_drift(parse_lockfile(BASELINE), parse_lockfile(CURRENT))

    def test_classifies_every_kind(self) -> None:
        kinds = {change.name: change.kind for change in self.report.changes}
        self.assertEqual(
            kinds,
            {
                "alpha": "hash_mismatch",
                "beta-pkg": "downgraded",
                "gamma": "upgraded",
                "new-pkg": "added",
                "removed-pkg": "removed",
            },
        )
        self.assertEqual(
            self.report.counts(),
            {"added": 1, "removed": 1, "upgraded": 1, "downgraded": 1, "hash_mismatch": 1},
        )

    def test_hash_mismatch_requires_hashes_on_both_sides(self) -> None:
        hashed = parse_lockfile(f"alpha==1.0 --hash={SHA_A} --hash={SHA_B}\n")
        self.assertFalse(detect_drift(hashed, parse_lockfile(f"alpha==1.0 --hash={SHA_B} --hash={SHA_A}\n")).has_drift)
        self.assertFalse(detect_drift(hashed, parse_lockfile("alpha==1.0\n")).has_drift)
        mismatch = detect_drift(hashed, parse_lockfile(f"alpha==1.0 --hash={SHA_A}\n"))
        self.assertEqual([change.kind for change in mismatch.changes], ["hash_mismatch"])

    def test_equivalent_versions_are_not_drift(self) -> None:
        self.assertFalse(detect_drift(parse_lockfile("alpha==1.0\n"), parse_lockfile("alpha==1.0.0\n")).has_drift)


class TestRenderReports(unittest.TestCase):
    def setUp(self) -> None:
        self.report = detect_drift(parse_lockfile(BASELINE), parse_lockfile(CURRENT))

    def test_markdown_report(self) -> None:
        expected = (
            "# Lockfile drift report\n"
            "\n"
            "| Package | Change | Baseline | Current |\n"
            "| --- | --- | --- | --- |\n"
            "| alpha | hash_mismatch | 1.0 | 1.0 |\n"
            "| beta-pkg | downgraded | 2.0 | 1.9 |\n"
            "| gamma | upgraded | 3.1 | 3.2 |\n"
            "| new-pkg | added | - | 4.0 |\n"
            "| removed-pkg | removed | 0.1 | - |\n"
            "\n"
            "Summary: 1 added, 1 removed, 1 upgraded, 1 downgraded, 1 hash_mismatch\n"
        )
        self.assertEqual(render_markdown(self.report), expected)

    def test_markdown_without_drift(self) -> None:
        text = render_markdown(DriftReport(()))
        self.assertIn("No drift detected.", text)
        self.assertNotIn("| Package |", text)

    def test_json_report(self) -> None:
        payload = json.loads(render_json(self.report))
        self.assertEqual(
            [change["name"] for change in payload["changes"]],
            ["alpha", "beta-pkg", "gamma", "new-pkg", "removed-pkg"],
        )
        alpha = payload["changes"][0]
        self.assertEqual(
            alpha,
            {
                "name": "alpha",
                "change": "hash_mismatch",
                "baseline": "1.0",
                "current": "1.0",
                "baseline_hashes": [SHA_A],
                "current_hashes": [SHA_C],
            },
        )
        self.assertIsNone(payload["changes"][3]["baseline"])
        self.assertEqual(payload["summary"]["hash_mismatch"], 1)

    def test_rendering_is_deterministic_and_sorted(self) -> None:
        shuffled = DriftReport(tuple(reversed(self.report.changes)))
        self.assertEqual(render_json(shuffled), render_json(self.report))
        self.assertEqual(render_markdown(shuffled), render_markdown(self.report))
        self.assertTrue(render_json(self.report).endswith("}\n"))


if __name__ == "__main__":
    unittest.main()
