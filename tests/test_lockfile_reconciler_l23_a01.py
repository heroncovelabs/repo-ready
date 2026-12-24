import json
import unittest

from repo_ready.lockfile_reconciler_l23_a01 import (
    LockedPin,
    LockfileParseError,
    detect_drift,
    parse_lockfile,
    render_json,
    render_markdown,
)
from repo_ready.semver_solver_l23_a01 import (
    InvalidSpecifier,
    InvalidVersion,
    Requirement,
    ResolutionError,
    SpecifierSet,
    Version,
    canonicalize_name,
    resolve,
)

SHA_A = "sha256:" + "a" * 64
SHA_B = "sha256:" + "b" * 64


def matches(spec: str, version: str) -> bool:
    return SpecifierSet.parse(spec).contains(version)


class TestVersion(unittest.TestCase):
    def test_pep440_ordering(self) -> None:
        ordered = [
            "1.0.dev1",
            "1.0a1",
            "1.0a2.dev1",
            "1.0a2",
            "1.0b1",
            "1.0rc1",
            "1.0",
            "1.0+local.1",
            "1.0.post1.dev0",
            "1.0.post1",
            "1.1",
            "2!0.1",
        ]
        versions = [Version.parse(text) for text in ordered]
        self.assertEqual(sorted(reversed(versions)), versions)

    def test_trailing_zeros_and_normalisation(self) -> None:
        self.assertEqual(Version.parse("1.0"), Version.parse("1.0.0"))
        self.assertEqual(str(Version.parse("1.0-ALPHA-2")), "1.0a2")
        self.assertEqual(str(Version.parse("v1.2.post")), "1.2.post0")
        self.assertEqual(str(Version.parse("1.0-3")), "1.0.post3")
        self.assertTrue(Version.parse("1.0c1") == Version.parse("1.0rc1"))

    def test_invalid_version(self) -> None:
        with self.assertRaises(InvalidVersion):
            Version.parse("not-a-version")

    def test_canonicalize_name(self) -> None:
        self.assertEqual(canonicalize_name("Foo_Bar.baz"), "foo-bar-baz")


class TestSpecifiers(unittest.TestCase):
    def test_basic_operators(self) -> None:
        self.assertTrue(matches("==1.2", "1.2.0"))
        self.assertFalse(matches("==1.2", "1.2.1"))
        self.assertTrue(matches("!=1.2", "1.3"))
        self.assertFalse(matches("!=1.2", "1.2"))
        self.assertTrue(matches(">=1.2", "1.2"))
        self.assertTrue(matches("<=1.2", "1.2"))
        self.assertFalse(matches(">1.2", "1.2"))
        self.assertTrue(matches(">1.2", "1.2.1"))
        self.assertTrue(matches("<2", "1.9"))
        self.assertTrue(matches(">=1.0, <2.0, !=1.5", "1.4"))
        self.assertFalse(matches(">=1.0, <2.0, !=1.5", "1.5"))

    def test_compatible_release(self) -> None:
        self.assertTrue(matches("~=1.4.2", "1.4.2"))
        self.assertTrue(matches("~=1.4.2", "1.4.9"))
        self.assertFalse(matches("~=1.4.2", "1.5.0"))
        self.assertFalse(matches("~=1.4.2", "1.4.1"))
        self.assertTrue(matches("~=2.2", "2.9"))
        self.assertFalse(matches("~=2.2", "3.0"))
        self.assertFalse(matches("~=2.2", "2.1"))

    def test_compatible_release_requires_two_segments(self) -> None:
        with self.assertRaises(InvalidSpecifier):
            SpecifierSet.parse("~=1")

    def test_wildcards(self) -> None:
        self.assertTrue(matches("==1.4.*", "1.4.7"))
        self.assertFalse(matches("==1.4.*", "1.5"))
        self.assertTrue(matches("!=1.4.*", "1.5"))
        with self.assertRaises(InvalidSpecifier):
            SpecifierSet.parse(">=1.4.*")

    def test_prereleases_excluded_unless_mentioned(self) -> None:
        self.assertFalse(matches(">=1.0", "2.0b1"))
        self.assertTrue(matches(">=2.0b1", "2.0b2"))
        self.assertFalse(matches("<2.0", "2.0rc1"))
        self.assertTrue(SpecifierSet.parse(">=1.0").contains("2.0b1", prereleases=True))

    def test_exclusive_bounds_skip_post_and_local(self) -> None:
        self.assertFalse(matches(">1.7", "1.7.post1"))
        self.assertTrue(matches(">1.7.post1", "1.7.post2"))
        self.assertTrue(matches("==1.7", "1.7+local"))
        self.assertFalse(matches("==1.7+abc", "1.7+xyz"))

    def test_requirement_parsing(self) -> None:
        requirement = Requirement.parse("Requests[socks] >=2.0, <3 ; python_version >= '3.8'")
        self.assertEqual(requirement.name, "requests")
        self.assertEqual(str(requirement.specifier), ">=2.0,<3")


class TestResolve(unittest.TestCase):
    def test_selects_highest_compatible_transitively(self) -> None:
        index = {
            "app": {"1.0": ["lib~=1.2"], "2.0": ["lib>=3"]},
            "lib": {"1.1": [], "1.2": ["util"], "1.9": ["util<2"], "3.0": []},
            "util": {"1.0": [], "1.5": [], "2.0": []},
        }
        result = resolve(["app<2"], index)
        self.assertEqual({name: str(v) for name, v in result.items()}, {"app": "1.0", "lib": "1.9", "util": "1.5"})
        self.assertEqual(list(result), ["app", "lib", "util"])

    def test_diamond_conflict_backtracks(self) -> None:
        index = {
            "a": {"1.0": ["c<2"], "2.0": ["c>=2"]},
            "b": {"1.0": ["c<2"]},
            "c": {"1.0": [], "1.5": [], "2.0": []},
        }
        result = resolve(["a", "b"], index)
        self.assertEqual({name: str(v) for name, v in result.items()}, {"a": "1.0", "b": "1.0", "c": "1.5"})

    def test_backtracks_when_dependency_conflicts_with_pinned_package(self) -> None:
        index = {
            "a": {"1.0": [], "2.0": []},
            "b": {"1.0": ["a<2"]},
        }
        result = resolve(["a", "b"], index)
        self.assertEqual(str(result["a"]), "1.0")

    def test_unsatisfiable_diamond_explains_conflict(self) -> None:
        index = {
            "a": {"1.0": ["c>=2"]},
            "b": {"1.0": ["c<2"]},
            "c": {"1.0": [], "2.0": []},
        }
        with self.assertRaises(ResolutionError) as ctx:
            resolve(["a", "b"], index)
        message = str(ctx.exception)
        self.assertIn("c: no version satisfies all constraints", message)
        self.assertIn("c>=2 (required by a==1.0)", message)
        self.assertIn("c<2 (required by b==1.0)", message)
        self.assertIn("available versions: 2.0, 1.0", message)
        self.assertEqual(ctx.exception.conflicts[0].package, "c")

    def test_missing_package_is_reported(self) -> None:
        with self.assertRaises(ResolutionError) as ctx:
            resolve(["ghost>=1"], {})
        self.assertIn("ghost: no versions are available", str(ctx.exception))
        self.assertIn("ghost>=1 (required by <root>)", str(ctx.exception))

    def test_resolution_is_deterministic(self) -> None:
        index = {
            "x": {"1.0": ["y"], "1.1": ["y<1.1"]},
            "y": {"1.0": [], "1.1": []},
        }
        results = {tuple((n, str(v)) for n, v in resolve(["x", "y"], index).items()) for _ in range(5)}
        self.assertEqual(results, {(("x", "1.1"), ("y", "1.0"))})


BASELINE = f"""\
# generated lock
--index-url https://pypi.org/simple
alpha==1.0.0 \\
    --hash={SHA_A}
Beta_Pkg==2.0.0
gamma==3.1.0  # pinned for reasons
delta==1.0.0 --hash={SHA_A}
epsilon==0.9 --hash={SHA_A}
"""

CURRENT = f"""\
alpha==1.0.0 \\
    --hash={SHA_B}
beta-pkg==2.1.0
gamma==3.0.0
delta==1.0.0 --hash={SHA_A}
zeta==0.1.0 ; python_version >= "3.8"
"""


class TestParseLockfile(unittest.TestCase):
    def test_parses_pins_hashes_and_continuations(self) -> None:
        pins = parse_lockfile(BASELINE)
        self.assertEqual(sorted(pins), ["alpha", "beta-pkg", "delta", "epsilon", "gamma"])
        self.assertEqual(pins["alpha"], LockedPin("alpha", "1.0.0", frozenset({SHA_A})))
        self.assertEqual(pins["gamma"].hashes, frozenset())

    def test_rejects_unpinned_requirement(self) -> None:
        with self.assertRaisesRegex(LockfileParseError, "line 2"):
            parse_lockfile("alpha==1.0\nbeta>=2\n")

    def test_rejects_duplicates(self) -> None:
        with self.assertRaisesRegex(LockfileParseError, "duplicate"):
            parse_lockfile("alpha==1.0\nAlpha==1.1\n")


class TestDetectDrift(unittest.TestCase):
    def setUp(self) -> None:
        self.report = detect_drift(parse_lockfile(BASELINE), parse_lockfile(CURRENT))

    def test_classifies_every_change(self) -> None:
        changes = {entry.name: entry.change for entry in self.report.entries}
        self.assertEqual(
            changes,
            {
                "alpha": "hash-mismatch",
                "beta-pkg": "upgraded",
                "epsilon": "removed",
                "gamma": "downgraded",
                "zeta": "added",
            },
        )
        self.assertEqual([entry.name for entry in self.report.entries], sorted(changes))

    def test_hash_mismatch_requires_hashes_on_both_sides(self) -> None:
        baseline = {"pkg": LockedPin("pkg", "1.0", frozenset({SHA_A}))}
        self.assertFalse(detect_drift(baseline, {"pkg": LockedPin("pkg", "1.0")}).has_drift)
        self.assertFalse(detect_drift(baseline, baseline).has_drift)
        mismatched = {"pkg": LockedPin("pkg", "1.0", frozenset({SHA_B}))}
        self.assertEqual(detect_drift(baseline, mismatched).entries[0].change, "hash-mismatch")

    def test_version_comparison_uses_pep440(self) -> None:
        baseline = {"pkg": LockedPin("pkg", "1.0rc1")}
        self.assertEqual(detect_drift(baseline, {"pkg": LockedPin("pkg", "1.0")}).entries[0].change, "upgraded")
        same = {"pkg": LockedPin("pkg", "1.0.0rc1")}
        self.assertFalse(detect_drift(baseline, same).has_drift)

    def test_summary_counts(self) -> None:
        self.assertEqual(
            self.report.summary(),
            {"added": 1, "removed": 1, "upgraded": 1, "downgraded": 1, "hash-mismatch": 1},
        )


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = detect_drift(parse_lockfile(BASELINE), parse_lockfile(CURRENT))

    def test_markdown(self) -> None:
        expected = (
            "# Lockfile drift report\n"
            "\n"
            "Summary: 1 added, 1 removed, 1 upgraded, 1 downgraded, 1 hash-mismatch\n"
            "\n"
            "| Package | Change | Baseline | Current |\n"
            "| --- | --- | --- | --- |\n"
            "| alpha | hash-mismatch | 1.0.0 | 1.0.0 |\n"
            "| beta-pkg | upgraded | 2.0.0 | 2.1.0 |\n"
            "| epsilon | removed | 0.9 | - |\n"
            "| gamma | downgraded | 3.1.0 | 3.0.0 |\n"
            "| zeta | added | - | 0.1.0 |\n"
        )
        self.assertEqual(render_markdown(self.report), expected)

    def test_markdown_without_drift(self) -> None:
        empty = detect_drift({}, {})
        self.assertEqual(render_markdown(empty), "# Lockfile drift report\n\nNo drift detected.\n")

    def test_json(self) -> None:
        rendered = render_json(self.report)
        payload = json.loads(rendered)
        self.assertEqual([change["name"] for change in payload["changes"]], ["alpha", "beta-pkg", "epsilon", "gamma", "zeta"])
        self.assertEqual(
            payload["changes"][0],
            {
                "name": "alpha",
                "change": "hash-mismatch",
                "baseline_version": "1.0.0",
                "current_version": "1.0.0",
                "baseline_hashes": [SHA_A],
                "current_hashes": [SHA_B],
            },
        )
        self.assertEqual(payload["changes"][2]["current_version"], None)
        self.assertEqual(payload["summary"]["removed"], 1)
        self.assertTrue(rendered.endswith("}\n"))

    def test_rendering_is_deterministic_regardless_of_input_order(self) -> None:
        baseline = parse_lockfile(BASELINE)
        current = parse_lockfile(CURRENT)
        reversed_report = detect_drift(dict(reversed(baseline.items())), dict(reversed(current.items())))
        self.assertEqual(render_json(reversed_report), render_json(self.report))
        self.assertEqual(render_markdown(reversed_report), render_markdown(self.report))


if __name__ == "__main__":
    unittest.main()
