import json
import unittest

from repo_ready.lockfile_reconciler_l23_b01 import (
    DriftEntry,
    DriftReport,
    LockedPin,
    detect_drift,
    parse_lockfile,
    render_json,
    render_markdown,
)
from repo_ready.semver_solver_l23_b01 import (
    ResolutionError,
    Specifier,
    SpecifierSet,
    Version,
    parse_requirement,
    resolve,
)

HASH_A = "sha256:" + "a" * 64
HASH_B = "sha256:" + "b" * 64
HASH_C = "sha256:" + "c" * 64


def satisfies(constraint: str, version: str) -> bool:
    return SpecifierSet.parse(constraint).contains(Version(version))


class TestVersion(unittest.TestCase):
    def test_pep440_ordering(self) -> None:
        ordered = [
            "1.0.dev0",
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
            "1!0.1",
        ]
        versions = [Version(text) for text in ordered]
        self.assertEqual(sorted(reversed(versions)), versions)

    def test_trailing_zeros_and_normalisation(self) -> None:
        self.assertEqual(Version("1.0"), Version("1.0.0"))
        self.assertEqual(hash(Version("1.0")), hash(Version("1.0.0")))
        self.assertEqual(str(Version("v1.0-ALPHA-2")), "1.0a2")
        self.assertEqual(str(Version("1.0-1")), "1.0.post1")
        self.assertEqual(str(Version("2!1.0c3.dev4+Ubuntu-1")), "2!1.0rc3.dev4+ubuntu.1")

    def test_invalid_version_rejected(self) -> None:
        for text in ("", "abc", "1..0", "1.0+"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                Version(text)

    def test_prerelease_flag(self) -> None:
        self.assertTrue(Version("1.0rc1").is_prerelease)
        self.assertTrue(Version("1.0.dev3").is_prerelease)
        self.assertFalse(Version("1.0.post2").is_prerelease)


class TestSpecifiers(unittest.TestCase):
    def test_comparison_operators(self) -> None:
        cases = [
            ("==1.2", "1.2.0", True),
            ("==1.2", "1.2.1", False),
            ("==1.2", "1.2+local", True),
            ("==1.2+local", "1.2", False),
            ("!=1.2", "1.2", False),
            ("!=1.2", "1.3", True),
            (">=1.2", "1.2", True),
            (">=1.2", "1.1.9", False),
            ("<=1.2", "1.2", True),
            ("<=1.2", "1.2.1", False),
            (">1.2", "1.2", False),
            (">1.2", "1.2.1", True),
            (">1.2", "1.2.post1", False),
            (">1.2.post1", "1.2.post2", True),
            ("<2.0", "1.9", True),
            ("<2.0", "2.0", False),
            ("<2.0", "2.0rc1", False),
            ("<2.0rc2", "2.0rc1", True),
        ]
        for constraint, version, expected in cases:
            with self.subTest(constraint=constraint, version=version):
                self.assertEqual(satisfies(constraint, version), expected)

    def test_compatible_release(self) -> None:
        cases = [
            ("~=2.2", "2.2", True),
            ("~=2.2", "2.9.1", True),
            ("~=2.2", "3.0", False),
            ("~=2.2", "2.1", False),
            ("~=1.4.5", "1.4.5", True),
            ("~=1.4.5", "1.4.9", True),
            ("~=1.4.5", "1.5.0", False),
            ("~=1.4.5", "1.4.4", False),
            ("~=1.4.5a4", "1.4.5", True),
            ("~=1!2.0", "2.5", False),
        ]
        for constraint, version, expected in cases:
            with self.subTest(constraint=constraint, version=version):
                self.assertEqual(satisfies(constraint, version), expected)

    def test_compatible_release_needs_two_segments(self) -> None:
        with self.assertRaises(ValueError):
            Specifier.parse("~=1")

    def test_specifier_set_is_conjunction(self) -> None:
        self.assertTrue(satisfies(">=1.0, <2.0, !=1.5", "1.4"))
        self.assertFalse(satisfies(">=1.0, <2.0, !=1.5", "1.5"))
        self.assertTrue(satisfies("", "0.0.1"))
        with self.assertRaises(ValueError):
            SpecifierSet.parse("=>1.0")

    def test_parse_requirement(self) -> None:
        requirement = parse_requirement('Foo_Bar[extra] >=1.0,<2 ; python_version > "3.8"')
        self.assertEqual(requirement.name, "foo-bar")
        self.assertEqual(str(requirement.specifier), ">=1.0,<2")


class TestResolve(unittest.TestCase):
    def test_selects_highest_transitive_versions(self) -> None:
        index = {
            "app": {"1.0": ["lib>=1.0"], "2.0": ["lib~=2.1"]},
            "lib": {"1.0": [], "2.1.0": ["util<3"], "2.4.2": ["util<3"], "3.0": []},
            "util": {"2.9": [], "3.0": []},
        }
        result = resolve(["app"], index)
        self.assertEqual(list(result), ["app", "lib", "util"])
        self.assertEqual(
            {name: str(version) for name, version in result.items()},
            {"app": "2.0", "lib": "2.4.2", "util": "2.9"},
        )

    def test_diamond_conflict_backtracks(self) -> None:
        # a 2.0 needs shared>=2 but b only works with shared<2, so the
        # resolver must fall back to a 1.0.
        index = {
            "a": {"1.0": ["shared<2"], "2.0": ["shared>=2"]},
            "b": {"1.0": ["shared<2"]},
            "shared": {"1.0": [], "1.5": [], "2.0": []},
        }
        result = resolve(["a", "b"], index)
        self.assertEqual(
            {name: str(version) for name, version in result.items()},
            {"a": "1.0", "b": "1.0", "shared": "1.5"},
        )

    def test_backtracks_when_dependency_clashes_with_existing_pin(self) -> None:
        index = {
            "a": {"1.0": [], "2.0": []},
            "b": {"1.0": ["a<2"]},
        }
        result = resolve(["a", "b"], index)
        self.assertEqual(str(result["a"]), "1.0")

    def test_unsatisfiable_diamond_explains_conflict(self) -> None:
        index = {
            "a": {"1.0": ["shared>=2"]},
            "b": {"1.0": ["shared<2"]},
            "shared": {"1.0": [], "2.0": []},
        }
        with self.assertRaises(ResolutionError) as ctx:
            resolve(["a", "b"], index)
        conflict = ctx.exception.conflict
        self.assertEqual(conflict.package, "shared")
        self.assertEqual(conflict.constraints, (("a==1.0", ">=2"), ("b==1.0", "<2")))
        self.assertEqual(
            str(ctx.exception),
            "Cannot resolve 'shared': no version satisfies shared>=2 (required by a==1.0), "
            "shared<2 (required by b==1.0). Available versions: 1.0, 2.0.",
        )

    def test_unknown_package_is_reported(self) -> None:
        with self.assertRaises(ResolutionError) as ctx:
            resolve(["ghost>=1"], {})
        self.assertIn("Available versions: none.", str(ctx.exception))

    def test_prereleases_need_opt_in(self) -> None:
        index = {"lib": {"1.0": [], "2.0b1": []}}
        self.assertEqual(str(resolve(["lib"], index)["lib"]), "1.0")
        self.assertEqual(str(resolve(["lib"], index, allow_prereleases=True)["lib"]), "2.0b1")
        self.assertEqual(str(resolve(["lib>=2.0b1"], index)["lib"]), "2.0b1")

    def test_dependency_cycle_terminates(self) -> None:
        index = {"a": {"1.0": ["b"]}, "b": {"1.0": ["a==1.0"]}}
        self.assertEqual(list(resolve(["a"], index)), ["a", "b"])

    def test_names_are_canonicalised(self) -> None:
        index = {"Foo_Bar": {"1.0": ["Zope.Interface>=5"]}, "zope-interface": {"5.1": []}}
        self.assertEqual(list(resolve(["foo-bar"], index)), ["foo-bar", "zope-interface"])


class TestParseLockfile(unittest.TestCase):
    def test_parses_pins_hashes_and_continuations(self) -> None:
        text = (
            "# generated by pip-compile\n"
            "--index-url https://example.invalid/simple\n"
            "\n"
            f"Requests[socks]==2.31.0 \\\n    --hash={HASH_A} \\\n    --hash={HASH_B}\n"
            'colorama==0.4.6 ; sys_platform == "win32"  # via click\n'
        )
        pins = parse_lockfile(text)
        self.assertEqual(list(pins), ["requests", "colorama"])
        self.assertEqual(pins["requests"], LockedPin("requests", "2.31.0", frozenset({HASH_A, HASH_B})))
        self.assertEqual(pins["colorama"], LockedPin("colorama", "0.4.6"))

    def test_rejects_non_exact_pins(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2"):
            parse_lockfile("a==1.0\nb>=2.0\n")

    def test_rejects_invalid_versions_and_duplicates(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1"):
            parse_lockfile("a==not-a-version\n")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            parse_lockfile("Foo==1.0\nfoo==1.1\n")


class TestDetectDrift(unittest.TestCase):
    def setUp(self) -> None:
        self.baseline = parse_lockfile(
            f"alpha==1.0 --hash={HASH_A}\n"
            "beta==2.0\n"
            "delta==3.0\n"
            f"gamma==1.0 --hash={HASH_A}\n"
            "omega==1.0\n"
            f"same==1.0 --hash={HASH_A}\n"
        )
        self.current = parse_lockfile(
            f"alpha==1.0 --hash={HASH_C}\n"
            "beta==2.0.1\n"
            "delta==2.9\n"
            "epsilon==0.1\n"
            "gamma==1.0\n"
            "omega==1.0.0\n"
            f"same==1.0 --hash={HASH_A}\n"
        )
        self.report = detect_drift(self.baseline, self.current)

    def test_classifies_every_kind(self) -> None:
        self.assertEqual(
            self.report.entries,
            (
                DriftEntry("alpha", "hash_mismatch", "1.0", "1.0"),
                DriftEntry("beta", "upgraded", "2.0", "2.0.1"),
                DriftEntry("delta", "downgraded", "3.0", "2.9"),
                DriftEntry("epsilon", "added", None, "0.1"),
            ),
        )

    def test_removed_pins(self) -> None:
        report = detect_drift(self.current, self.baseline)
        self.assertIn(DriftEntry("epsilon", "removed", "0.1", None), report.entries)

    def test_hash_mismatch_requires_hashes_on_both_sides(self) -> None:
        # gamma lost its hashes, omega only changed its spelling: neither drifts.
        names = [entry.name for entry in self.report.entries]
        self.assertNotIn("gamma", names)
        self.assertNotIn("omega", names)
        self.assertNotIn("same", names)

    def test_identical_lockfiles_have_no_drift(self) -> None:
        report = detect_drift(self.baseline, self.baseline)
        self.assertFalse(report.has_drift)
        self.assertEqual(report.counts(), dict.fromkeys(report.counts(), 0))


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        # Deliberately unsorted to check that renderers sort by name.
        self.report = DriftReport(
            (
                DriftEntry("zlib", "removed", "1.0", None),
                DriftEntry("attrs", "upgraded", "22.0", "23.1"),
                DriftEntry("mypkg", "hash_mismatch", "0.3", "0.3"),
            )
        )

    def test_markdown_report(self) -> None:
        self.assertEqual(
            render_markdown(self.report),
            "# Lockfile drift report\n"
            "\n"
            "**Summary:** 0 added, 1 removed, 1 upgraded, 0 downgraded, 1 hash_mismatch\n"
            "\n"
            "| Package | Change | Baseline | Current |\n"
            "| --- | --- | --- | --- |\n"
            "| attrs | upgraded | 22.0 | 23.1 |\n"
            "| mypkg | hash_mismatch | 0.3 | 0.3 |\n"
            "| zlib | removed | 1.0 | - |\n",
        )

    def test_markdown_without_drift(self) -> None:
        self.assertEqual(render_markdown(DriftReport()), "# Lockfile drift report\n\nNo drift detected.\n")

    def test_json_report(self) -> None:
        rendered = render_json(self.report)
        payload = json.loads(rendered)
        self.assertEqual([change["name"] for change in payload["changes"]], ["attrs", "mypkg", "zlib"])
        self.assertEqual(
            payload["changes"][2], {"name": "zlib", "kind": "removed", "baseline": "1.0", "current": None}
        )
        self.assertEqual(
            payload["summary"],
            {"added": 0, "removed": 1, "upgraded": 1, "downgraded": 0, "hash_mismatch": 1},
        )
        self.assertTrue(rendered.endswith("}\n"))

    def test_rendering_is_deterministic(self) -> None:
        shuffled = DriftReport(tuple(reversed(self.report.entries)))
        self.assertEqual(render_json(shuffled), render_json(self.report))
        self.assertEqual(render_markdown(shuffled), render_markdown(self.report))


if __name__ == "__main__":
    unittest.main()
