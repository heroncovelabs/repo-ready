import json
import unittest

from repo_ready.lockfile_reconciler_l23_c01 import (
    DriftEntry,
    LockedPin,
    detect_drift,
    parse_lockfile,
    render_json,
    render_markdown,
)
from repo_ready.semver_solver_l23_c01 import (
    ResolutionError,
    Specifier,
    SpecifierSet,
    Version,
    parse_requirement,
    resolve,
)

HASH_A = "sha256:" + "a" * 64
HASH_B = "sha256:" + "b" * 64


def matches(spec: str, version: str) -> bool:
    return SpecifierSet.parse(spec).contains(Version.parse(version))


class TestVersion(unittest.TestCase):
    def test_pep440_ordering(self) -> None:
        ordered = [
            "1.0.dev1",
            "1.0a1.dev1",
            "1.0a1",
            "1.0b2",
            "1.0rc1",
            "1.0",
            "1.0+local.1",
            "1.0.post1.dev1",
            "1.0.post1",
            "1.1",
            "1!0.1",
        ]
        versions = [Version.parse(text) for text in ordered]
        self.assertEqual(sorted(reversed(versions)), versions)

    def test_trailing_zeros_and_normalisation(self) -> None:
        self.assertEqual(Version.parse("1.0"), Version.parse("1.0.0"))
        self.assertEqual(str(Version.parse("V1.0-ALPHA.2")), "1.0a2")
        self.assertEqual(str(Version.parse("2.0-3")), "2.0.post3")

    def test_invalid_version(self) -> None:
        with self.assertRaises(ValueError):
            Version.parse("not-a-version")


class TestSpecifiers(unittest.TestCase):
    def test_comparison_operators(self) -> None:
        self.assertTrue(matches("==1.2", "1.2.0"))
        self.assertFalse(matches("==1.2", "1.2.1"))
        self.assertTrue(matches("!=1.2", "1.3"))
        self.assertFalse(matches("!=1.2", "1.2"))
        self.assertTrue(matches(">=1.2,<2", "1.9"))
        self.assertFalse(matches(">=1.2,<2", "2.0"))
        self.assertTrue(matches("<=1.2", "1.2"))
        self.assertTrue(matches(">1.2", "1.2.1"))
        self.assertFalse(matches(">1.2", "1.2"))

    def test_wildcards(self) -> None:
        self.assertTrue(matches("==1.2.*", "1.2.7"))
        self.assertFalse(matches("==1.2.*", "1.3"))
        self.assertFalse(matches("!=1.2.*", "1.2.0"))

    def test_compatible_release(self) -> None:
        self.assertTrue(matches("~=1.4.2", "1.4.2"))
        self.assertTrue(matches("~=1.4.2", "1.4.9"))
        self.assertFalse(matches("~=1.4.2", "1.5.0"))
        self.assertFalse(matches("~=1.4.2", "1.4.1"))
        self.assertTrue(matches("~=1.4", "1.9"))
        self.assertFalse(matches("~=1.4", "2.0"))
        self.assertTrue(matches("~=2.2.post3", "2.2.post4"))

    def test_compatible_release_needs_two_segments(self) -> None:
        with self.assertRaises(ValueError):
            Specifier.parse("~=1")

    def test_prerelease_handling(self) -> None:
        self.assertFalse(matches(">=1.0", "2.0b1"))
        self.assertTrue(matches(">=2.0b1", "2.0b2"))
        self.assertFalse(matches("<2.0", "2.0a1"))
        self.assertFalse(matches(">1.0", "1.0.post1"))
        self.assertTrue(matches("<=1.0", "1.0+local"))

    def test_invalid_specifier(self) -> None:
        for text in ("=>1.0", ">=1.*", "1.0"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                Specifier.parse(text)

    def test_parse_requirement_normalises_name(self) -> None:
        requirement = parse_requirement("Foo_Bar >=1.0, <2")
        self.assertEqual(requirement.name, "foo-bar")
        self.assertEqual(str(requirement), "foo-bar>=1.0,<2")


class TestResolve(unittest.TestCase):
    def test_selects_highest_compatible_transitively(self) -> None:
        index = {
            "app": {"1.0": ["lib~=1.4"]},
            "lib": {"1.3": [], "1.4.0": ["util>=2"], "1.6": ["util>=2"], "2.0": []},
            "util": {"1.0": [], "2.1": [], "3.0b1": []},
        }
        pins = resolve(["app"], index)
        self.assertEqual({name: str(version) for name, version in pins.items()}, {
            "app": "1.0",
            "lib": "1.6",
            "util": "2.1",
        })
        self.assertEqual(list(pins), ["app", "lib", "util"])

    def test_diamond_conflict_backtracks(self) -> None:
        index = {
            "a": {"1.0": ["c<2"], "2.0": ["c>=2"]},
            "b": {"1.0": ["c<2"]},
            "c": {"1.0": [], "1.5": [], "2.0": []},
        }
        pins = resolve(["a", "b"], index)
        self.assertEqual({name: str(version) for name, version in pins.items()}, {
            "a": "1.0",
            "b": "1.0",
            "c": "1.5",
        })

    def test_backtracks_when_dependency_clashes_with_existing_pin(self) -> None:
        index = {
            "a": {"1.0": [], "2.0": []},
            "z": {"1.0": ["a<2"], "2.0": ["a<2", "missing"]},
        }
        pins = resolve(["a", "z"], index)
        self.assertEqual(str(pins["a"]), "1.0")
        self.assertEqual(str(pins["z"]), "1.0")

    def test_unsatisfiable_diamond_explains_conflict(self) -> None:
        index = {
            "a": {"1.0": ["c>=2"]},
            "b": {"1.0": ["c<2"]},
            "c": {"1.0": [], "2.0": []},
        }
        with self.assertRaises(ResolutionError) as ctx:
            resolve(["a", "b"], index)
        message = str(ctx.exception)
        self.assertIn("c: no version satisfies", message)
        self.assertIn(">=2 (required by a==1.0)", message)
        self.assertIn("<2 (required by b==1.0)", message)
        self.assertIn("available: 1.0, 2.0", message)

    def test_unknown_package_is_reported(self) -> None:
        with self.assertRaises(ResolutionError) as ctx:
            resolve(["ghost>=1"], {})
        self.assertEqual(ctx.exception.conflicts, ["ghost: not found in the package index (required by root)"])

    def test_step_limit(self) -> None:
        index = {"a": {str(n): ["b>=1"] for n in range(1, 6)}, "b": {"0.5": []}}
        with self.assertRaises(ResolutionError) as ctx:
            resolve(["a"], index, max_steps=3)
        self.assertIn("search aborted after 3 steps", str(ctx.exception))


BASELINE = """\
# generated by pip-compile
--index-url https://pypi.org/simple
alpha==1.0 \\
    --hash={a}
beta==2.0  # pinned
Gamma_Pkg==3.0 ; python_version >= "3.8"
delta==1.0.0 --hash={a}
epsilon==4.0
""".format(a=HASH_A)

CURRENT = """\
alpha==1.1 \\
    --hash={b}
gamma-pkg==2.9
delta==1.0 \\
    --hash={a} \\
    --hash={b}
epsilon==4.0
zeta==0.1
""".format(a=HASH_A, b=HASH_B)


class TestParseLockfile(unittest.TestCase):
    def test_parses_pins_hashes_and_continuations(self) -> None:
        pins = parse_lockfile(BASELINE)
        self.assertEqual(list(pins), ["alpha", "beta", "delta", "epsilon", "gamma-pkg"])
        self.assertEqual(pins["alpha"], LockedPin("alpha", "1.0", frozenset({HASH_A})))
        self.assertEqual(pins["gamma-pkg"].version, "3.0")
        self.assertEqual(pins["beta"].hashes, frozenset())

    def test_rejects_unpinned_requirement(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2"):
            parse_lockfile("alpha==1.0\nbeta>=2\n")

    def test_rejects_duplicate_pin(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate"):
            parse_lockfile("alpha==1.0\nAlpha==1.1\n")

    def test_rejects_malformed_hash(self) -> None:
        with self.assertRaisesRegex(ValueError, "malformed hash"):
            parse_lockfile("alpha==1.0 --hash=sha256:xyz\n")


class TestDetectDrift(unittest.TestCase):
    def setUp(self) -> None:
        self.entries = detect_drift(parse_lockfile(BASELINE), parse_lockfile(CURRENT))

    def test_classifies_every_change(self) -> None:
        self.assertEqual(
            [(entry.name, entry.change, entry.old_version, entry.new_version) for entry in self.entries],
            [
                ("alpha", "upgraded", "1.0", "1.1"),
                ("beta", "removed", "2.0", None),
                ("delta", "hash-mismatch", "1.0.0", "1.0"),
                ("gamma-pkg", "downgraded", "3.0", "2.9"),
                ("zeta", "added", None, "0.1"),
            ],
        )

    def test_hash_mismatch_lists_hash_differences(self) -> None:
        delta = next(entry for entry in self.entries if entry.name == "delta")
        self.assertEqual(delta.hashes_added, (HASH_B,))
        self.assertEqual(delta.hashes_removed, ())

    def test_hash_removed_on_same_version_is_mismatch(self) -> None:
        entries = detect_drift(parse_lockfile(f"alpha==1.0 --hash={HASH_A}\n"), parse_lockfile("alpha==1.0\n"))
        self.assertEqual(entries, [DriftEntry("alpha", "hash-mismatch", "1.0", "1.0", (), (HASH_A,))])

    def test_identical_lockfiles_have_no_drift(self) -> None:
        self.assertEqual(detect_drift(parse_lockfile(BASELINE), parse_lockfile(BASELINE)), [])


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.entries = detect_drift(parse_lockfile(BASELINE), parse_lockfile(CURRENT))

    def test_markdown_report(self) -> None:
        self.assertEqual(
            render_markdown(reversed(self.entries)),
            "# Lockfile drift report\n"
            "\n"
            "| Package | Change | Baseline | Current |\n"
            "| --- | --- | --- | --- |\n"
            "| alpha | upgraded | 1.0 | 1.1 |\n"
            "| beta | removed | 2.0 | - |\n"
            "| delta | hash-mismatch | 1.0.0 | 1.0 |\n"
            "| gamma-pkg | downgraded | 3.0 | 2.9 |\n"
            "| zeta | added | - | 0.1 |\n"
            "\n"
            "Summary: 1 added, 1 removed, 1 upgraded, 1 downgraded, 1 hash-mismatch\n",
        )

    def test_markdown_without_drift(self) -> None:
        self.assertEqual(render_markdown([]), "# Lockfile drift report\n\nNo drift detected.\n")

    def test_json_report_is_sorted_and_deterministic(self) -> None:
        text = render_json(reversed(self.entries))
        self.assertEqual(text, render_json(self.entries))
        payload = json.loads(text)
        self.assertEqual([change["name"] for change in payload["changes"]], [
            "alpha",
            "beta",
            "delta",
            "gamma-pkg",
            "zeta",
        ])
        self.assertEqual(payload["changes"][2], {
            "change": "hash-mismatch",
            "hashes_added": [HASH_B],
            "hashes_removed": [],
            "name": "delta",
            "new_version": "1.0",
            "old_version": "1.0.0",
        })
        self.assertEqual(payload["summary"], {
            "added": 1,
            "downgraded": 1,
            "hash-mismatch": 1,
            "removed": 1,
            "upgraded": 1,
        })
        self.assertEqual(list(payload), ["changes", "summary"])


if __name__ == "__main__":
    unittest.main()
