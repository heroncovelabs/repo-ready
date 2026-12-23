import json
import unittest

from repo_ready.lockfile_reconciler_l23_b01 import (
    LockfileParseError,
    PinnedRequirement,
    detect_drift,
    parse_lockfile,
    render_json,
    render_markdown,
)
from repo_ready.semver_solver_l23_b01 import (
    InvalidSpecifier,
    InvalidVersion,
    Requirement,
    ResolutionError,
    SpecifierSet,
    Version,
    resolve,
)

HASH_A = "sha256:" + "a1" * 4
HASH_B = "sha256:" + "b2" * 4
HASH_C = "sha256:" + "c3" * 4


def satisfies(specifier: str, version: str) -> bool:
    return SpecifierSet.parse(specifier).contains(Version.parse(version))


def pin(name: str, version: str, *hashes: str) -> PinnedRequirement:
    return PinnedRequirement(name, Version.parse(version), frozenset(hashes))


class TestVersion(unittest.TestCase):
    def test_parse_normalises_alternate_spellings(self) -> None:
        self.assertEqual(str(Version.parse("v1.0-ALPHA.2")), "1.0a2")
        self.assertEqual(str(Version.parse("1.0-1")), "1.0.post1")
        self.assertEqual(str(Version.parse("2!1.0.rev3-dev4+ubuntu-1")), "2!1.0.post3.dev4+ubuntu.1")

    def test_ordering_follows_pep440(self) -> None:
        ordered = [
            "1.0.dev0", "1.0a1", "1.0a2.dev1", "1.0a2", "1.0b1", "1.0rc1", "1.0",
            "1.0+abc", "1.0+5", "1.0.post1.dev0", "1.0.post1", "1.1", "1!0.1",
        ]
        parsed = [Version.parse(text) for text in ordered]
        self.assertEqual(sorted(reversed(parsed)), parsed)

    def test_trailing_zeros_are_equal(self) -> None:
        self.assertEqual(Version.parse("1.0"), Version.parse("1.0.0"))
        self.assertEqual(hash(Version.parse("1.0")), hash(Version.parse("1.0.0")))

    def test_invalid_version(self) -> None:
        with self.assertRaises(InvalidVersion):
            Version.parse("not-a-version")


class TestSpecifiers(unittest.TestCase):
    def test_comparison_operators(self) -> None:
        self.assertTrue(satisfies("==1.2", "1.2.0"))
        self.assertFalse(satisfies("==1.2", "1.2.1"))
        self.assertTrue(satisfies("!=1.2", "1.3"))
        self.assertFalse(satisfies("!=1.2", "1.2"))
        self.assertTrue(satisfies(">=1.2,<2", "1.9.9"))
        self.assertFalse(satisfies(">=1.2,<2", "2.0"))
        self.assertTrue(satisfies("<=1.2", "1.2"))
        self.assertFalse(satisfies(">1.2", "1.2"))
        self.assertTrue(satisfies(">1.2", "1.2.1"))

    def test_compatible_release(self) -> None:
        self.assertTrue(satisfies("~=2.2", "2.2"))
        self.assertTrue(satisfies("~=2.2", "2.9"))
        self.assertFalse(satisfies("~=2.2", "3.0"))
        self.assertFalse(satisfies("~=2.2", "2.1"))
        self.assertTrue(satisfies("~=1.4.5", "1.4.9"))
        self.assertFalse(satisfies("~=1.4.5", "1.5.0"))
        self.assertTrue(satisfies("~=1.4.5", "1.4.5.post1"))
        with self.assertRaises(InvalidSpecifier):
            SpecifierSet.parse("~=1")

    def test_wildcards_and_local_versions(self) -> None:
        self.assertTrue(satisfies("==1.4.*", "1.4.7"))
        self.assertFalse(satisfies("==1.4.*", "1.5"))
        self.assertFalse(satisfies("!=1.4.*", "1.4.0"))
        self.assertTrue(satisfies("==1.0", "1.0+local"))
        self.assertFalse(satisfies("==1.0+other", "1.0+local"))
        with self.assertRaises(InvalidSpecifier):
            SpecifierSet.parse(">=1.*")

    def test_prerelease_handling(self) -> None:
        self.assertFalse(satisfies(">=1.0", "2.0b1"))
        self.assertTrue(satisfies(">=2.0b1", "2.0b2"))
        self.assertFalse(satisfies("<2.0", "2.0rc1"))
        self.assertFalse(satisfies(">1.0", "1.0.post1"))

    def test_requirement_parse_canonicalises_name(self) -> None:
        requirement = Requirement.parse("Foo_Bar >= 1.0, < 2")
        self.assertEqual(requirement.name, "foo-bar")
        self.assertEqual(str(requirement), "foo-bar>=1.0,<2")


class TestResolve(unittest.TestCase):
    def test_selects_highest_compatible_transitive_versions(self) -> None:
        index = {
            "app": {"1.0": ["lib~=1.2"]},
            "lib": {"1.1": [], "1.2": ["util>=2"], "1.5": ["util>=2"], "2.0": []},
            "util": {"1.0": [], "2.0": [], "2.1": [], "3.0b1": []},
        }
        result = resolve(["app"], index)
        self.assertEqual(
            {name: str(version) for name, version in result.items()},
            {"app": "1.0", "lib": "1.5", "util": "2.1"},
        )
        self.assertEqual(list(result), ["app", "lib", "util"])

    def test_diamond_conflict_backtracks_to_older_version(self) -> None:
        index = {
            "left": {"1.0": ["shared<2"], "2.0": ["shared>=2"]},
            "right": {"1.0": ["shared<2"]},
            "shared": {"1.0": [], "1.5": [], "2.0": []},
        }
        result = resolve(["left", "right"], index)
        self.assertEqual(result["left"], Version.parse("1.0"))
        self.assertEqual(result["shared"], Version.parse("1.5"))

    def test_unsatisfiable_diamond_explains_conflict(self) -> None:
        index = {
            "left": {"2.0": ["shared>=2"]},
            "right": {"1.0": ["shared<2"]},
            "shared": {"1.0": [], "2.0": []},
        }
        with self.assertRaises(ResolutionError) as caught:
            resolve(["left>=2", "right"], index)
        conflict = caught.exception.conflict
        self.assertEqual(conflict.package, "shared")
        self.assertEqual(
            str(caught.exception),
            "no version of 'shared' satisfies all requirements:\n"
            "  - left 2.0 requires shared>=2\n"
            "  - right 1.0 requires shared<2\n"
            "  available versions: 1.0, 2.0",
        )

    def test_missing_package_is_reported(self) -> None:
        with self.assertRaises(ResolutionError) as caught:
            resolve(["ghost>=1"], {})
        self.assertIn("<root> requires ghost>=1", str(caught.exception))
        self.assertIn("no versions are available", str(caught.exception))

    def test_dependency_cycles_terminate(self) -> None:
        index = {"a": {"1.0": ["b"]}, "b": {"1.0": ["a==1.0"]}}
        self.assertEqual(set(resolve(["a"], index)), {"a", "b"})


class TestParseLockfile(unittest.TestCase):
    def test_parses_pins_hashes_and_continuations(self) -> None:
        text = (
            "# generated\n"
            "--index-url https://example.invalid/simple\n"
            "\n"
            f"Requests==2.32.0 \\\n    --hash={HASH_A} \\\n    --hash={HASH_B}\n"
            "idna==3.7 ; python_version >= '3.8'  # comment\n"
        )
        pins = parse_lockfile(text)
        self.assertEqual(list(pins), ["requests", "idna"])
        self.assertEqual(pins["requests"].hashes, frozenset({HASH_A, HASH_B}))
        self.assertEqual(pins["idna"].version, Version.parse("3.7"))
        self.assertEqual(pins["idna"].hashes, frozenset())

    def test_rejects_unpinned_and_duplicate_requirements(self) -> None:
        with self.assertRaisesRegex(LockfileParseError, "line 2"):
            parse_lockfile("a==1.0\nb>=2\n")
        with self.assertRaisesRegex(LockfileParseError, "duplicate pin for 'a-b'"):
            parse_lockfile("a_b==1.0\nA.B==1.0\n")


class TestDetectDrift(unittest.TestCase):
    def setUp(self) -> None:
        self.baseline = {
            "zeta": pin("zeta", "1.0"),
            "alpha": pin("alpha", "2.0", HASH_A),
            "beta": pin("beta", "1.5"),
            "gamma": pin("gamma", "3.0", HASH_B),
            "same": pin("same", "1.0", HASH_C),
        }
        self.current = {
            "alpha": pin("alpha", "2.1", HASH_B),
            "beta": pin("beta", "1.4"),
            "gamma": pin("gamma", "3.0.0", HASH_C),
            "same": pin("same", "1.0.0", HASH_C),
            "delta": pin("delta", "0.1"),
        }

    def test_classifies_changes_sorted_by_name(self) -> None:
        report = detect_drift(self.baseline, self.current)
        self.assertEqual(
            [(change.name, change.kind) for change in report.changes],
            [
                ("alpha", "upgraded"),
                ("beta", "downgraded"),
                ("delta", "added"),
                ("gamma", "hash_mismatch"),
                ("zeta", "removed"),
            ],
        )
        self.assertEqual(
            report.summary(),
            {"added": 1, "removed": 1, "upgraded": 1, "downgraded": 1, "hash_mismatch": 1},
        )

    def test_hash_mismatch_detected_from_parsed_lockfiles(self) -> None:
        baseline = parse_lockfile(f"pkg==1.0 --hash={HASH_A}\n")
        current = parse_lockfile(f"pkg==1.0 --hash={HASH_A} --hash={HASH_B}\n")
        report = detect_drift(baseline, current)
        self.assertEqual([change.kind for change in report.changes], ["hash_mismatch"])
        self.assertFalse(detect_drift(baseline, baseline).has_drift)

    def test_render_markdown(self) -> None:
        report = detect_drift(self.baseline, self.current)
        self.assertEqual(
            render_markdown(report),
            "# Lockfile drift report\n"
            "\n"
            "1 added, 1 removed, 1 upgraded, 1 downgraded, 1 hash mismatch\n"
            "\n"
            "| Package | Change | Old | New |\n"
            "| --- | --- | --- | --- |\n"
            "| alpha | upgraded | 2.0 | 2.1 |\n"
            "| beta | downgraded | 1.5 | 1.4 |\n"
            "| delta | added | - | 0.1 |\n"
            "| gamma | hash mismatch | 3.0 | 3.0.0 |\n"
            "| zeta | removed | 1.0 | - |\n",
        )
        self.assertEqual(render_markdown(detect_drift({}, {})), "# Lockfile drift report\n\nNo drift detected.\n")

    def test_render_json(self) -> None:
        report = detect_drift(self.baseline, self.current)
        rendered = render_json(report)
        self.assertEqual(rendered, render_json(detect_drift(dict(reversed(self.baseline.items())), self.current)))
        payload = json.loads(rendered)
        self.assertTrue(payload["drift"])
        self.assertEqual([change["name"] for change in payload["changes"]], ["alpha", "beta", "delta", "gamma", "zeta"])
        self.assertEqual(
            payload["changes"][3],
            {
                "name": "gamma",
                "change": "hash_mismatch",
                "old_version": "3.0",
                "new_version": "3.0.0",
                "old_hashes": [HASH_B],
                "new_hashes": [HASH_C],
            },
        )
        self.assertEqual(payload["changes"][2]["old_version"], None)


if __name__ == "__main__":
    unittest.main()
