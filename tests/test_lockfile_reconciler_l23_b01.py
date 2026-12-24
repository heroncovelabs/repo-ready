import json
import unittest

from repo_ready.lockfile_reconciler_l23_b01 import (
    DriftReport,
    LockfileError,
    Pin,
    PinChange,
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

HASH_A = "sha256:" + "a" * 16
HASH_B = "sha256:" + "b" * 16
HASH_C = "sha256:" + "c" * 16


def matches(spec: str, version: str) -> bool:
    return SpecifierSet.parse(spec).contains(Version.parse(version))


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
            "2!0.1",
        ]
        parsed = [Version.parse(text) for text in ordered]
        self.assertEqual(sorted(reversed(parsed)), parsed)

    def test_trailing_zeros_and_aliases_are_equal(self) -> None:
        self.assertEqual(Version.parse("1.0"), Version.parse("1.0.0"))
        self.assertEqual(Version.parse("1.0alpha1"), Version.parse("1.0a1"))
        self.assertEqual(Version.parse("1.0-2"), Version.parse("1.0.post2"))
        self.assertEqual(Version.parse("v1.0c1"), Version.parse("1.0rc1"))
        self.assertEqual(hash(Version.parse("1.0")), hash(Version.parse("1.0.0")))

    def test_str_is_normalised(self) -> None:
        self.assertEqual(str(Version.parse("1!2.0-ALPHA.3_post4-dev5+Ubuntu-1")), "1!2.0a3.post4.dev5+ubuntu.1")

    def test_invalid_version_rejected(self) -> None:
        for text in ("", "abc", "1.0.x", "1..0"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                Version.parse(text)


class TestSpecifiers(unittest.TestCase):
    def test_comparison_operators(self) -> None:
        cases = [
            ("==1.2", "1.2.0", True),
            ("==1.2", "1.2+build.5", True),
            ("==1.2+build.5", "1.2", False),
            ("!=1.2", "1.2", False),
            ("!=1.2", "1.3", True),
            (">=1.2", "1.2", True),
            (">=1.2", "1.1.9", False),
            ("<=1.2", "1.2", True),
            ("<=1.2", "1.2.1", False),
            (">1.2", "1.2.1", True),
            (">1.2", "1.2", False),
            (">1.2", "1.2.post1", False),
            (">1.2.post1", "1.2.post2", True),
            ("<1.2", "1.1.9", True),
            ("<1.2", "1.2rc1", False),
            ("<1.2rc2", "1.2rc1", True),
            (">=1.0,<2.0,!=1.5", "1.5", False),
            (">=1.0,<2.0,!=1.5", "1.6", True),
            ("", "0.0.1", True),
        ]
        for spec, version, expected in cases:
            with self.subTest(spec=spec, version=version):
                self.assertEqual(matches(spec, version), expected)

    def test_compatible_release_two_segments(self) -> None:
        self.assertTrue(matches("~=2.2", "2.2"))
        self.assertTrue(matches("~=2.2", "2.9.1"))
        self.assertFalse(matches("~=2.2", "3.0"))
        self.assertFalse(matches("~=2.2", "2.1"))

    def test_compatible_release_three_segments(self) -> None:
        self.assertTrue(matches("~=1.4.5", "1.4.5"))
        self.assertTrue(matches("~=1.4.5", "1.4.99"))
        self.assertTrue(matches("~=1.4.5", "1.4.5.post1"))
        self.assertFalse(matches("~=1.4.5", "1.5.0"))
        self.assertFalse(matches("~=1.4.5", "1.4.4"))

    def test_compatible_release_respects_epoch(self) -> None:
        self.assertFalse(matches("~=1.4", "1!1.5"))

    def test_compatible_release_needs_two_segments(self) -> None:
        with self.assertRaises(ValueError):
            Specifier.parse("~=1")

    def test_invalid_specifier_rejected(self) -> None:
        for text in ("=1.0", ">>1.0", "1.0", "==", "~=abc"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                Specifier.parse(text)

    def test_parse_requirement_normalises_name(self) -> None:
        requirement = parse_requirement("Foo_Bar.baz >= 1.0, <2")
        self.assertEqual(requirement.name, "foo-bar-baz")
        self.assertEqual(str(requirement), "foo-bar-baz>=1.0,<2")


class TestResolve(unittest.TestCase):
    def test_selects_highest_compatible_transitive_versions(self) -> None:
        index = {
            "app": {"1.0": ["lib~=1.2"], "2.0": ["lib>=2"]},
            "lib": {"1.1": [], "1.2": ["util"], "1.9": ["util<3"], "2.0": []},
            "util": {"2.5": [], "3.0": []},
        }
        solution = resolve(["app<2"], index)
        self.assertEqual(
            {name: str(version) for name, version in solution.items()},
            {"app": "1.0", "lib": "1.9", "util": "2.5"},
        )
        self.assertEqual(list(solution), sorted(solution))

    def test_diamond_conflict_backtracks_to_older_version(self) -> None:
        # app -> left, right; newest left needs shared>=2 but right needs shared<2,
        # so the resolver must back off to the older left release.
        index = {
            "app": {"1.0": ["left", "right"]},
            "left": {"1.0": ["shared<2"], "2.0": ["shared>=2"]},
            "right": {"1.0": ["shared~=1.1"]},
            "shared": {"1.0": [], "1.1": [], "1.4": [], "2.0": []},
        }
        solution = resolve(["app"], index)
        self.assertEqual(
            {name: str(version) for name, version in solution.items()},
            {"app": "1.0", "left": "1.0", "right": "1.0", "shared": "1.4"},
        )

    def test_backtracks_when_dependency_conflicts_with_existing_pin(self) -> None:
        index = {
            "a": {"1.0": [], "2.0": []},
            "b": {"1.0": ["a<2"], "2.0": ["a>=3"]},
        }
        solution = resolve(["a", "b"], index)
        self.assertEqual({name: str(version) for name, version in solution.items()}, {"a": "1.0", "b": "1.0"})

    def test_unsatisfiable_diamond_explains_conflict(self) -> None:
        index = {
            "app": {"1.0": ["left", "right"]},
            "left": {"1.0": ["shared>=2"]},
            "right": {"1.0": ["shared<2"]},
            "shared": {"1.0": [], "2.0": []},
        }
        with self.assertRaises(ResolutionError) as caught:
            resolve(["app"], index)
        (conflict,) = caught.exception.conflicts
        self.assertEqual(conflict.package, "shared")
        self.assertEqual(
            conflict.constraints,
            (("shared<2", "right==1.0"), ("shared>=2", "left==1.0")),
        )
        message = str(caught.exception)
        self.assertIn("cannot select shared: no version satisfies all constraints", message)
        self.assertIn("shared>=2 (required by left==1.0)", message)
        self.assertIn("[available: 1.0, 2.0]", message)

    def test_missing_package_is_explained(self) -> None:
        with self.assertRaises(ResolutionError) as caught:
            resolve(["ghost>=1"], {})
        self.assertIn("cannot select ghost: it is not in the package index", str(caught.exception))
        self.assertIn("ghost>=1 (required by <root>)", str(caught.exception))

    def test_prereleases_skipped_unless_allowed(self) -> None:
        index = {"pkg": {"1.0": [], "2.0b1": []}}
        self.assertEqual(str(resolve(["pkg"], index)["pkg"]), "1.0")
        self.assertEqual(str(resolve(["pkg"], index, allow_prereleases=True)["pkg"]), "2.0b1")

    def test_names_are_normalised(self) -> None:
        index = {"My_Pkg": {"1.0": ["Other.Lib"]}, "other-lib": {"0.3": []}}
        self.assertEqual(sorted(resolve(["my-pkg"], index)), ["my-pkg", "other-lib"])


class TestParseLockfile(unittest.TestCase):
    def test_parses_pins_hashes_markers_and_continuations(self) -> None:
        text = (
            "# generated\n"
            "--index-url https://example.invalid/simple\n"
            "\n"
            "Requests==2.31.0 \\\n"
            f"    --hash={HASH_A} \\\n"
            f"    --hash={HASH_B}\n"
            'urllib3==2.2.1 ; python_version >= "3.8"  # trailing comment\n'
        )
        pins = parse_lockfile(text)
        self.assertEqual(
            pins,
            {
                "requests": Pin("requests", "2.31.0", frozenset({HASH_A, HASH_B})),
                "urllib3": Pin("urllib3", "2.2.1"),
            },
        )

    def test_rejects_unpinned_requirement(self) -> None:
        with self.assertRaisesRegex(LockfileError, "line 2: expected an exact"):
            parse_lockfile("a==1.0\nb>=2.0\n")

    def test_rejects_duplicate_pin(self) -> None:
        with self.assertRaisesRegex(LockfileError, "duplicate pin for 'foo-bar'"):
            parse_lockfile("foo_bar==1.0\nFoo-Bar==1.1\n")

    def test_rejects_invalid_version(self) -> None:
        with self.assertRaisesRegex(LockfileError, "line 1: invalid PEP 440 version"):
            parse_lockfile("a==not.a.version\n")


class TestDetectDrift(unittest.TestCase):
    def test_classifies_every_kind(self) -> None:
        baseline = parse_lockfile(
            f"alpha==1.0\nbeta==2.0\ngamma==3.0\ndelta==1.0 --hash={HASH_A}\nzeta==1.0\n"
        )
        candidate = parse_lockfile(
            f"beta==2.1\ngamma==2.9\ndelta==1.0 --hash={HASH_B}\nepsilon==0.1\nzeta==1.0.0\n"
        )
        report = detect_drift(baseline, candidate)
        self.assertEqual(
            report.changes,
            (
                PinChange("alpha", "removed", old_version="1.0"),
                PinChange("beta", "upgraded", "2.0", "2.1"),
                PinChange("delta", "hash-mismatch", "1.0", "1.0"),
                PinChange("epsilon", "added", new_version="0.1"),
                PinChange("gamma", "downgraded", "3.0", "2.9"),
            ),
        )

    def test_hash_mismatch_requires_hashes_on_both_sides(self) -> None:
        baseline = {"pkg": Pin("pkg", "1.0", frozenset({HASH_A}))}
        self.assertFalse(detect_drift(baseline, {"pkg": Pin("pkg", "1.0")}).has_drift)
        same = {"pkg": Pin("pkg", "1.0", frozenset({HASH_A}))}
        self.assertFalse(detect_drift(baseline, same).has_drift)

    def test_hash_mismatch_when_sets_differ(self) -> None:
        baseline = {"pkg": Pin("pkg", "1.0", frozenset({HASH_A, HASH_B}))}
        candidate = {"pkg": Pin("pkg", "1.0", frozenset({HASH_A, HASH_C}))}
        report = detect_drift(baseline, candidate)
        self.assertEqual(report.changes, (PinChange("pkg", "hash-mismatch", "1.0", "1.0"),))

    def test_version_change_wins_over_hash_change(self) -> None:
        baseline = {"pkg": Pin("pkg", "1.0", frozenset({HASH_A}))}
        candidate = {"pkg": Pin("pkg", "1.1", frozenset({HASH_B}))}
        self.assertEqual(detect_drift(baseline, candidate).changes[0].kind, "upgraded")

    def test_report_sorts_changes_by_name(self) -> None:
        report = DriftReport((PinChange("zz", "added", new_version="1"), PinChange("aa", "removed", "1")))
        self.assertEqual([change.name for change in report.changes], ["aa", "zz"])


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = DriftReport(
            (
                PinChange("zlib", "added", new_version="1.3"),
                PinChange("attrs", "upgraded", "22.1", "23.2"),
                PinChange("idna", "hash-mismatch", "3.6", "3.6"),
            )
        )

    def test_markdown(self) -> None:
        self.assertEqual(
            render_markdown(self.report),
            "# Lockfile drift report\n"
            "\n"
            "added: 1, removed: 0, upgraded: 1, downgraded: 0, hash-mismatch: 1\n"
            "\n"
            "| Package | Change | Old | New |\n"
            "| --- | --- | --- | --- |\n"
            "| attrs | upgraded | 22.1 | 23.2 |\n"
            "| idna | hash-mismatch | 3.6 | 3.6 |\n"
            "| zlib | added | - | 1.3 |\n",
        )

    def test_markdown_without_drift(self) -> None:
        self.assertEqual(render_markdown(DriftReport()), "# Lockfile drift report\n\nNo drift detected.\n")

    def test_json(self) -> None:
        rendered = render_json(self.report)
        payload = json.loads(rendered)
        self.assertTrue(payload["has_drift"])
        self.assertEqual(
            payload["summary"],
            {"added": 1, "removed": 0, "upgraded": 1, "downgraded": 0, "hash-mismatch": 1},
        )
        self.assertEqual([change["name"] for change in payload["changes"]], ["attrs", "idna", "zlib"])
        self.assertEqual(
            payload["changes"][2],
            {"name": "zlib", "kind": "added", "old_version": None, "new_version": "1.3"},
        )
        self.assertTrue(rendered.endswith("}\n"))

    def test_rendering_is_deterministic(self) -> None:
        shuffled = DriftReport(tuple(reversed(self.report.changes)))
        self.assertEqual(render_json(shuffled), render_json(self.report))
        self.assertEqual(render_markdown(shuffled), render_markdown(self.report))


if __name__ == "__main__":
    unittest.main()
