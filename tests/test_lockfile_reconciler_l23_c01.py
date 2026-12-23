import json
import unittest

from repo_ready.lockfile_reconciler_l23_c01 import (
    ADDED,
    DOWNGRADED,
    HASH_MISMATCH,
    REMOVED,
    UPGRADED,
    detect_drift,
    parse_lockfile,
    reconcile,
    render_json,
    render_markdown,
)
from repo_ready.semver_solver_l23_c01 import (
    ResolutionError,
    Specifier,
    SpecifierSet,
    Version,
    resolve,
)

HASH_A = "sha256:" + "a" * 64
HASH_B = "sha256:" + "b" * 64
HASH_C = "sha256:" + "c" * 64


def allowed(spec: str, version: str, **kwargs) -> bool:
    return SpecifierSet.parse(spec).contains(Version.parse(version), **kwargs)


class TestVersion(unittest.TestCase):
    def test_parse_and_normalize(self) -> None:
        self.assertEqual(str(Version.parse("v1.0-ALPHA.2")), "1.0a2")
        self.assertEqual(str(Version.parse("2!1.0.post3.dev4+Ubuntu-1")), "2!1.0.post3.dev4+ubuntu.1")
        self.assertEqual(str(Version.parse("1.0-1")), "1.0.post1")
        self.assertEqual(str(Version.parse("1.0c1")), "1.0rc1")

    def test_invalid_version_raises(self) -> None:
        for text in ("", "abc", "1.0-foo", "1..0"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                Version.parse(text)

    def test_ordering(self) -> None:
        ordered = [
            "1.0.dev0", "1.0a1", "1.0a2.dev1", "1.0a2", "1.0b1", "1.0rc1", "1.0",
            "1.0+local", "1.0.post1.dev0", "1.0.post1", "1.1", "1!0.1",
        ]
        versions = [Version.parse(text) for text in ordered]
        self.assertEqual(sorted(reversed(versions)), versions)

    def test_trailing_zeros_are_equal(self) -> None:
        self.assertEqual(Version.parse("1.0"), Version.parse("1.0.0"))
        self.assertEqual(hash(Version.parse("1.0")), hash(Version.parse("1")))


class TestSpecifiers(unittest.TestCase):
    def test_comparison_operators(self) -> None:
        cases = [
            ("==1.2", "1.2.0", True), ("==1.2", "1.2.1", False), ("==1.2", "1.2+abc", True),
            ("==1.2+abc", "1.2", False), ("==1.*", "1.9", True), ("==1.*", "2.0", False),
            ("!=1.3", "1.3", False), ("!=1.3", "1.4", True), ("!=1.*", "1.5", False),
            (">=1.2", "1.2", True), (">=1.2", "1.1", False),
            ("<=1.2", "1.2", True), ("<=1.2", "1.3", False),
            (">1.2", "1.2", False), (">1.2", "1.2.1", True), (">1.2", "1.2.post1", False),
            (">1.2.post1", "1.2.post2", True), (">1.2", "1.2+local", False),
            ("<2.0", "1.9", True), ("<2.0", "2.0", False),
        ]
        for spec, version, expected in cases:
            with self.subTest(spec=spec, version=version):
                self.assertIs(allowed(spec, version), expected)

    def test_compatible_release(self) -> None:
        cases = [
            ("~=2.2", "2.2", True), ("~=2.2", "2.9", True), ("~=2.2", "3.0", False), ("~=2.2", "2.1", False),
            ("~=1.4.5", "1.4.5", True), ("~=1.4.5", "1.4.9", True), ("~=1.4.5", "1.5.0", False),
            ("~=1.4.5", "1.4.4", False), ("~=2.2.post3", "2.2.post4", True), ("~=2.2.post3", "2.2", False),
            ("~=1!2.0", "1!2.5", True), ("~=1!2.0", "2.5", False),
        ]
        for spec, version, expected in cases:
            with self.subTest(spec=spec, version=version):
                self.assertIs(allowed(spec, version), expected)

    def test_compatible_release_needs_two_segments(self) -> None:
        with self.assertRaises(ValueError):
            Specifier.parse("~=1")

    def test_invalid_specifiers(self) -> None:
        for text in ("=>1.0", ">=1.*", "~=1.0+local", "1.0", "==1.0a1.*"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                SpecifierSet.parse(text)

    def test_prerelease_policy(self) -> None:
        self.assertFalse(allowed(">=1.0", "2.0b1"))
        self.assertTrue(allowed(">=1.0", "2.0b1", prereleases=True))
        self.assertTrue(allowed(">=2.0b1", "2.0b2"))
        self.assertFalse(allowed("<2.0", "2.0rc1", prereleases=True))
        self.assertFalse(allowed("<2.0rc2", "2.0rc1"))
        self.assertTrue(allowed("<2.0rc2", "2.0rc1", prereleases=True))

    def test_combined_set_is_canonical(self) -> None:
        spec = SpecifierSet.parse(" <2 , >=1.0,!=1.3 ")
        self.assertEqual(str(spec), "!=1.3,<2,>=1.0")
        self.assertTrue(spec.contains(Version.parse("1.4")))
        self.assertFalse(spec.contains(Version.parse("1.3")))


class TestResolve(unittest.TestCase):
    def test_selects_highest_compatible_transitively(self) -> None:
        index = {
            "app": {"1.0": ["Lib_Core>=1.1", "util~=2.0"]},
            "lib-core": {"1.0": [], "1.1": ["util>=2.1"], "1.2": ["util>=2.1"]},
            "util": {"2.0": [], "2.1": [], "2.5": [], "3.0": []},
        }
        result = resolve(["app"], index)
        self.assertEqual({name: str(version) for name, version in result.items()},
                         {"app": "1.0", "lib-core": "1.2", "util": "2.5"})
        self.assertEqual(list(result), ["app", "lib-core", "util"])

    def test_diamond_conflict_backtracks_to_older_version(self) -> None:
        index = {
            "a": {"1.0": ["c==1.0"], "2.0": ["c==2.0"]},
            "b": {"1.0": ["c<2"]},
            "c": {"1.0": [], "2.0": []},
        }
        result = resolve(["a", "b"], index)
        self.assertEqual({name: str(version) for name, version in result.items()},
                         {"a": "1.0", "b": "1.0", "c": "1.0"})

    def test_backtracks_when_dependency_conflicts_with_existing_pin(self) -> None:
        index = {
            "a": {"1.0": [], "2.0": []},
            "b": {"1.0": ["a<2"], "2.0": ["a>=3"]},
        }
        result = resolve(["a", "b"], index)
        self.assertEqual({name: str(version) for name, version in result.items()}, {"a": "1.0", "b": "1.0"})

    def test_unsatisfiable_diamond_explains_conflict(self) -> None:
        index = {
            "a": {"1.0": ["c>=2"]},
            "b": {"1.0": ["c<2"]},
            "c": {"1.0": [], "2.0": []},
        }
        with self.assertRaises(ResolutionError) as caught:
            resolve(["a", "b"], index)
        self.assertEqual(
            caught.exception.conflicts,
            ["no version of c satisfies c<2 (required by b==1.0), c>=2 (required by a==1.0)"],
        )
        self.assertIn("unable to resolve dependencies", str(caught.exception))

    def test_missing_package_is_explained(self) -> None:
        with self.assertRaises(ResolutionError) as caught:
            resolve(["a"], {"a": {"1.0": ["ghost>=1"]}})
        self.assertEqual(
            caught.exception.conflicts,
            ["package ghost is not in the index; needed for ghost>=1 (required by a==1.0)"],
        )

    def test_prereleases_only_when_allowed(self) -> None:
        index = {"a": {"1.0": [], "2.0b1": []}}
        self.assertEqual(str(resolve(["a"], index)["a"]), "1.0")
        self.assertEqual(str(resolve(["a"], index, allow_prereleases=True)["a"]), "2.0b1")

    def test_step_limit(self) -> None:
        index = {"a": {"1.0": ["b>=5"], "2.0": ["b>=5"]}, "b": {"1.0": []}}
        with self.assertRaises(ResolutionError) as caught:
            resolve(["a"], index, max_steps=1)
        self.assertEqual(caught.exception.conflicts, ["gave up after 1 resolution steps"])

    def test_duplicate_index_versions_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve(["a"], {"a": {"1.0": [], "1.0.0": []}})


LOCKED = f"""\
# baseline lock
--index-url https://pypi.org/simple
alpha==1.0 \\
    --hash={HASH_A}
beta==2.0 --hash={HASH_A}
gamma==3.0 --hash={HASH_A} --hash={HASH_B}
delta==1.0.0  # trailing comment
epsilon==4.0
"""

CURRENT = f"""\
Alpha==1.0 --hash={HASH_B}
beta==2.1 --hash={HASH_B}
gamma==3.0 --hash={HASH_B} --hash={HASH_A}
delta==1.0
epsilon==3.9
zeta[extra]==0.1 ; python_version >= "3.11"
"""


class TestParseLockfile(unittest.TestCase):
    def test_parses_pins_hashes_and_continuations(self) -> None:
        pins = parse_lockfile(LOCKED)
        self.assertEqual(list(pins), ["alpha", "beta", "delta", "epsilon", "gamma"])
        self.assertEqual(pins["alpha"].hashes, frozenset({HASH_A}))
        self.assertEqual(pins["alpha"].line, 3)
        self.assertEqual(pins["gamma"].hashes, frozenset({HASH_A, HASH_B}))
        self.assertEqual(str(pins["delta"].version), "1.0.0")
        self.assertEqual(pins["epsilon"].hashes, frozenset())

    def test_markers_extras_and_name_normalization(self) -> None:
        pins = parse_lockfile(CURRENT)
        self.assertIn("alpha", pins)
        self.assertEqual(str(pins["zeta"].version), "0.1")

    def test_rejects_invalid_lines(self) -> None:
        cases = {
            "pkg>=1.0\n": "line 1: expected an exact '==' pin",
            "a==1.0\na==1.1\n": "line 2: duplicate pin for a (first on line 1)",
            "pkg==1.0 --hash=nothex\n": "line 1: malformed hash",
            "pkg==1.0 --no-binary\n": "line 1: unsupported option",
            "pkg==not.a.version\n": "line 1: invalid version",
        }
        for text, message in cases.items():
            with self.subTest(text=text), self.assertRaises(ValueError) as caught:
                parse_lockfile(text)
            self.assertIn(message, str(caught.exception))


class TestDrift(unittest.TestCase):
    def test_classifies_every_kind_sorted_by_name(self) -> None:
        entries = reconcile(LOCKED, CURRENT)
        self.assertEqual(
            [(entry.name, entry.kind) for entry in entries],
            [("alpha", HASH_MISMATCH), ("beta", UPGRADED), ("epsilon", DOWNGRADED), ("zeta", ADDED)],
        )

    def test_removed(self) -> None:
        entries = reconcile("a==1.0\nb==1.0\n", "b==1.0\n")
        self.assertEqual([(entry.name, entry.kind) for entry in entries], [("a", REMOVED)])

    def test_hash_mismatch_detection(self) -> None:
        locked = parse_lockfile(f"pkg==1.0 --hash={HASH_A} --hash={HASH_B}\n")
        cases = {
            f"pkg==1.0 --hash={HASH_B} --hash={HASH_A}\n": [],
            f"pkg==1.0 --hash={HASH_A}\n": [("pkg", HASH_MISMATCH)],
            f"pkg==1.0 --hash={HASH_C}\n": [("pkg", HASH_MISMATCH)],
            f"pkg==1.0 --hash={HASH_A.upper().replace('SHA256', 'sha256')} --hash={HASH_B}\n": [],
            "pkg==1.0\n": [],
            f"pkg==1.1 --hash={HASH_C}\n": [("pkg", UPGRADED)],
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                entries = detect_drift(locked, parse_lockfile(text))
                self.assertEqual([(entry.name, entry.kind) for entry in entries], expected)

    def test_no_drift(self) -> None:
        self.assertEqual(reconcile(LOCKED, LOCKED), [])


class TestReports(unittest.TestCase):
    def test_markdown_report(self) -> None:
        report = render_markdown(reconcile(LOCKED, CURRENT))
        self.assertEqual(
            report,
            "# Lockfile drift report\n"
            "\n"
            "Summary: 1 added, 0 removed, 1 upgraded, 1 downgraded, 1 hash-mismatch\n"
            "\n"
            "| Package | Change | Locked | Current |\n"
            "| --- | --- | --- | --- |\n"
            "| alpha | hash-mismatch | 1.0 | 1.0 |\n"
            "| beta | upgraded | 2.0 | 2.1 |\n"
            "| epsilon | downgraded | 4.0 | 3.9 |\n"
            "| zeta | added | - | 0.1 |\n",
        )

    def test_markdown_without_drift(self) -> None:
        self.assertTrue(render_markdown([]).endswith("No drift detected.\n"))

    def test_json_report(self) -> None:
        entries = reconcile(LOCKED, CURRENT)
        data = json.loads(render_json(entries))
        self.assertEqual(
            data["summary"],
            {ADDED: 1, REMOVED: 0, UPGRADED: 1, DOWNGRADED: 1, HASH_MISMATCH: 1},
        )
        self.assertEqual([entry["name"] for entry in data["entries"]], ["alpha", "beta", "epsilon", "zeta"])
        self.assertEqual(
            data["entries"][0],
            {
                "name": "alpha",
                "kind": HASH_MISMATCH,
                "locked_version": "1.0",
                "current_version": "1.0",
                "locked_hashes": [HASH_A],
                "current_hashes": [HASH_B],
            },
        )
        self.assertIsNone(data["entries"][3]["locked_version"])

    def test_reports_are_deterministic_regardless_of_input_order(self) -> None:
        entries = reconcile(LOCKED, CURRENT)
        self.assertEqual(render_json(entries), render_json(list(reversed(entries))))
        self.assertEqual(render_markdown(entries), render_markdown(list(reversed(entries))))
        self.assertTrue(render_json(entries).endswith("}\n"))


if __name__ == "__main__":
    unittest.main()
