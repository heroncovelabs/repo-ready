import json
import unittest

from repo_ready.lockfile_reconciler_l23_d01 import (
    DriftEntry,
    LockfileError,
    Pin,
    detect_drift,
    parse_lockfile,
    render_json,
    render_markdown,
)
from repo_ready.semver_solver_l23_d01 import (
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


def matches(spec: str, version: str) -> bool:
    return SpecifierSet.parse(spec).contains(Version.parse(version))


class TestVersion(unittest.TestCase):
    def test_parse_components(self) -> None:
        version = Version.parse("1!2.0rc3.post4.dev5+ubuntu.1")
        self.assertEqual(version.epoch, 1)
        self.assertEqual(version.release, (2, 0))
        self.assertEqual(version.pre, ("rc", 3))
        self.assertEqual(version.post, 4)
        self.assertEqual(version.dev, 5)
        self.assertEqual(version.local, ("ubuntu", 1))
        self.assertEqual(str(version), "1!2.0rc3.post4.dev5+ubuntu.1")

    def test_normalizes_alternate_spellings(self) -> None:
        self.assertEqual(str(Version.parse("v1.0-alpha.2")), "1.0a2")
        self.assertEqual(str(Version.parse("1.0-1")), "1.0.post1")
        self.assertEqual(str(Version.parse("1.0.rev")), "1.0.post0")
        self.assertEqual(str(Version.parse("1.0dev")), "1.0.dev0")

    def test_trailing_zeros_compare_equal(self) -> None:
        self.assertEqual(Version.parse("1.0"), Version.parse("1.0.0"))
        self.assertEqual(hash(Version.parse("1")), hash(Version.parse("1.0.0")))

    def test_pep440_ordering(self) -> None:
        ordered = [
            "1.0.dev1",
            "1.0a1",
            "1.0a2.dev1",
            "1.0a2",
            "1.0b1",
            "1.0rc1",
            "1.0",
            "1.0+abc",
            "1.0+1",
            "1.0.post1.dev1",
            "1.0.post1",
            "1.1",
            "1!0.1",
        ]
        parsed = [Version.parse(text) for text in ordered]
        self.assertEqual(sorted(reversed(parsed)), parsed)

    def test_invalid_version_rejected(self) -> None:
        for text in ("", "abc", "1.0-foo", "1..0"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                Version.parse(text)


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
            (">1.2", "1.2.1", True),
            (">1.2", "1.2", False),
            (">1.2", "1.2.post1", False),
            ("<1.2", "1.1", True),
            ("<1.2", "1.2", False),
            ("==1.2.*", "1.2.7", True),
            ("==1.2.*", "1.3", False),
            ("!=1.2.*", "1.2.7", False),
            (">=1.0,<2,!=1.5", "1.5", False),
            (">=1.0,<2,!=1.5", "1.9", True),
        ]
        for spec, version, expected in cases:
            with self.subTest(spec=spec, version=version):
                self.assertIs(matches(spec, version), expected)

    def test_compatible_release(self) -> None:
        cases = [
            ("~=1.4.2", "1.4.2", True),
            ("~=1.4.2", "1.4.9", True),
            ("~=1.4.2", "1.5.0", False),
            ("~=1.4.2", "1.4.1", False),
            ("~=1.4", "1.9", True),
            ("~=1.4", "2.0", False),
            ("~=1.4", "1.3", False),
            ("~=2.2.post3", "2.2.post4", True),
            ("~=2.2.post3", "2.3", True),
            ("~=2.2.post3", "3.0", False),
        ]
        for spec, version, expected in cases:
            with self.subTest(spec=spec, version=version):
                self.assertIs(matches(spec, version), expected)

    def test_compatible_release_needs_two_segments(self) -> None:
        with self.assertRaises(ValueError):
            Specifier.parse("~=1")

    def test_wildcard_only_with_equality(self) -> None:
        with self.assertRaises(ValueError):
            Specifier.parse(">=1.*")

    def test_prereleases_need_opt_in(self) -> None:
        self.assertFalse(matches(">=1.0", "2.0a1"))
        self.assertTrue(matches(">=2.0a1", "2.0b1"))
        self.assertTrue(
            SpecifierSet.parse(">=1.0").contains(Version.parse("2.0a1"), prereleases=True)
        )
        self.assertFalse(matches("<2.0", "2.0rc1"))

    def test_parse_requirement_normalizes_name(self) -> None:
        requirement = parse_requirement("Zope.Interface >=5 ; python_version>'3'")
        self.assertEqual(requirement.name, "zope-interface")
        self.assertEqual(str(requirement.specifier), ">=5")


class TestResolve(unittest.TestCase):
    def test_selects_highest_compatible_transitively(self) -> None:
        index = {
            "app": {"1.0": {"lib": ">=1.0"}, "2.0": {"lib": "~=2.1"}},
            "lib": {"1.0": {}, "2.1": {"core": "<3"}, "2.5": {"core": "<3"}, "3.0": {}},
            "core": {"1.0": {}, "2.9": {}, "3.0": {}},
        }
        self.assertEqual(
            resolve(["app"], index), {"app": "2.0", "core": "2.9", "lib": "2.5"}
        )

    def test_diamond_conflict_backtracks(self) -> None:
        # a 2.0 needs shared>=2 but b only accepts shared<2: the solver must
        # undo the choice of a==2.0 and fall back to a==1.0.
        index = {
            "a": {"1.0": {"shared": "<2"}, "2.0": {"shared": ">=2"}},
            "b": {"1.0": {"shared": "<2"}},
            "shared": {"1.0": {}, "1.5": {}, "2.0": {}},
        }
        self.assertEqual(
            resolve(["a", "b"], index), {"a": "1.0", "b": "1.0", "shared": "1.5"}
        )

    def test_backtracks_when_later_dependency_clashes_with_pin(self) -> None:
        index = {
            "a": {"1.0": {}, "2.0": {}},
            "b": {"1.0": {"a": "<2"}, "2.0": {"a": "<1"}},
        }
        self.assertEqual(resolve(["a", "b"], index), {"a": "1.0", "b": "1.0"})

    def test_unsatisfiable_diamond_explains_conflict(self) -> None:
        index = {
            "a": {"1.0": {"shared": ">=2"}},
            "b": {"1.0": {"shared": "<2"}},
            "shared": {"1.0": {}, "2.0": {}},
        }
        with self.assertRaises(ResolutionError) as caught:
            resolve(["a", "b"], index)
        self.assertEqual(
            caught.exception.conflicts,
            (
                "no version of shared satisfies >=2 required by a==1.0, "
                "<2 required by b==1.0; available: 1.0, 2.0",
            ),
        )
        self.assertIn("unable to resolve dependencies", str(caught.exception))

    def test_missing_package_explained(self) -> None:
        with self.assertRaises(ResolutionError) as caught:
            resolve(["ghost>=1"], {})
        self.assertEqual(
            caught.exception.conflicts,
            ("ghost is not in the package index (>=1 required by <root>)",),
        )

    def test_pinned_clash_explained(self) -> None:
        index = {"a": {"1.0": {}}, "b": {"1.0": {"a": ">=2"}}}
        with self.assertRaises(ResolutionError) as caught:
            resolve(["a", "b"], index)
        self.assertEqual(
            caught.exception.conflicts,
            (
                "b==1.0 requires a>=2 but a==1.0 was already selected "
                "(any version required by <root>)",
            ),
        )

    def test_names_normalized_and_original_labels_kept(self) -> None:
        index = {"My_Pkg": {"1.0.0": {}, "1.1": {}}}
        self.assertEqual(resolve(["my-pkg~=1.0"], index), {"my-pkg": "1.1"})


LOCK_TEXT = f"""\
# generated lock
--index-url https://example.invalid/simple
Requests[socks]==2.31.0 \\
    --hash={HASH_A} \\
    --hash={HASH_B}
idna==3.6 --hash={HASH_C}  # pinned
colorama==0.4.6 ; sys_platform == "win32"
"""


class TestParseLockfile(unittest.TestCase):
    def test_parses_pins_hashes_and_continuations(self) -> None:
        pins = parse_lockfile(LOCK_TEXT)
        self.assertEqual(list(pins), ["colorama", "idna", "requests"])
        self.assertEqual(pins["requests"], Pin("requests", "2.31.0", frozenset({HASH_A, HASH_B})))
        self.assertEqual(pins["idna"].hashes, frozenset({HASH_C}))
        self.assertEqual(pins["colorama"], Pin("colorama", "0.4.6"))

    def test_rejects_unpinned_requirement(self) -> None:
        with self.assertRaisesRegex(LockfileError, "line 2"):
            parse_lockfile("a==1.0\nb>=2\n")

    def test_rejects_duplicate_pin(self) -> None:
        with self.assertRaisesRegex(LockfileError, "duplicate pin for foo-bar"):
            parse_lockfile("foo_bar==1.0\nFoo.Bar==1.0\n")

    def test_rejects_invalid_version(self) -> None:
        with self.assertRaisesRegex(LockfileError, "line 1"):
            parse_lockfile("a==not-a-version\n")


class TestDetectDrift(unittest.TestCase):
    def setUp(self) -> None:
        self.baseline = parse_lockfile(
            f"zeta==1.0\nalpha==2.0 --hash={HASH_A}\nbeta==1.5\n"
            f"gamma==3.0 --hash={HASH_A}\ndelta==1.0\nsame==1.0 --hash={HASH_B}\n"
        )
        self.current = parse_lockfile(
            f"alpha==2.0.0 --hash={HASH_B}\nbeta==1.10\ngamma==2.9 --hash={HASH_A}\n"
            f"epsilon==0.1\nsame==1.0 --hash={HASH_B}\ndelta==1.0\n"
        )

    def test_classifies_every_kind_sorted_by_name(self) -> None:
        drift = detect_drift(self.baseline, self.current)
        self.assertEqual(
            [(entry.name, entry.kind) for entry in drift],
            [
                ("alpha", "hash-mismatch"),
                ("beta", "upgraded"),
                ("epsilon", "added"),
                ("gamma", "downgraded"),
                ("zeta", "removed"),
            ],
        )

    def test_hash_mismatch_detection(self) -> None:
        baseline = {"pkg": Pin("pkg", "1.0", frozenset({HASH_A}))}
        self.assertEqual(detect_drift(baseline, dict(baseline)), [])
        for hashes in (frozenset({HASH_B}), frozenset({HASH_A, HASH_B}), frozenset()):
            with self.subTest(hashes=hashes):
                current = {"pkg": Pin("pkg", "1.0.0", hashes)}
                (entry,) = detect_drift(baseline, current)
                self.assertEqual(entry.kind, "hash-mismatch")
                self.assertEqual(entry.new.hashes, hashes)

    def test_version_change_takes_precedence_over_hashes(self) -> None:
        baseline = {"pkg": Pin("pkg", "1.0", frozenset({HASH_A}))}
        current = {"pkg": Pin("pkg", "1.1", frozenset({HASH_B}))}
        self.assertEqual(detect_drift(baseline, current)[0].kind, "upgraded")

    def test_no_drift(self) -> None:
        self.assertEqual(detect_drift(self.baseline, self.baseline), [])


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.entries = [
            DriftEntry("zeta", "removed", Pin("zeta", "1.0"), None),
            DriftEntry("alpha", "added", None, Pin("alpha", "2.0", frozenset({HASH_B, HASH_A}))),
            DriftEntry("mid", "hash-mismatch", Pin("mid", "1.0", frozenset({HASH_A})),
                       Pin("mid", "1.0", frozenset({HASH_C}))),
        ]

    def test_markdown_report(self) -> None:
        self.assertEqual(
            render_markdown(self.entries),
            "# Lockfile drift report\n"
            "\n"
            "added: 1, removed: 1, upgraded: 0, downgraded: 0, hash-mismatch: 1\n"
            "\n"
            "| Package | Change | Locked | Current |\n"
            "| --- | --- | --- | --- |\n"
            "| alpha | added | - | 2.0 |\n"
            "| mid | hash-mismatch | 1.0 | 1.0 |\n"
            "| zeta | removed | 1.0 | - |\n",
        )

    def test_markdown_without_drift(self) -> None:
        self.assertEqual(
            render_markdown([]), "# Lockfile drift report\n\nNo drift detected.\n"
        )

    def test_json_report(self) -> None:
        report = json.loads(render_json(self.entries))
        self.assertEqual([item["name"] for item in report["drift"]], ["alpha", "mid", "zeta"])
        self.assertEqual(
            report["drift"][0],
            {
                "kind": "added",
                "name": "alpha",
                "new_hashes": [HASH_A, HASH_B],
                "new_version": "2.0",
                "old_hashes": [],
                "old_version": None,
            },
        )
        self.assertEqual(
            report["summary"],
            {"added": 1, "downgraded": 0, "hash-mismatch": 1, "removed": 1, "upgraded": 0},
        )

    def test_rendering_is_order_independent(self) -> None:
        shuffled = list(reversed(self.entries))
        self.assertEqual(render_json(shuffled), render_json(self.entries))
        self.assertEqual(render_markdown(shuffled), render_markdown(self.entries))
        self.assertTrue(render_json(self.entries).endswith("}\n"))


if __name__ == "__main__":
    unittest.main()
