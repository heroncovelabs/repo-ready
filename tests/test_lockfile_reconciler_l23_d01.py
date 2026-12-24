import json
import unittest

from repo_ready.lockfile_reconciler_l23_d01 import (
    DriftReport,
    LockfileParseError,
    Pin,
    PinChange,
    detect_drift,
    parse_lockfile,
    render_json,
    render_markdown,
)
from repo_ready.semver_solver_l23_d01 import (
    ROOT,
    InvalidSpecifier,
    InvalidVersion,
    ResolutionError,
    SpecifierSet,
    canonicalize_name,
    parse_version,
    resolve,
)

HASH_A = "sha256:" + "a" * 64
HASH_B = "sha256:" + "b" * 64
HASH_C = "sha256:" + "c" * 64


def ok(spec: str, version: str, prereleases: bool = False) -> bool:
    return SpecifierSet.parse(spec).contains(version, prereleases=prereleases)


def versions(result: dict) -> dict[str, str]:
    return {name: str(version) for name, version in result.items()}


class TestVersionParsing(unittest.TestCase):
    def test_normalises_alternate_spellings(self) -> None:
        cases = {
            "1.0": "1.0",
            "v1.2.3": "1.2.3",
            "1!2.0": "1!2.0",
            "1.0alpha1": "1.0a1",
            "1.0-beta.2": "1.0b2",
            "1.0c3": "1.0rc3",
            "1.0-1": "1.0.post1",
            "1.0rev2": "1.0.post2",
            "1.0.dev": "1.0.dev0",
            "1.0+Ubuntu-1": "1.0+ubuntu.1",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(str(parse_version(raw)), expected)

    def test_rejects_invalid_versions(self) -> None:
        for raw in ("", "abc", "1.0-", "1..0", "1.0+"):
            with self.subTest(raw=raw), self.assertRaises(InvalidVersion):
                parse_version(raw)

    def test_pep440_ordering(self) -> None:
        ordered = [
            "1.0.dev1",
            "1.0a1.dev1",
            "1.0a1",
            "1.0a2",
            "1.0b1",
            "1.0rc1",
            "1.0",
            "1.0+abc",
            "1.0+5",
            "1.0.post1.dev1",
            "1.0.post1",
            "1.1",
            "1.10",
            "1!0.1",
        ]
        parsed = [parse_version(text) for text in ordered]
        self.assertEqual(sorted(reversed(parsed)), parsed)

    def test_trailing_zeros_are_equal(self) -> None:
        self.assertEqual(parse_version("1.0"), parse_version("1.0.0"))
        self.assertEqual(hash(parse_version("1")), hash(parse_version("1.0.0")))


class TestSpecifiers(unittest.TestCase):
    def test_comparison_operators(self) -> None:
        cases = [
            ("==1.0", "1.0.0", True),
            ("==1.0", "1.0.1", False),
            ("!=1.0", "1.0", False),
            ("!=1.0", "1.1", True),
            (">=1.0", "1.0", True),
            (">=1.0", "0.9", False),
            ("<=1.0", "1.0", True),
            ("<=1.0", "1.0.1", False),
            (">1.0", "1.0", False),
            (">1.0", "1.0.1", True),
            ("<2.0", "1.9", True),
            ("<2.0", "2.0", False),
            (">=1.0, <2.0", "1.5", True),
            (">=1.0, <2.0", "2.0", False),
            ("", "3.0", True),
        ]
        for spec, version, expected in cases:
            with self.subTest(spec=spec, version=version):
                self.assertEqual(ok(spec, version), expected)

    def test_compatible_release(self) -> None:
        cases = [
            ("~=1.4", "1.4", True),
            ("~=1.4", "1.9.3", True),
            ("~=1.4", "1.3", False),
            ("~=1.4", "2.0", False),
            ("~=1.4.5", "1.4.5", True),
            ("~=1.4.5", "1.4.9", True),
            ("~=1.4.5", "1.4.4", False),
            ("~=1.4.5", "1.5.0", False),
            ("~=2.2.post3", "2.2.post3", True),
            ("~=2.2.post3", "2.3", True),
            ("~=2.2.post3", "2.2", False),
            ("~=1!1.4", "1!1.5", True),
            ("~=1!1.4", "1.5", False),
        ]
        for spec, version, expected in cases:
            with self.subTest(spec=spec, version=version):
                self.assertEqual(ok(spec, version), expected)

    def test_compatible_release_needs_two_segments(self) -> None:
        with self.assertRaises(InvalidSpecifier):
            SpecifierSet.parse("~=1")

    def test_wildcards(self) -> None:
        self.assertTrue(ok("==1.4.*", "1.4.7"))
        self.assertTrue(ok("==1.4.*", "1.4"))
        self.assertFalse(ok("==1.4.*", "1.5"))
        self.assertFalse(ok("!=1.4.*", "1.4.2"))
        self.assertTrue(ok("!=1.4.*", "1.5"))
        with self.assertRaises(InvalidSpecifier):
            SpecifierSet.parse(">=1.4.*")

    def test_local_versions(self) -> None:
        self.assertTrue(ok("==1.0", "1.0+local"))
        self.assertFalse(ok("==1.0+a", "1.0+b"))
        self.assertTrue(ok("<=1.0", "1.0+local"))
        self.assertFalse(ok(">1.0", "1.0+local"))

    def test_exclusive_bounds_skip_post_and_pre_releases_of_bound(self) -> None:
        self.assertFalse(ok(">1.0", "1.0.post1"))
        self.assertTrue(ok(">1.0.post1", "1.0.post2"))
        self.assertFalse(ok("<2.0", "2.0rc1", prereleases=True))
        self.assertTrue(ok("<2.0rc2", "2.0rc1"))

    def test_prereleases_need_opt_in(self) -> None:
        self.assertFalse(ok(">=1.0", "2.0b1"))
        self.assertTrue(ok(">=1.0", "2.0b1", prereleases=True))
        self.assertTrue(ok(">=2.0a1", "2.0b1"))

    def test_invalid_specifiers(self) -> None:
        for text in ("=>1.0", "1.0", ">=", ">=1.0+local", "==1.0a1.*"):
            with self.subTest(text=text), self.assertRaises(InvalidSpecifier):
                SpecifierSet.parse(text)

    def test_str_round_trip(self) -> None:
        self.assertEqual(str(SpecifierSet.parse(" >= 1.0 , ~=1.2 ,!=1.3.* ")), ">=1.0,~=1.2,!=1.3.*")


class TestResolve(unittest.TestCase):
    def test_picks_highest_compatible_versions_transitively(self) -> None:
        index = {
            "app": {"1.0": {"Lib_Core": "~=2.1"}, "2.0": {"lib-core": ">=3"}},
            "lib-core": {"2.1": {"util": ">=1"}, "2.5": {"util": "<2"}, "3.0": {}},
            "util": {"0.9": {}, "1.5": {}, "2.0": {}},
        }
        result = resolve({"app": "<2"}, index)
        self.assertEqual(versions(result), {"app": "1.0", "lib-core": "2.5", "util": "1.5"})
        self.assertEqual(list(result), ["app", "lib-core", "util"])

    def test_skips_prereleases_unless_allowed(self) -> None:
        index = {"pkg": {"1.0": {}, "2.0b1": {}}}
        self.assertEqual(versions(resolve({"pkg": ""}, index)), {"pkg": "1.0"})
        self.assertEqual(versions(resolve({"pkg": ""}, index, prereleases=True)), {"pkg": "2.0b1"})

    def test_diamond_conflict_backtracks_to_older_version(self) -> None:
        # a and b both depend on c; b's newest release wants an old c that
        # a's newest release forbids, so the solver must fall back to b 1.0.
        index = {
            "a": {"1.0": {"c": "<2"}, "2.0": {"c": ">=2"}},
            "b": {"1.0": {"c": ">=1"}, "2.0": {"c": "<2"}},
            "c": {"1.0": {}, "1.5": {}, "2.0": {}},
        }
        self.assertEqual(versions(resolve({"a": "", "b": ""}, index)), {"a": "2.0", "b": "1.0", "c": "2.0"})

    def test_backtracks_when_dependency_contradicts_existing_pin(self) -> None:
        # "a" is pinned before "z" is visited; z 2.0 then rejects that pin.
        index = {
            "a": {"1.0": {}, "2.0": {}},
            "root-pkg": {"1.0": {"a": "", "z": ""}},
            "z": {"1.0": {"a": "<3"}, "2.0": {"b-lib": ">=1"}},
            "b-lib": {"1.0": {"a": "<2"}},
        }
        result = resolve({"root-pkg": ""}, index)
        self.assertEqual(versions(result), {"a": "2.0", "root-pkg": "1.0", "z": "1.0"})

    def test_unsatisfiable_diamond_explains_conflict(self) -> None:
        index = {
            "a": {"1.0": {"c": ">=2"}},
            "b": {"1.0": {"c": "<2"}},
            "c": {"1.0": {}, "2.0": {}},
        }
        with self.assertRaises(ResolutionError) as caught:
            resolve({"a": "", "b": ""}, index)
        conflict = caught.exception.conflicts[0]
        self.assertEqual(conflict.package, "c")
        self.assertEqual(conflict.constraints, (("a 1.0", ">=2"), ("b 1.0", "<2")))
        self.assertEqual(conflict.available, ("2.0", "1.0"))
        self.assertEqual(
            str(caught.exception),
            "dependency resolution failed:\n"
            "  - no version of c satisfies all constraints: a 1.0 requires c>=2, "
            "b 1.0 requires c<2; available: 2.0, 1.0",
        )

    def test_explains_contradicted_pin(self) -> None:
        index = {
            "a": {"1.0": {}},
            "z": {"1.0": {"a": ">=2"}},
        }
        with self.assertRaises(ResolutionError) as caught:
            resolve({"a": "", "z": ""}, index)
        self.assertIn(
            f"a 1.0 was selected but {ROOT} requires a (any), z 1.0 requires a>=2",
            str(caught.exception),
        )

    def test_missing_package_and_root_constraint(self) -> None:
        with self.assertRaises(ResolutionError) as caught:
            resolve({"ghost": ">=1"}, {})
        self.assertIn("ghost is not in the package index", str(caught.exception))
        with self.assertRaises(ResolutionError) as caught:
            resolve({"pkg": "~=3.1"}, {"pkg": {"3.0": {}, "4.0": {}}})
        self.assertIn(f"{ROOT} requires pkg~=3.1; available: 4.0, 3.0", str(caught.exception))

    def test_is_deterministic(self) -> None:
        index = {
            "a": {"1.0": {"c": "<2"}, "2.0": {"c": ">=2"}},
            "b": {"1.0": {"c": ">=1"}, "2.0": {"c": "<2"}},
            "c": {"1.0": {}, "1.5": {}, "2.0": {}},
        }
        reordered = {name: dict(reversed(list(vs.items()))) for name, vs in reversed(list(index.items()))}
        self.assertEqual(resolve({"b": "", "a": ""}, reordered), resolve({"a": "", "b": ""}, index))

    def test_canonicalize_name(self) -> None:
        self.assertEqual(canonicalize_name("Foo__Bar.baz"), "foo-bar-baz")


LOCKED = f"""\
# generated lockfile
--index-url https://pypi.org/simple
Requests[security]==2.31.0 \\
    --hash={HASH_A} \\
    --hash={HASH_B}
idna==3.6 --hash={HASH_A}  # inline comment
urllib3==2.0.7 ; python_version >= "3.8"
six==1.16.0
certifi==2024.2.2 --hash={HASH_A}
"""

CURRENT = f"""\
requests==2.32.0 --hash={HASH_C}
idna==3.6 --hash={HASH_C}
urllib3==1.26.18
certifi==2024.2.2.0 --hash={HASH_A}
zipp==3.17.0
"""


class TestParseLockfile(unittest.TestCase):
    def test_parses_pins_hashes_and_continuations(self) -> None:
        pins = parse_lockfile(LOCKED)
        self.assertEqual(list(pins), ["certifi", "idna", "requests", "six", "urllib3"])
        self.assertEqual(pins["requests"], Pin("requests", "2.31.0", (HASH_A, HASH_B)))
        self.assertEqual(pins["idna"].hashes, (HASH_A,))
        self.assertEqual(pins["urllib3"], Pin("urllib3", "2.0.7"))

    def test_rejects_unpinned_requirements(self) -> None:
        for text in ("requests>=2\n", "requests\n", "requests==2.0 garbage\n"):
            with self.subTest(text=text), self.assertRaises(LockfileParseError):
                parse_lockfile(text)

    def test_rejects_duplicate_pins(self) -> None:
        with self.assertRaisesRegex(LockfileParseError, "line 2: duplicate pin"):
            parse_lockfile("Foo_Bar==1.0\nfoo-bar==1.0\n")


class TestDetectDrift(unittest.TestCase):
    def setUp(self) -> None:
        self.report = detect_drift(parse_lockfile(LOCKED), parse_lockfile(CURRENT))

    def test_classifies_changes_sorted_by_name(self) -> None:
        summary = [(c.name, c.kind, c.locked_version, c.current_version) for c in self.report.changes]
        self.assertEqual(
            summary,
            [
                ("idna", "hash-mismatch", "3.6", "3.6"),
                ("requests", "upgraded", "2.31.0", "2.32.0"),
                ("six", "removed", "1.16.0", None),
                ("urllib3", "downgraded", "2.0.7", "1.26.18"),
                ("zipp", "added", None, "3.17.0"),
            ],
        )

    def test_hash_mismatch_records_both_hash_sets(self) -> None:
        idna = self.report.changes[0]
        self.assertEqual(idna, PinChange("idna", "hash-mismatch", "3.6", "3.6", (HASH_A,), (HASH_C,)))

    def test_hash_order_and_version_spelling_are_not_drift(self) -> None:
        locked = {"pkg": Pin("pkg", "1.0", (HASH_A, HASH_B))}
        current = {"PKG": Pin("PKG", "1.0.0", (HASH_B, HASH_A))}
        self.assertFalse(detect_drift(locked, current).has_drift)

    def test_counts(self) -> None:
        self.assertEqual(
            self.report.counts(),
            {"added": 1, "removed": 1, "upgraded": 1, "downgraded": 1, "hash-mismatch": 1},
        )


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = detect_drift(parse_lockfile(LOCKED), parse_lockfile(CURRENT))

    def test_markdown_report(self) -> None:
        self.assertEqual(
            render_markdown(self.report),
            "# Lockfile drift report\n"
            "\n"
            "5 change(s): 1 added, 1 removed, 1 upgraded, 1 downgraded, 1 hash-mismatch.\n"
            "\n"
            "| Package | Change | Locked | Current |\n"
            "| --- | --- | --- | --- |\n"
            "| idna | hash-mismatch | 3.6 | 3.6 |\n"
            "| requests | upgraded | 2.31.0 | 2.32.0 |\n"
            "| six | removed | 1.16.0 | - |\n"
            "| urllib3 | downgraded | 2.0.7 | 1.26.18 |\n"
            "| zipp | added | - | 3.17.0 |\n",
        )

    def test_markdown_without_drift(self) -> None:
        self.assertEqual(render_markdown(DriftReport()), "# Lockfile drift report\n\nNo drift detected.\n")

    def test_json_report(self) -> None:
        rendered = render_json(self.report)
        payload = json.loads(rendered)
        self.assertEqual([c["name"] for c in payload["changes"]], ["idna", "requests", "six", "urllib3", "zipp"])
        self.assertTrue(payload["has_drift"])
        self.assertEqual(payload["summary"]["hash-mismatch"], 1)
        self.assertEqual(
            payload["changes"][0],
            {
                "current_hashes": [HASH_C],
                "current_version": "3.6",
                "kind": "hash-mismatch",
                "locked_hashes": [HASH_A],
                "locked_version": "3.6",
                "name": "idna",
            },
        )
        self.assertEqual(rendered, json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def test_rendering_is_independent_of_input_order(self) -> None:
        locked = parse_lockfile(LOCKED)
        current = parse_lockfile(CURRENT)
        shuffled = detect_drift(dict(reversed(locked.items())), dict(reversed(current.items())))
        self.assertEqual(render_json(shuffled), render_json(self.report))
        self.assertEqual(render_markdown(shuffled), render_markdown(self.report))


if __name__ == "__main__":
    unittest.main()
