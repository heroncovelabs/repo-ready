import json
import textwrap
import unittest

from repo_ready.lockfile_reconciler_l23_d01 import (
    LockedPin,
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
    canonicalize_name,
    resolve,
)

HASH_A = "sha256:" + "a" * 64
HASH_B = "sha256:" + "b" * 64
HASH_C = "sha256:" + "c" * 64


def matches(spec: str, version: str, **kwargs) -> bool:
    return SpecifierSet.parse(spec).contains(Version.parse(version), **kwargs)


class TestVersionParsing(unittest.TestCase):
    def test_normalises_spelling_variants(self) -> None:
        cases = {
            "1.0": "1.0",
            "v1.2.3": "1.2.3",
            "1!2.0": "1!2.0",
            "1.0alpha1": "1.0a1",
            "1.0-beta.2": "1.0b2",
            "1.0c3": "1.0rc3",
            "1.0preview": "1.0rc0",
            "1.0-1": "1.0.post1",
            "1.0.rev2": "1.0.post2",
            "1.0dev": "1.0.dev0",
            "1.0+Ubuntu-1": "1.0+ubuntu.1",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(str(Version.parse(raw)), expected)

    def test_rejects_invalid_versions(self) -> None:
        for raw in ("", "1.0.x", "latest", "1..0", "1.0+"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                Version.parse(raw)

    def test_pep440_ordering(self) -> None:
        ordered = [
            "1.0.dev0",
            "1.0a1.dev1",
            "1.0a1",
            "1.0b1",
            "1.0rc1",
            "1.0",
            "1.0+local.1",
            "1.0+local.2",
            "1.0.post1.dev0",
            "1.0.post1",
            "1.1",
            "1.10",
            "1!0.1",
        ]
        versions = [Version.parse(raw) for raw in ordered]
        self.assertEqual(sorted(reversed(versions)), versions)

    def test_trailing_zeros_are_equal(self) -> None:
        self.assertEqual(Version.parse("1.0"), Version.parse("1.0.0"))
        self.assertEqual(hash(Version.parse("1.0")), hash(Version.parse("1")))

    def test_numeric_local_segments_sort_after_alphanumeric(self) -> None:
        self.assertLess(Version.parse("1.0+abc"), Version.parse("1.0+5"))

    def test_canonicalize_name(self) -> None:
        self.assertEqual(canonicalize_name("Foo__Bar.baz"), "foo-bar-baz")


class TestSpecifiers(unittest.TestCase):
    def test_comparison_operators(self) -> None:
        cases = [
            ("==1.0", "1.0.0", True),
            ("==1.0", "1.0+local", True),
            ("==1.0+local", "1.0", False),
            ("!=1.0", "1.0", False),
            ("!=1.0", "1.1", True),
            (">=1.0", "1.0", True),
            (">=1.0", "0.9", False),
            ("<=1.0", "1.0", True),
            ("<=1.0", "1.0.1", False),
            (">1.0", "1.0.1", True),
            (">1.0", "1.0", False),
            (">1.0", "1.0.post1", False),
            (">1.0.post1", "1.0.post2", True),
            ("<2.0", "1.9", True),
            ("<2.0", "2.0", False),
            ("==1.4.*", "1.4.9", True),
            ("==1.4.*", "1.5", False),
            ("!=1.4.*", "1.5", True),
            (">=1.0,<2.0,!=1.3", "1.3", False),
            (">=1.0,<2.0,!=1.3", "1.9", True),
            ("", "7.0", True),
        ]
        for spec, version, expected in cases:
            with self.subTest(spec=spec, version=version):
                self.assertIs(matches(spec, version), expected)

    def test_compatible_release(self) -> None:
        cases = [
            ("~=2.2", "2.2", True),
            ("~=2.2", "2.9", True),
            ("~=2.2", "3.0", False),
            ("~=2.2", "2.1", False),
            ("~=1.4.5", "1.4.5", True),
            ("~=1.4.5", "1.4.99", True),
            ("~=1.4.5", "1.5.0", False),
            ("~=1.4.5", "1.4.4", False),
            ("~=2.2.post3", "2.2.post4", True),
            ("~=2.2.post3", "2.2", False),
            ("~=1!2.2", "2.5", False),
            ("~=1!2.2", "1!2.5", True),
            ("~=1.4.5a4", "1.4.5b1", True),
            ("~=1.4.5a4", "1.5.0", False),
        ]
        for spec, version, expected in cases:
            with self.subTest(spec=spec, version=version):
                self.assertIs(matches(spec, version), expected)

    def test_compatible_release_requires_two_segments(self) -> None:
        with self.assertRaises(ValueError):
            Specifier.parse("~=1")

    def test_prereleases_need_opt_in(self) -> None:
        self.assertFalse(matches(">=1.0", "2.0b1"))
        self.assertTrue(matches(">=1.0", "2.0b1", prereleases=True))
        self.assertTrue(matches(">=2.0a1", "2.0b1"))
        self.assertFalse(matches("<2.0", "2.0rc1", prereleases=True))
        self.assertTrue(matches("<2.0rc2", "2.0rc1"))

    def test_rejects_malformed_specifiers(self) -> None:
        for raw in ("1.0", "=>1.0", ">=1.*", "==1.0a1.*", ">=1.0+local", ">=1.0,,<2"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                SpecifierSet.parse(raw)

    def test_string_form_round_trips(self) -> None:
        self.assertEqual(str(SpecifierSet.parse(" >= 1.0 , ==1.4.* ")), ">=1.0,==1.4.*")


class TestResolver(unittest.TestCase):
    def test_selects_highest_compatible_versions_transitively(self) -> None:
        index = {
            "app": {"1.0": {"lib": "~=2.1"}, "2.0b1": {}},
            "lib": {"2.0": {}, "2.1": {"Core_Utils": ">=1"}, "2.4": {"core-utils": ">=1.5"}, "3.0": {}},
            "core.utils": {"1.0": {}, "1.5": {}, "1.6": {}},
        }
        result = resolve({"app": ""}, index)
        self.assertEqual(
            {name: str(version) for name, version in result.items()},
            {"app": "1.0", "core-utils": "1.6", "lib": "2.4"},
        )
        self.assertEqual(list(result), sorted(result))

    def test_allow_prereleases(self) -> None:
        index = {"app": {"1.0": {}, "2.0b1": {}}}
        self.assertEqual(str(resolve({"app": ""}, index, allow_prereleases=True)["app"]), "2.0b1")

    def test_diamond_backtracks_to_older_version(self) -> None:
        index = {
            "left": {"1.0": {"shared": ">=1.0"}, "2.0": {"shared": ">=2.0"}},
            "right": {"1.0": {"shared": "<2.0"}},
            "shared": {"1.0": {}, "1.5": {}, "2.0": {}},
        }
        result = resolve({"right": "", "left": ""}, index)
        self.assertEqual(
            {name: str(version) for name, version in result.items()},
            {"left": "1.0", "right": "1.0", "shared": "1.5"},
        )

    def test_backtracks_when_dependency_clashes_with_selected_version(self) -> None:
        index = {
            "alpha": {"1.0": {}, "2.0": {}},
            "beta": {"1.0": {"alpha": "<2"}, "2.0": {"alpha": "<1"}},
        }
        result = resolve({"alpha": "", "beta": ""}, index)
        self.assertEqual({name: str(version) for name, version in result.items()}, {"alpha": "1.0", "beta": "1.0"})

    def test_diamond_conflict_explains_constraints(self) -> None:
        index = {
            "left": {"1.0": {"shared": ">=2.0"}},
            "right": {"1.0": {"shared": "<2.0"}},
            "shared": {"1.0": {}, "2.0": {}},
        }
        with self.assertRaises(ResolutionError) as ctx:
            resolve({"left": "", "right": ""}, index)
        error = ctx.exception
        self.assertEqual(error.package, "shared")
        self.assertEqual(error.constraints, (("left==1.0", ">=2.0"), ("right==1.0", "<2.0")))
        self.assertEqual(
            str(error),
            "cannot resolve 'shared': no version satisfies all constraints\n"
            "  shared>=2.0 required by left==1.0\n"
            "  shared<2.0 required by right==1.0\n"
            "  available versions: 2.0, 1.0",
        )

    def test_unknown_package_is_reported(self) -> None:
        with self.assertRaises(ResolutionError) as ctx:
            resolve({"ghost": ">=1"}, {})
        self.assertIn("ghost>=1 required by <root>", str(ctx.exception))
        self.assertIn("available versions: none", str(ctx.exception))

    def test_clash_with_selected_version_is_explained(self) -> None:
        index = {"alpha": {"2.0": {}}, "beta": {"1.0": {"alpha": "<2"}}}
        with self.assertRaises(ResolutionError) as ctx:
            resolve({"alpha": "", "beta": ""}, index)
        self.assertEqual(ctx.exception.selected, "2.0")
        self.assertIn("alpha<2 required by beta==1.0", str(ctx.exception))

    def test_rejects_duplicate_versions(self) -> None:
        with self.assertRaises(ValueError):
            resolve({"a": ""}, {"a": {"1.0": {}, "1.0.0": {}}})


class TestParseLockfile(unittest.TestCase):
    def test_parses_pins_hashes_and_continuations(self) -> None:
        text = textwrap.dedent(
            f"""\
            # generated lockfile
            --index-url https://example.invalid/simple

            Requests[socks]==2.31.0 \\
                --hash={HASH_A.upper().replace("SHA256", "sha256")} \\
                --hash={HASH_B}
            typing_extensions==4.8.0 ; python_version < "3.12"  # marker
            zope.interface===6.0
            """
        )
        pins = parse_lockfile(text)
        self.assertEqual(list(pins), ["requests", "typing-extensions", "zope-interface"])
        self.assertEqual(pins["requests"], LockedPin("requests", Version.parse("2.31"), frozenset({HASH_A, HASH_B})))
        self.assertEqual(pins["typing-extensions"].hashes, frozenset())
        self.assertEqual(str(pins["zope-interface"].version), "6.0")

    def test_reports_invalid_lines(self) -> None:
        cases = {
            "pkg>=1.0\n": "line 1: expected an exact",
            "ok==1.0\npkg==not-a-version\n": "line 2: invalid version",
            "pkg==1.0 --hash=sha256:xyz\n": "line 1: invalid hash",
            "pkg==1.0\nPKG==1.0.0\n": "line 2: duplicate pin for 'pkg'",
        }
        for text, message in cases.items():
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, message):
                parse_lockfile(text)

    def test_parses_repository_lockfile_format(self) -> None:
        pins = parse_lockfile(f"pytest==9.1.1 --hash={HASH_C}\n")
        self.assertEqual(pins["pytest"].hashes, frozenset({HASH_C}))


class TestDriftDetection(unittest.TestCase):
    LOCKED = textwrap.dedent(
        f"""\
        alpha==1.0 --hash={HASH_A}
        bravo==2.0 --hash={HASH_A}
        charlie==3.0 --hash={HASH_A}
        delta==4.0 --hash={HASH_A}
        echo==5.0 --hash={HASH_A}
        """
    )
    RESOLVED = textwrap.dedent(
        f"""\
        echo==5.0.0 --hash={HASH_A}
        delta==4.0 --hash={HASH_B}
        charlie==2.9 --hash={HASH_B}
        bravo==2.1 --hash={HASH_B}
        foxtrot==0.1
        """
    )

    def report(self):
        return detect_drift(parse_lockfile(self.LOCKED), parse_lockfile(self.RESOLVED))

    def test_classifies_each_kind(self) -> None:
        report = self.report()
        self.assertEqual(
            [(entry.name, entry.kind) for entry in report.entries],
            [
                ("alpha", "removed"),
                ("bravo", "upgraded"),
                ("charlie", "downgraded"),
                ("delta", "hash_mismatch"),
                ("foxtrot", "added"),
            ],
        )
        self.assertEqual(report.unchanged, 1)
        self.assertEqual(
            report.counts(), {"added": 1, "removed": 1, "upgraded": 1, "downgraded": 1, "hash_mismatch": 1}
        )

    def test_hash_mismatch_records_both_hash_sets(self) -> None:
        delta = next(entry for entry in self.report().entries if entry.name == "delta")
        self.assertEqual((delta.locked_version, delta.resolved_version), ("4.0", "4.0"))
        self.assertEqual((delta.locked_hashes, delta.resolved_hashes), ((HASH_A,), (HASH_B,)))

    def test_hash_order_and_extra_whitespace_are_not_drift(self) -> None:
        locked = parse_lockfile(f"pkg==1.0 --hash={HASH_A} --hash={HASH_B}\n")
        resolved = parse_lockfile(f"PKG == 1.0.0   --hash {HASH_B}   --hash={HASH_A}\n")
        report = detect_drift(locked, resolved)
        self.assertFalse(report.has_drift)
        self.assertEqual(report.unchanged, 1)

    def test_partial_hash_change_is_mismatch(self) -> None:
        locked = parse_lockfile(f"pkg==1.0 --hash={HASH_A} --hash={HASH_B}\n")
        resolved = parse_lockfile(f"pkg==1.0 --hash={HASH_A}\n")
        self.assertEqual([entry.kind for entry in detect_drift(locked, resolved).entries], ["hash_mismatch"])


class TestReportRendering(unittest.TestCase):
    def setUp(self) -> None:
        locked = parse_lockfile(f"zulu==1.0\nmike==2.0 --hash={HASH_A}\nalpha==1.0\n")
        resolved = parse_lockfile(f"mike==2.0 --hash={HASH_B}\nalpha==1.2\nbravo==0.1\n")
        self.report = detect_drift(locked, resolved)

    def test_markdown_report(self) -> None:
        expected = textwrap.dedent(
            f"""\
            # Lockfile drift report

            | Package | Change | Locked | Resolved | Details |
            | --- | --- | --- | --- | --- |
            | alpha | upgraded | 1.0 | 1.2 |  |
            | bravo | added | - | 0.1 |  |
            | mike | hash_mismatch | 2.0 | 2.0 | missing `{HASH_A}`; unexpected `{HASH_B}` |
            | zulu | removed | 1.0 | - |  |

            Summary: 1 added, 1 removed, 1 upgraded, 0 downgraded, 1 hash_mismatch, 0 unchanged.
            """
        )
        self.assertEqual(render_markdown(self.report), expected)

    def test_markdown_without_drift(self) -> None:
        pins = parse_lockfile("alpha==1.0\n")
        self.assertEqual(
            render_markdown(detect_drift(pins, pins)),
            "# Lockfile drift report\n\nNo drift detected.\n\n"
            "Summary: 0 added, 0 removed, 0 upgraded, 0 downgraded, 0 hash_mismatch, 1 unchanged.\n",
        )

    def test_json_report(self) -> None:
        rendered = render_json(self.report)
        payload = json.loads(rendered)
        self.assertEqual([item["name"] for item in payload["drift"]], ["alpha", "bravo", "mike", "zulu"])
        self.assertEqual(
            payload["drift"][2],
            {
                "kind": "hash_mismatch",
                "locked_hashes": [HASH_A],
                "locked_version": "2.0",
                "name": "mike",
                "resolved_hashes": [HASH_B],
                "resolved_version": "2.0",
            },
        )
        self.assertEqual(payload["drift"][1]["locked_version"], None)
        self.assertEqual(
            payload["summary"],
            {"added": 1, "downgraded": 0, "hash_mismatch": 1, "removed": 1, "unchanged": 0, "upgraded": 1},
        )
        self.assertEqual(rendered, json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def test_rendering_is_independent_of_input_order(self) -> None:
        locked = parse_lockfile(f"alpha==1.0\nmike==2.0 --hash={HASH_A}\nzulu==1.0\n")
        resolved = parse_lockfile(f"bravo==0.1\nalpha==1.2\nmike==2.0 --hash={HASH_B}\n")
        shuffled = detect_drift(dict(reversed(locked.items())), dict(reversed(resolved.items())))
        self.assertEqual(render_markdown(shuffled), render_markdown(self.report))
        self.assertEqual(render_json(shuffled), render_json(self.report))


if __name__ == "__main__":
    unittest.main()
