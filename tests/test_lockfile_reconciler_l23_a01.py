import json
import unittest

from repo_ready.lockfile_reconciler_l23_a01 import (
    ADDED,
    DOWNGRADED,
    HASH_MISMATCH,
    REMOVED,
    UNCHANGED,
    UPGRADED,
    LockParseError,
    detect_drift,
    parse_lockfile,
    pins_from_resolution,
    render_json,
    render_markdown,
)
from repo_ready.semver_solver_l23_a01 import (
    InvalidSpecifier,
    InvalidVersion,
    ResolutionConflict,
    Specifier,
    SpecifierSet,
    canonicalize_name,
    parse_requirement,
    parse_version,
    resolve,
)

H1 = "sha256:" + "a" * 64
H2 = "sha256:" + "b" * 64
H3 = "sha256:" + "c" * 64


class TestVersionParsing(unittest.TestCase):
    def test_normalizes_forms(self) -> None:
        self.assertEqual(str(parse_version("1.0-ALPHA.1")), "1.0a1")
        self.assertEqual(str(parse_version("v2.0.post")), "2.0.post0")
        self.assertEqual(str(parse_version("1.0-3")), "1.0.post3")
        self.assertEqual(str(parse_version("1!2.0rc1.dev4+Local.7")), "1!2.0rc1.dev4+local.7")
        self.assertEqual(str(parse_version("1.0c2")), "1.0rc2")

    def test_rejects_garbage(self) -> None:
        for bad in ("", "abc", "1..0", "1.0+", "1.0-beta-x"):
            with self.subTest(bad=bad), self.assertRaises(InvalidVersion):
                parse_version(bad)

    def test_ordering(self) -> None:
        ordered = [
            "1.0.dev0",
            "1.0a1.dev1",
            "1.0a1",
            "1.0b2",
            "1.0rc1",
            "1.0",
            "1.0+local",
            "1.0.post1.dev0",
            "1.0.post1",
            "1.1",
            "1!0.1",
        ]
        parsed = [parse_version(v) for v in ordered]
        self.assertEqual(sorted(reversed(parsed)), parsed)

    def test_trailing_zeros_equal(self) -> None:
        self.assertEqual(parse_version("1.0"), parse_version("1.0.0"))
        self.assertEqual(hash(parse_version("1")), hash(parse_version("1.0.0")))
        self.assertNotEqual(parse_version("1.0"), parse_version("1.0.1"))


class TestSpecifiers(unittest.TestCase):
    def check(self, spec: str, yes: list[str], no: list[str]) -> None:
        parsed = SpecifierSet.parse(spec)
        for version in yes:
            with self.subTest(spec=spec, version=version):
                self.assertTrue(parsed.contains(version))
        for version in no:
            with self.subTest(spec=spec, version=version):
                self.assertFalse(parsed.contains(version))

    def test_basic_operators(self) -> None:
        self.check("==1.2", ["1.2", "1.2.0", "1.2+loc"], ["1.2.1", "1.3"])
        self.check("!=1.2", ["1.1", "1.2.1"], ["1.2", "1.2.0"])
        self.check(">=1.2", ["1.2", "2.0"], ["1.1.9"])
        self.check("<=1.2", ["1.2", "0.1"], ["1.2.1"])
        self.check(">1.2", ["1.2.1", "2"], ["1.2", "1.2.post1"])
        self.check("<1.2", ["1.1"], ["1.2", "1.2a1"])

    def test_compatible_release(self) -> None:
        self.check("~=2.2", ["2.2", "2.3", "2.9.9"], ["2.1", "3.0", "3.0.0"])
        self.check("~=1.4.5", ["1.4.5", "1.4.9"], ["1.4.4", "1.5.0", "2.0"])
        self.check("~=1.4.5.0", ["1.4.5.0", "1.4.5.7"], ["1.4.6"])
        self.check("~=2.2.post3", ["2.2.post3", "2.5"], ["2.2", "3.0"])

    def test_compatible_release_requires_two_segments(self) -> None:
        with self.assertRaises(InvalidSpecifier):
            Specifier.parse("~=1")

    def test_wildcards(self) -> None:
        self.check("==1.4.*", ["1.4", "1.4.0", "1.4.9.1"], ["1.5", "1.40"])
        self.check("!=1.4.*", ["1.5", "1.3.9"], ["1.4.2"])
        with self.assertRaises(InvalidSpecifier):
            Specifier.parse(">=1.4.*")

    def test_prereleases_excluded_by_default(self) -> None:
        self.check(">=1.0", ["1.0"], ["2.0a1", "2.0.dev1"])
        self.check(">=2.0a1", ["2.0a1", "2.0b1"], ["1.9"])
        self.assertTrue(SpecifierSet.parse(">=1.0").contains("2.0a1", prereleases=True))

    def test_combined_set_and_filter(self) -> None:
        spec = SpecifierSet.parse(">=1.0, <2.0, !=1.5")
        self.assertEqual(
            [str(v) for v in spec.filter(["0.9", "1.0", "1.5", "1.9", "2.0", "1.9b1"])],
            ["1.9", "1.0"],
        )
        self.assertIn("1.2", spec)
        with self.assertRaises(InvalidSpecifier):
            SpecifierSet.parse(">=1.0,,<2")

    def test_arbitrary_equality(self) -> None:
        self.assertTrue(Specifier.parse("===foobar").contains("foobar"))
        self.assertFalse(Specifier.parse("===1.0").contains("1.0.0"))

    def test_requirement_parsing(self) -> None:
        req = parse_requirement("Foo_Bar[Socks, extra]>=1.0,<2 ; python_version >= '3.8'")
        self.assertEqual(req.key, "foo-bar")
        self.assertEqual(req.extras, ("extra", "socks"))
        self.assertEqual(str(req.specifier), ">=1.0,<2")
        self.assertEqual(req.marker, "python_version >= '3.8'")
        self.assertEqual(canonicalize_name("Zope.Interface__x"), "zope-interface-x")


class TestResolver(unittest.TestCase):
    def test_selects_highest_compatible_transitively(self) -> None:
        index = {
            "app": {"1.0": ["lib>=1.0", "util~=2.1"]},
            "lib": {"1.0": [], "1.5": ["util<2.4"], "2.0a1": []},
            "util": {"2.0": [], "2.1": [], "2.3": [], "2.5": [], "3.0": []},
        }
        result = resolve(["app"], index)
        self.assertEqual({k: str(v) for k, v in result.items()}, {"app": "1.0", "lib": "1.5", "util": "2.3"})
        self.assertEqual(list(result), ["app", "lib", "util"])

    def test_diamond_conflict_backtracks(self) -> None:
        # root -> left, right; left 2.0 needs shared>=2, right needs shared<2.
        # The resolver must back off left to 1.0 which accepts shared<2.
        index = {
            "root": {"1.0": ["left", "right"]},
            "left": {"1.0": ["shared<2"], "2.0": ["shared>=2"]},
            "right": {"1.0": ["shared<2"], "1.1": ["shared<2"]},
            "shared": {"1.0": [], "1.9": [], "2.0": [], "2.1": []},
        }
        result = resolve(["root"], index)
        self.assertEqual(
            {k: str(v) for k, v in result.items()},
            {"left": "1.0", "right": "1.1", "root": "1.0", "shared": "1.9"},
        )

    def test_backtracks_over_already_pinned_dependency(self) -> None:
        index = {
            "a": {"1.0": ["c==1.0"], "2.0": ["c==2.0"]},
            "b": {"1.0": ["c==1.0"]},
            "c": {"1.0": [], "2.0": []},
        }
        result = resolve(["a", "b"], index)
        self.assertEqual(str(result["a"]), "1.0")
        self.assertEqual(str(result["c"]), "1.0")

    def test_unsatisfiable_diamond_explains_conflict(self) -> None:
        index = {
            "root": {"1.0": ["left", "right"]},
            "left": {"1.0": ["shared>=2"]},
            "right": {"1.0": ["shared<2"]},
            "shared": {"1.0": [], "2.0": []},
        }
        with self.assertRaises(ResolutionConflict) as ctx:
            resolve(["root"], index)
        message = str(ctx.exception)
        self.assertIn("'shared'", message)
        self.assertIn(">=2 (required by left==1.0)", message)
        self.assertIn("<2 (required by right==1.0)", message)
        self.assertIn("available versions: 1.0, 2.0", message)
        self.assertEqual(ctx.exception.package, "shared")
        # Deterministic: identical inputs give identical explanations.
        with self.assertRaises(ResolutionConflict) as again:
            resolve(["root"], index)
        self.assertEqual(str(again.exception), message)

    def test_missing_package_and_root_constraints(self) -> None:
        with self.assertRaises(ResolutionConflict) as ctx:
            resolve(["ghost>=1"], {})
        self.assertIn("No versions of 'ghost' are available", str(ctx.exception))
        with self.assertRaises(ResolutionConflict) as ctx:
            resolve(["x>=2", "x<2"], {"x": {"1.0": [], "2.0": []}})
        self.assertIn("required by <root>", str(ctx.exception))

    def test_prerelease_opt_in(self) -> None:
        index = {"x": {"1.0": [], "2.0b1": []}}
        self.assertEqual(str(resolve(["x"], index)["x"]), "1.0")
        self.assertEqual(str(resolve(["x"], index, prereleases=True)["x"]), "2.0b1")
        self.assertEqual(str(resolve(["x>=2.0b1"], index)["x"]), "2.0b1")

    def test_names_are_canonicalized(self) -> None:
        index = {"My_Pkg": {"1.0": ["Other.Lib>=1"]}, "other-lib": {"1.2": []}}
        result = resolve(["my-pkg"], index)
        self.assertEqual(sorted(result), ["my-pkg", "other-lib"])


OLD_LOCK = f"""\
# generated
--index-url https://example.invalid/simple
alpha==1.0 \\
    --hash={H1}
beta==2.0 --hash={H1}
gamma==3.0 ; python_version >= "3.8" \\
    --hash={H1} \\
    --hash={H2}
delta==1.0.0
removed-pkg==0.1
"""

NEW_LOCK = f"""\
Alpha==1.1 --hash={H1}
beta==1.9 --hash={H1}
gamma==3.0 ; python_version >= "3.8" \\
    --hash={H1} \\
    --hash={H3}
delta==1.0
new_pkg==0.5  # comment
"""


class TestLockfileParsing(unittest.TestCase):
    def test_parses_pins_hashes_and_markers(self) -> None:
        pins = parse_lockfile(OLD_LOCK)
        self.assertEqual(list(pins), ["alpha", "beta", "delta", "gamma", "removed-pkg"])
        self.assertEqual(pins["gamma"].hashes, frozenset({H1, H2}))
        self.assertEqual(pins["gamma"].marker, 'python_version >= "3.8"')
        self.assertEqual(pins["alpha"].hashes, frozenset({H1}))
        self.assertEqual(pins["delta"].hashes, frozenset())

    def test_rejects_unpinned_and_duplicates(self) -> None:
        with self.assertRaises(LockParseError) as ctx:
            parse_lockfile("ok==1.0\nloose>=1.0\n")
        self.assertEqual(ctx.exception.line, 2)
        with self.assertRaises(LockParseError):
            parse_lockfile("a==1.0\nA==2.0\n")
        with self.assertRaises(LockParseError):
            parse_lockfile("a==1.0 --hash=nothex\n")
        with self.assertRaises(LockParseError):
            parse_lockfile("a==not.a.version!\n")


class TestDriftDetection(unittest.TestCase):
    def test_classifies_every_kind(self) -> None:
        report = detect_drift(OLD_LOCK, NEW_LOCK)
        kinds = {entry.name: entry.kind for entry in report.entries}
        self.assertEqual(
            kinds,
            {
                "alpha": UPGRADED,
                "beta": DOWNGRADED,
                "delta": UNCHANGED,
                "gamma": HASH_MISMATCH,
                "new-pkg": ADDED,
                "removed-pkg": REMOVED,
            },
        )
        self.assertEqual([e.name for e in report.entries], sorted(kinds))
        self.assertTrue(report.has_drift)

    def test_hash_mismatch_details(self) -> None:
        report = detect_drift(OLD_LOCK, NEW_LOCK)
        (entry,) = report.by_kind(HASH_MISMATCH)
        self.assertEqual(entry.missing_hashes, (H2,))
        self.assertEqual(entry.extra_hashes, (H3,))

    def test_hash_case_and_missing_side_not_mismatch(self) -> None:
        upper = "sha256:" + "A" * 64
        self.assertFalse(detect_drift(f"a==1.0 --hash={H1}\n", f"a==1.0 --hash={upper}\n").has_drift)
        self.assertFalse(detect_drift(f"a==1.0 --hash={H1}\n", "a==1.0\n").has_drift)

    def test_no_drift(self) -> None:
        report = detect_drift(OLD_LOCK, OLD_LOCK)
        self.assertFalse(report.has_drift)
        self.assertEqual(report.counts()[UNCHANGED], 5)

    def test_drift_against_resolution(self) -> None:
        index = {"alpha": {"1.0": [], "1.2": []}, "beta": {"2.0": []}}
        resolved = pins_from_resolution(resolve(["alpha", "beta"], index))
        report = detect_drift("alpha==1.0\nbeta==2.0\nzeta==1\n", resolved)
        self.assertEqual(
            [(e.name, e.kind) for e in report.entries],
            [("alpha", UPGRADED), ("beta", UNCHANGED), ("zeta", REMOVED)],
        )


class TestReportRendering(unittest.TestCase):
    def test_json_is_deterministic_and_sorted(self) -> None:
        report = detect_drift(OLD_LOCK, NEW_LOCK)
        text = render_json(report)
        self.assertEqual(text, render_json(detect_drift(OLD_LOCK, NEW_LOCK)))
        self.assertTrue(text.endswith("\n"))
        data = json.loads(text)
        self.assertEqual(data["version"], 1)
        self.assertTrue(data["has_drift"])
        self.assertEqual(
            [e["name"] for e in data["entries"]],
            ["alpha", "beta", "gamma", "new-pkg", "removed-pkg"],
        )
        self.assertEqual(data["counts"][HASH_MISMATCH], 1)
        self.assertEqual(data["entries"][0]["old_version"], "1.0")
        self.assertEqual(data["entries"][0]["new_version"], "1.1")
        full = json.loads(render_json(report, include_unchanged=True))
        self.assertIn("delta", [e["name"] for e in full["entries"]])

    def test_markdown_exact_output(self) -> None:
        report = detect_drift(OLD_LOCK, NEW_LOCK)
        expected = (
            "# Lockfile drift report\n"
            "\n"
            "Drift detected: 1 added, 1 removed, 1 upgraded, 1 downgraded, 1 hash-mismatch.\n"
            "\n"
            "| Package | Change | Old | New | Details |\n"
            "| --- | --- | --- | --- | --- |\n"
            "| alpha | upgraded | 1.0 | 1.1 | - |\n"
            "| beta | downgraded | 2.0 | 1.9 | - |\n"
            f"| gamma | hash-mismatch | 3.0 | 3.0 | missing `{H2}`; unexpected `{H3}` |\n"
            "| new-pkg | added | - | 0.5 | - |\n"
            "| removed-pkg | removed | 0.1 | - | - |\n"
        )
        self.assertEqual(render_markdown(report), expected)

    def test_markdown_no_drift(self) -> None:
        self.assertEqual(
            render_markdown(detect_drift("a==1\n", "a==1.0\n")),
            "# Lockfile drift report\n\nNo drift detected.\n",
        )
        with_unchanged = render_markdown(detect_drift("a==1\n", "a==1.0\n"), include_unchanged=True)
        self.assertIn("| a | unchanged | 1 | 1.0 | - |", with_unchanged)


if __name__ == "__main__":
    unittest.main()
