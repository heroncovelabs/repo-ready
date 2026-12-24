import json
import unittest

from repo_ready.lockfile_reconciler_l23_c01 import (
    ADDED,
    DOWNGRADED,
    HASH_MISMATCH,
    REMOVED,
    UNCHANGED,
    UPGRADED,
    LockParseError,
    detect_drift,
    parse_lockfile,
    reconcile,
    render_json,
    render_markdown,
)
from repo_ready.semver_solver_l23_c01 import (
    InvalidSpecifier,
    InvalidVersion,
    Requirement,
    ResolutionError,
    Specifier,
    SpecifierSet,
    Version,
    resolve,
)

H1 = "sha256:" + "a" * 64
H2 = "sha256:" + "b" * 64
H3 = "sha256:" + "c" * 64


def ok(spec: str, version: str) -> bool:
    return SpecifierSet(spec).contains(version)


class TestVersion(unittest.TestCase):
    def test_parse_segments(self) -> None:
        v = Version("1!2.3.4rc1.post2.dev3+local.7")
        self.assertEqual(v.epoch, 1)
        self.assertEqual(v.release, (2, 3, 4))
        self.assertEqual(v.pre, ("rc", 1))
        self.assertEqual(v.post, 2)
        self.assertEqual(v.dev, 3)
        self.assertEqual(v.local, ("local", 7))
        self.assertEqual(str(v), "1!2.3.4rc1.post2.dev3+local.7")

    def test_normalisation(self) -> None:
        self.assertEqual(Version("1.0-ALPHA.1"), Version("1.0a1"))
        self.assertEqual(Version("1.0-1"), Version("1.0.post1"))
        self.assertEqual(Version("v1.0"), Version("1.0.0"))
        self.assertEqual(str(Version("1.0c2")), "1.0rc2")

    def test_ordering(self) -> None:
        ordered = [
            "1.0.dev0", "1.0a1.dev1", "1.0a1", "1.0b2", "1.0rc1", "1.0",
            "1.0+abc", "1.0+5", "1.0.post1.dev0", "1.0.post1", "1.1", "1!0.1",
        ]
        parsed = [Version(v) for v in ordered]
        self.assertEqual(sorted(parsed), parsed)
        self.assertEqual(sorted(reversed(parsed)), parsed)

    def test_invalid(self) -> None:
        for bad in ("", "abc", "1.0.x", "1..0"):
            with self.assertRaises(InvalidVersion):
                Version(bad)

    def test_prerelease_flag(self) -> None:
        self.assertTrue(Version("1.0a1").is_prerelease)
        self.assertTrue(Version("1.0.dev1").is_prerelease)
        self.assertFalse(Version("1.0.post1").is_prerelease)


class TestSpecifiers(unittest.TestCase):
    def test_basic_operators(self) -> None:
        self.assertTrue(ok("==1.2", "1.2.0"))
        self.assertFalse(ok("==1.2", "1.2.1"))
        self.assertTrue(ok("!=1.2", "1.3"))
        self.assertFalse(ok("!=1.2", "1.2"))
        self.assertTrue(ok(">=1.2", "1.2"))
        self.assertFalse(ok(">=1.2", "1.1.9"))
        self.assertTrue(ok("<=1.2", "1.2"))
        self.assertFalse(ok("<=1.2", "1.2.1"))
        self.assertTrue(ok(">1.2", "1.2.1"))
        self.assertFalse(ok(">1.2", "1.2"))
        self.assertTrue(ok("<1.2", "1.1"))
        self.assertFalse(ok("<1.2", "1.2"))

    def test_combined(self) -> None:
        self.assertTrue(ok(">=1.0, <2.0, !=1.5", "1.9"))
        self.assertFalse(ok(">=1.0, <2.0, !=1.5", "1.5"))
        self.assertFalse(ok(">=1.0, <2.0", "2.0"))
        self.assertTrue(ok("", "9.9"))

    def test_compatible_release(self) -> None:
        self.assertTrue(ok("~=2.2", "2.2"))
        self.assertTrue(ok("~=2.2", "2.9.1"))
        self.assertFalse(ok("~=2.2", "3.0"))
        self.assertFalse(ok("~=2.2", "2.1"))
        self.assertTrue(ok("~=1.4.5", "1.4.5"))
        self.assertTrue(ok("~=1.4.5", "1.4.99"))
        self.assertFalse(ok("~=1.4.5", "1.5.0"))
        self.assertFalse(ok("~=1.4.5", "1.4.4"))
        self.assertTrue(ok("~=2.2.post3", "2.2.post3"))
        self.assertTrue(ok("~=2.2.post3", "2.5"))
        self.assertFalse(ok("~=2.2.post3", "2.2"))
        self.assertFalse(ok("~=1!2.2", "2.5"))
        with self.assertRaises(InvalidSpecifier):
            Specifier.parse("~=1")

    def test_wildcards(self) -> None:
        self.assertTrue(ok("==1.4.*", "1.4.7"))
        self.assertTrue(ok("==1.4.*", "1.4"))
        self.assertFalse(ok("==1.4.*", "1.5"))
        self.assertTrue(ok("!=1.4.*", "1.5"))
        self.assertFalse(ok("!=1.4.*", "1.4.2"))
        with self.assertRaises(InvalidSpecifier):
            Specifier.parse(">=1.4.*")

    def test_prerelease_and_post_exclusions(self) -> None:
        self.assertFalse(ok(">=1.0", "2.0a1"))
        self.assertTrue(ok(">=1.0a1", "2.0a1"))
        self.assertTrue(SpecifierSet(">=1.0").contains("2.0a1", prereleases=True))
        self.assertFalse(SpecifierSet("<1.7").contains("1.7a1", prereleases=True))
        self.assertFalse(ok(">1.7", "1.7.post1"))
        self.assertTrue(ok(">1.7.post1", "1.7.post2"))

    def test_local_versions(self) -> None:
        self.assertTrue(ok("==1.0", "1.0+local"))
        self.assertFalse(ok("==1.0+other", "1.0+local"))
        self.assertTrue(ok(">=1.0", "1.0+local"))

    def test_filter_order_and_prerelease_fallback(self) -> None:
        spec = SpecifierSet(">=1.0")
        self.assertEqual([str(v) for v in spec.filter(["1.0", "1.2", "1.1", "2.0b1"])], ["1.2", "1.1", "1.0"])
        self.assertEqual([str(v) for v in SpecifierSet(">=2.5").filter(["2.0", "3.0rc1"])], ["3.0rc1"])

    def test_invalid_specifier(self) -> None:
        for bad in ("=>1.0", "==", "~= abc", ">=1.0 <2"):
            with self.assertRaises(InvalidSpecifier):
                SpecifierSet(bad)

    def test_requirement_parse(self) -> None:
        req = Requirement.parse("Requests_Lib[socks] >=2.0,<3 ; python_version>'3'")
        self.assertEqual(req.name, "requests-lib")
        self.assertTrue(req.specifier.contains("2.5"))
        self.assertFalse(req.specifier.contains("3.0"))


class TestResolver(unittest.TestCase):
    def test_selects_highest_transitively(self) -> None:
        index = {
            "app": {"1.0": {"lib": ">=1.0"}, "2.0": {"lib": ">=2.0", "util": "~=1.2"}},
            "lib": {"1.0": {}, "2.0": {}, "2.1": {}},
            "util": {"1.1": {}, "1.2": {}, "1.9": {}, "2.0": {}},
        }
        result = resolve({"app": ""}, index)
        self.assertEqual({k: str(v) for k, v in result.items()}, {"app": "2.0", "lib": "2.1", "util": "1.9"})
        self.assertEqual(list(result), sorted(result))

    def test_diamond_conflict_backtracks(self) -> None:
        # root -> left, right; left 2.0 needs shared>=2, right needs shared<2.
        index = {
            "root": {"1.0": {"left": ">=1.0", "right": ">=1.0"}},
            "left": {"1.0": {"shared": "<2"}, "2.0": {"shared": ">=2"}},
            "right": {"1.0": {"shared": "~=1.0"}},
            "shared": {"1.0": {}, "1.5": {}, "2.0": {}, "2.5": {}},
        }
        result = resolve(["root"], index)
        self.assertEqual(
            {k: str(v) for k, v in result.items()},
            {"left": "1.0", "right": "1.0", "root": "1.0", "shared": "1.5"},
        )

    def test_backtracks_over_pinned_dependency(self) -> None:
        index = {
            "a": {"1.0": {"c": "==1.0"}, "2.0": {"c": "==2.0"}},
            "b": {"1.0": {"c": "==1.0"}},
            "c": {"1.0": {}, "2.0": {}},
        }
        result = resolve({"a": "", "b": ""}, index)
        self.assertEqual(str(result["a"]), "1.0")
        self.assertEqual(str(result["c"]), "1.0")

    def test_unsatisfiable_explains_conflict(self) -> None:
        index = {
            "root": {"1.0": {"left": "", "right": ""}},
            "left": {"1.0": {"shared": ">=2"}},
            "right": {"1.0": {"shared": "<2"}},
            "shared": {"1.0": {}, "2.0": {}},
        }
        with self.assertRaises(ResolutionError) as ctx:
            resolve({"root": ""}, index)
        err = ctx.exception
        self.assertEqual(err.package, "shared")
        message = str(err)
        self.assertIn("left==1.0 requires shared>=2", message)
        self.assertIn("right==1.0 requires shared<2", message)
        self.assertIn("available versions: 1.0, 2.0", message)

    def test_missing_package(self) -> None:
        with self.assertRaises(ResolutionError) as ctx:
            resolve({"ghost": ">=1"}, {})
        self.assertIn("available versions: none", str(ctx.exception))
        self.assertIn("<root> requires ghost>=1", str(ctx.exception))

    def test_name_normalisation_and_determinism(self) -> None:
        index = {"My_Pkg": {"1.0": {"Other.Lib": ">=1"}}, "other-lib": {"1.0": {}, "1.1": {}}}
        first = resolve({"my-pkg": ""}, index)
        second = resolve({"MY.PKG": ""}, index)
        self.assertEqual(first, second)
        self.assertEqual(str(first["other-lib"]), "1.1")


BASE = f"""\
# generated by pip-compile
--index-url https://pypi.org/simple
certifi==2023.7.22 \\
    --hash={H1}
idna==3.4 ; python_version >= "3.8" \\
    --hash={H1} \\
    --hash={H2}
requests==2.31.0 --hash={H1}
six==1.16.0 --hash={H1}
urllib3==2.0.7 --hash={H1}
"""

CURRENT = f"""\
certifi==2023.7.22 \\
    --hash={H2}
Charset_Normalizer==3.3.2 --hash={H3}
idna==3.4 ; python_version >= "3.8" \\
    --hash={H2} \\
    --hash={H1}
requests==2.32.0 --hash={H2}
urllib3==1.26.18 --hash={H3}
"""


class TestLockfileParsing(unittest.TestCase):
    def test_parse_continuations_markers_and_hashes(self) -> None:
        pins = parse_lockfile(BASE)
        self.assertEqual(list(pins), ["certifi", "idna", "requests", "six", "urllib3"])
        idna = pins["idna"]
        self.assertEqual(idna.version, "3.4")
        self.assertEqual(idna.marker, 'python_version >= "3.8"')
        self.assertEqual(idna.hashes, frozenset({H1, H2}))
        self.assertEqual(idna.line_no, 5)

    def test_normalises_names(self) -> None:
        pins = parse_lockfile(CURRENT)
        self.assertIn("charset-normalizer", pins)

    def test_strict_errors(self) -> None:
        with self.assertRaises(LockParseError):
            parse_lockfile("requests>=2.0\n")
        with self.assertRaises(LockParseError):
            parse_lockfile("a==1\nA==2\n")
        self.assertEqual(list(parse_lockfile("requests>=2.0\nsix==1\n", strict=False)), ["six"])

    def test_comments_ignored(self) -> None:
        pins = parse_lockfile("six==1.16.0  # via requests\n# comment only\n\n")
        self.assertEqual(pins["six"].version, "1.16.0")
        self.assertEqual(pins["six"].hashes, frozenset())


class TestDrift(unittest.TestCase):
    def setUp(self) -> None:
        self.report = reconcile(BASE, CURRENT)

    def test_classification(self) -> None:
        kinds = {e.name: e.kind for e in self.report.entries}
        self.assertEqual(
            kinds,
            {
                "certifi": HASH_MISMATCH,
                "charset-normalizer": ADDED,
                "requests": UPGRADED,
                "six": REMOVED,
                "urllib3": DOWNGRADED,
            },
        )
        self.assertTrue(self.report.has_drift)
        self.assertEqual([e.name for e in self.report.entries], sorted(kinds))

    def test_hash_mismatch_details(self) -> None:
        (certifi,) = self.report.hash_mismatched
        self.assertEqual(certifi.added_hashes, (H2,))
        self.assertEqual(certifi.removed_hashes, (H1,))
        self.assertEqual(certifi.old_version, certifi.new_version)

    def test_hash_order_is_not_drift(self) -> None:
        report = reconcile(BASE, CURRENT, include_unchanged=True)
        self.assertEqual([e.name for e in report.by_kind(UNCHANGED)], ["idna"])

    def test_version_comparison_is_semantic(self) -> None:
        old = parse_lockfile("pkg==1.9\nother==1.0rc1\n")
        new = parse_lockfile("pkg==1.10\nother==1.0\n")
        report = detect_drift(old, new)
        self.assertEqual([e.kind for e in report.entries], [UPGRADED, UPGRADED])

    def test_equivalent_versions_unchanged(self) -> None:
        report = reconcile("pkg==1.0\n", "pkg==1.0.0\n")
        self.assertFalse(report.has_drift)

    def test_summary(self) -> None:
        summary = self.report.summary()
        self.assertEqual(summary[ADDED], 1)
        self.assertEqual(summary[REMOVED], 1)
        self.assertEqual(summary[UPGRADED], 1)
        self.assertEqual(summary[DOWNGRADED], 1)
        self.assertEqual(summary[HASH_MISMATCH], 1)
        self.assertEqual(summary[UNCHANGED], 0)


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = reconcile(BASE, CURRENT)

    def test_markdown(self) -> None:
        expected = (
            "# Lockfile drift report\n"
            "\n"
            "added: 1, removed: 1, upgraded: 1, downgraded: 1, hash-mismatch: 1\n"
            "\n"
            "| Package | Change | Baseline | Current | Hashes |\n"
            "| --- | --- | --- | --- | --- |\n"
            "| certifi | hash-mismatch | `2023.7.22` | `2023.7.22` | +1 -1 |\n"
            "| charset-normalizer | added | — | `3.3.2` | +1 |\n"
            "| requests | upgraded | `2.31.0` | `2.32.0` | +1 -1 |\n"
            "| six | removed | `1.16.0` | — | -1 |\n"
            "| urllib3 | downgraded | `2.0.7` | `1.26.18` | +1 -1 |\n"
        )
        self.assertEqual(render_markdown(self.report), expected)

    def test_markdown_no_drift(self) -> None:
        self.assertEqual(render_markdown(reconcile(BASE, BASE)), "# Lockfile drift report\n\nNo drift detected.\n")

    def test_json(self) -> None:
        text = render_json(self.report)
        data = json.loads(text)
        self.assertTrue(data["has_drift"])
        self.assertEqual(
            [e["name"] for e in data["entries"]],
            ["certifi", "charset-normalizer", "requests", "six", "urllib3"],
        )
        self.assertEqual(data["entries"][0]["added_hashes"], [H2])
        self.assertEqual(data["summary"]["hash-mismatch"], 1)
        self.assertEqual(text, render_json(reconcile(BASE, CURRENT)))
        self.assertTrue(text.endswith("\n"))

    def test_json_deterministic_under_input_order(self) -> None:
        reordered = "\n".join(reversed(CURRENT.replace(" \\\n    ", " ").splitlines())) + "\n"
        self.assertEqual(render_json(reconcile(BASE, reordered)), render_json(self.report))


if __name__ == "__main__":
    unittest.main()
