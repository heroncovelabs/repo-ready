import json
import unittest

from repo_ready.lockfile_reconciler_l23_d01 import (
    LockedPin,
    LockfileError,
    parse_lockfile,
    reconcile,
    render_json,
    render_markdown,
)
from repo_ready.semver_solver_l23_d01 import (
    ResolutionError,
    SpecifierSet,
    VersionError,
    parse_version,
    resolve,
)


def v(text: str):
    return parse_version(text)


class TestVersionParsing(unittest.TestCase):
    def test_parses_components(self) -> None:
        parsed = v("1!2.3.4rc2.post5.dev6+local.1")
        self.assertEqual(parsed.epoch, 1)
        self.assertEqual(parsed.release, (2, 3, 4))
        self.assertEqual(parsed.pre, (2, 2))
        self.assertEqual(parsed.post, 5)
        self.assertEqual(parsed.dev, 6)
        self.assertEqual(parsed.local, "local.1")

    def test_implicit_post_release(self) -> None:
        self.assertEqual(v("1.0-3").post, 3)

    def test_pre_release_aliases(self) -> None:
        self.assertEqual(v("1.0alpha1").pre, (0, 1))
        self.assertEqual(v("1.0b2").pre, (1, 2))
        self.assertEqual(v("1.0preview3").pre, (2, 3))

    def test_ordering_follows_pep440(self) -> None:
        ordered = ["1.0.dev1", "1.0a1", "1.0b1", "1.0rc1", "1.0", "1.0.post1", "1.1"]
        for lower, higher in zip(ordered, ordered[1:]):
            self.assertLess(v(lower), v(higher))

    def test_trailing_zeros_are_equal(self) -> None:
        self.assertEqual(v("1.0.0"), v("1"))

    def test_invalid_versions_rejected(self) -> None:
        for bad in ["", "   ", "abc", "1..0", "1.0+", "1.0 beta x"]:
            with self.subTest(bad=bad), self.assertRaises(VersionError):
                parse_version(bad)

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(VersionError):
            parse_version(1.0)  # type: ignore[arg-type]


class TestSpecifiers(unittest.TestCase):
    def ok(self, spec: str, version: str) -> bool:
        return SpecifierSet.parse(spec).contains(version)

    def test_compatible_release_three_segments(self) -> None:
        self.assertTrue(self.ok("~=1.4.5", "1.4.5"))
        self.assertTrue(self.ok("~=1.4.5", "1.4.9"))
        self.assertFalse(self.ok("~=1.4.5", "1.4.4"))
        self.assertFalse(self.ok("~=1.4.5", "1.5.0"))

    def test_compatible_release_two_segments(self) -> None:
        self.assertTrue(self.ok("~=1.4", "1.9"))
        self.assertFalse(self.ok("~=1.4", "2.0"))
        self.assertFalse(self.ok("~=1.4", "1.3"))

    def test_compatible_release_needs_two_segments(self) -> None:
        with self.assertRaises(VersionError):
            SpecifierSet.parse("~=1")

    def test_equality_and_wildcards(self) -> None:
        self.assertTrue(self.ok("==1.0", "1.0.0"))
        self.assertFalse(self.ok("==1.0", "1.0.1"))
        self.assertTrue(self.ok("==1.*", "1.0.1"))
        self.assertFalse(self.ok("==1.*", "2.0"))
        self.assertFalse(self.ok("!=1.*", "1.2"))
        self.assertTrue(self.ok("!=1.*", "2.0"))

    def test_arbitrary_equality(self) -> None:
        self.assertTrue(self.ok("===1.0", "1.0"))
        self.assertFalse(self.ok("===1.0", "1.0.1"))

    def test_ordered_comparisons(self) -> None:
        self.assertTrue(self.ok(">=1.0,<2", "1.5"))
        self.assertFalse(self.ok(">=1.0,<2", "2.0rc1"))
        self.assertTrue(self.ok("<=2.0", "2.0"))
        self.assertFalse(self.ok(">1.0", "1.0.post1"))
        self.assertTrue(self.ok(">1.0", "1.0.1"))
        self.assertFalse(self.ok("<2.0", "2.0rc1"))

    def test_empty_and_malformed_specifiers_rejected(self) -> None:
        for bad in ["", " ", ">=1.0,", ">=", "~>1.0", "*1.0"]:
            with self.subTest(bad=bad), self.assertRaises(VersionError):
                SpecifierSet.parse(bad)


class TestResolution(unittest.TestCase):
    def test_picks_highest_compatible_version(self) -> None:
        index = {"lib": {"1.0": {}, "1.5": {}, "2.0": {}}}
        pins = resolve(index, {"lib": "<2"}).pins
        self.assertEqual(str(pins["lib"]), "1.5")

    def test_transitive_dependencies_are_resolved(self) -> None:
        index = {
            "app": {"1.0": {"lib": ">=1.0"}},
            "lib": {"1.0": {"core": "<2"}, "2.0": {"core": ">=2"}},
            "core": {"1.5": {}, "2.0": {}},
        }
        pins = resolve(index, {"app": ">=1.0"}).pins
        self.assertEqual(str(pins["lib"]), "2.0")
        self.assertEqual(str(pins["core"]), "2.0")

    def test_diamond_conflict_backtracks(self) -> None:
        index = {
            "app": {"1.0": {"left": ">=1.0", "right": ">=1.0"}},
            "left": {"2.0": {"base": ">=2.0"}, "1.0": {"base": ">=1.0"}},
            "right": {"2.0": {"base": "==1.5"}, "1.0": {"base": ">=1.0"}},
            "base": {"1.5": {}, "2.0": {}},
        }
        pins = resolve(index, {"app": ">=1.0"}).pins
        self.assertEqual(str(pins["left"]), "2.0")
        self.assertEqual(str(pins["right"]), "1.0")
        self.assertEqual(str(pins["base"]), "2.0")
        self.assertEqual(list(pins), ["app", "base", "left", "right"])

    def test_unsatisfiable_reports_explanation(self) -> None:
        index = {"base": {"1.0": {}}}
        with self.assertRaises(ResolutionError) as ctx:
            resolve(index, {"base": ">=2.0"})
        self.assertIn("base", ctx.exception.explanation)
        self.assertIn(">=2.0", ctx.exception.explanation)

    def test_unknown_package_is_unsatisfiable(self) -> None:
        with self.assertRaises(ResolutionError) as ctx:
            resolve({}, {"ghost": ">=1"})
        self.assertIn("no published versions", ctx.exception.explanation)

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve({}, {"": ">=1"})
        with self.assertRaises(VersionError):
            resolve({}, {"a": ""})


LOCK = (
    "# pinned\n"
    "alpha==1.0 \\\n"
    "    --hash=sha256:bb\n"
    "    --hash=sha256:aa\n"
    "Beta_Pkg==2.0\n"
)


class TestLockfileParsing(unittest.TestCase):
    def test_parses_pins_with_sorted_hashes(self) -> None:
        pins = parse_lockfile(LOCK)
        self.assertEqual(set(pins), {"alpha", "beta-pkg"})
        self.assertEqual(pins["alpha"].version, "1.0")
        self.assertEqual(pins["alpha"].hashes, ("aa", "bb"))
        self.assertEqual(pins["beta-pkg"].name, "Beta_Pkg")
        self.assertEqual(pins["beta-pkg"].hashes, ())

    def test_malformed_lines_rejected(self) -> None:
        cases = [
            "a>=1.0\n",
            "--hash=sha256:aa\n",
            "a==1.0 --hash=md5\n",
            "a==1.0\na==2.0\n",
            "a==nope\n",
        ]
        for text in cases:
            with self.subTest(text=text), self.assertRaises(LockfileError):
                parse_lockfile(text)

    def test_empty_text_gives_no_pins(self) -> None:
        self.assertEqual(parse_lockfile(""), {})
        self.assertEqual(parse_lockfile("# only comments\n\n"), {})

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(LockfileError):
            parse_lockfile(None)  # type: ignore[arg-type]


def pin(name: str, version: str, *hashes: str) -> LockedPin:
    return LockedPin(name, version, tuple(hashes))


class TestReconcile(unittest.TestCase):
    def setUp(self) -> None:
        self.current = {
            "a": pin("a", "1.0"),
            "b": pin("b", "2.0"),
            "c": pin("c", "3.0", "aa"),
            "d": pin("d", "1.0"),
        }
        self.desired = {
            "a": pin("a", "1.1"),
            "b": pin("b", "1.0"),
            "c": pin("c", "3.0", "bb"),
            "e": pin("e", "5.0"),
        }

    def test_classifies_each_kind(self) -> None:
        report = reconcile(self.current, self.desired)
        summary = [(e.name, e.kind) for e in report.entries]
        self.assertEqual(
            summary,
            [
                ("a", "upgraded"),
                ("b", "downgraded"),
                ("c", "hash_mismatch"),
                ("d", "removed"),
                ("e", "added"),
            ],
        )
        self.assertTrue(report.has_drift)
        self.assertEqual(len(report.by_kind("added")), 1)

    def test_hash_mismatch_keeps_version(self) -> None:
        entry = reconcile(self.current, self.desired).by_kind("hash_mismatch")[0]
        self.assertEqual(entry.old_version, "3.0")
        self.assertEqual(entry.new_version, "3.0")
        self.assertEqual(entry.old_hashes, ("aa",))
        self.assertEqual(entry.new_hashes, ("bb",))

    def test_identical_pins_have_no_drift(self) -> None:
        same = {"a": pin("a", "1.0", "aa")}
        report = reconcile(same, dict(same))
        self.assertFalse(report.has_drift)
        self.assertEqual(report.entries, ())

    def test_unknown_kind_rejected(self) -> None:
        with self.assertRaises(ValueError):
            reconcile({}, {}).by_kind("renamed")

    def test_invalid_pin_rejected(self) -> None:
        with self.assertRaises(LockfileError):
            LockedPin("", "1.0")
        with self.assertRaises(LockfileError):
            LockedPin("x", "not-a-version")


class TestReportFormatting(unittest.TestCase):
    def setUp(self) -> None:
        self.report = reconcile(
            {"zeta": pin("zeta", "1.0"), "alpha": pin("alpha", "2.0")},
            {"zeta": pin("zeta", "1.1"), "Mid_Pkg": pin("Mid_Pkg", "0.1")},
        )

    def test_markdown_sorted_by_name(self) -> None:
        expected = (
            "# Lockfile drift report\n"
            "\n"
            "| Package | Change | Old | New |\n"
            "| --- | --- | --- | --- |\n"
            "| alpha | removed | 2.0 | - |\n"
            "| Mid_Pkg | added | - | 0.1 |\n"
            "| zeta | upgraded | 1.0 | 1.1 |\n"
        )
        self.assertEqual(render_markdown(self.report), expected)

    def test_markdown_without_drift(self) -> None:
        text = render_markdown(reconcile({}, {}))
        self.assertIn("No drift detected.", text)
        self.assertNotIn("|", text)

    def test_json_sorted_and_structured(self) -> None:
        payload = json.loads(render_json(self.report))
        self.assertTrue(payload["has_drift"])
        names = [entry["name"] for entry in payload["entries"]]
        self.assertEqual(names, ["alpha", "Mid_Pkg", "zeta"])
        zeta = payload["entries"][2]
        self.assertEqual(zeta["kind"], "upgraded")
        self.assertEqual(zeta["old_version"], "1.0")
        self.assertEqual(zeta["new_version"], "1.1")

    def test_rendering_is_deterministic(self) -> None:
        self.assertEqual(render_json(self.report), render_json(self.report))
        self.assertEqual(render_markdown(self.report), render_markdown(self.report))


if __name__ == "__main__":
    unittest.main()
