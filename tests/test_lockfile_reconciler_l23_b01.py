import json
import unittest

from repo_ready.lockfile_reconciler_l23_b01 import (
    LockfileError,
    LockPin,
    parse_lockfile,
    reconcile,
    render_json,
    render_markdown,
)
from repo_ready.semver_solver_l23_b01 import (
    ResolutionError,
    Specifier,
    normalize_name,
    parse_requirement,
    parse_specifier_set,
    parse_version,
    resolve,
)


class TestVersionParsing(unittest.TestCase):
    def test_ordering_of_pre_final_and_post(self) -> None:
        ordered = ["1.0.dev1", "1.0a1", "1.0b2", "1.0rc1", "1.0", "1.0.post1", "1.1"]
        versions = [parse_version(text) for text in ordered]
        self.assertEqual(sorted(versions), versions)

    def test_trailing_zeros_are_equal(self) -> None:
        self.assertEqual(parse_version("1.0"), parse_version("1.0.0"))

    def test_epoch_dominates_release(self) -> None:
        self.assertLess(parse_version("2.0"), parse_version("1!1.0"))

    def test_numeric_release_ordering(self) -> None:
        self.assertGreater(parse_version("1.10"), parse_version("1.9"))

    def test_empty_version_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_version("   ")

    def test_malformed_version_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_version("not-a-version")


class TestSpecifiers(unittest.TestCase):
    def test_compatible_release_two_components(self) -> None:
        (spec,) = parse_specifier_set("~=2.2")
        self.assertTrue(spec.contains(parse_version("2.2")))
        self.assertTrue(spec.contains(parse_version("2.9")))
        self.assertFalse(spec.contains(parse_version("2.1")))
        self.assertFalse(spec.contains(parse_version("3.0")))

    def test_compatible_release_three_components(self) -> None:
        (spec,) = parse_specifier_set("~=1.4.5")
        self.assertTrue(spec.contains(parse_version("1.4.9")))
        self.assertFalse(spec.contains(parse_version("1.5")))
        self.assertFalse(spec.contains(parse_version("1.4.4")))

    def test_compatible_release_needs_two_components(self) -> None:
        with self.assertRaises(ValueError):
            parse_specifier_set("~=1")

    def test_wildcard_prefix_match(self) -> None:
        (spec,) = parse_specifier_set("==1.*")
        self.assertTrue(spec.contains(parse_version("1.7")))
        self.assertFalse(spec.contains(parse_version("2.0")))

    def test_wildcard_with_ordering_operator_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_specifier_set(">=1.*")

    def test_comma_separated_clauses_all_apply(self) -> None:
        specs = parse_specifier_set(">=1.0, <2")
        self.assertEqual(specs, (Specifier(">=", "1.0"), Specifier("<", "2")))
        self.assertFalse(all(s.contains(parse_version("2.0")) for s in specs))

    def test_any_version_forms(self) -> None:
        self.assertEqual(parse_specifier_set(""), ())
        self.assertEqual(parse_specifier_set("*"), ())

    def test_empty_clause_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_specifier_set(">=1.0,")

    def test_not_equal_excludes_version(self) -> None:
        (spec,) = parse_specifier_set("!=1.5")
        self.assertFalse(spec.contains(parse_version("1.5")))
        self.assertTrue(spec.contains(parse_version("1.6")))


class TestRequirements(unittest.TestCase):
    def test_name_normalisation(self) -> None:
        self.assertEqual(normalize_name("Foo.Bar_baz"), "foo-bar-baz")

    def test_requirement_with_extras_and_marker(self) -> None:
        req = parse_requirement('Foo_Bar[extra] >=1.0; python_version > "3"')
        self.assertEqual(req.name, "foo-bar")
        self.assertEqual(req.specifiers, (Specifier(">=", "1.0"),))

    def test_empty_name_rejected(self) -> None:
        with self.assertRaises(ValueError):
            normalize_name("  ")


class TestResolution(unittest.TestCase):
    def test_highest_compatible_version_selected(self) -> None:
        index = {
            "app": {"1.0": {"lib": ">=1,<3"}},
            "lib": {"1.0": {}, "2.0": {}, "3.0": {}},
        }
        self.assertEqual(
            {k: str(v) for k, v in resolve(["app"], index).items()},
            {"app": "1.0", "lib": "2.0"},
        )

    def test_diamond_conflict_backtracks(self) -> None:
        index = {
            "app": {"1.0": {"left": "*", "right": "*"}},
            "left": {"2.0": {"shared": ">=2"}, "1.0": {"shared": ">=1,<2"}},
            "right": {"1.0": {"shared": "<2"}},
            "shared": {"2.0": {}, "1.5": {}},
        }
        result = resolve(["app"], index)
        self.assertEqual(
            {k: str(v) for k, v in result.items()},
            {"app": "1.0", "left": "1.0", "right": "1.0", "shared": "1.5"},
        )

    def test_unsatisfiable_reports_conflict(self) -> None:
        index = {
            "a": {"1.0": {"b": "==2"}},
            "b": {"1.0": {}},
        }
        with self.assertRaises(ResolutionError) as ctx:
            resolve(["a"], index)
        self.assertIn("a==1.0 requires b==2 but no version of b matches", str(ctx.exception))

    def test_missing_package_reported(self) -> None:
        with self.assertRaises(ResolutionError) as ctx:
            resolve(["ghost"], {})
        self.assertIn("no versions of ghost exist", str(ctx.exception))

    def test_empty_roots_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve([], {})

    def test_string_roots_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve("app", {})


LOCK_TEXT = """\
# comment line
Pytest_Plugin==1.2.0 --hash=sha256:aaa \\
    --hash=sha256:bbb
simple==0.1 --hash=sha256:ccc
"""


class TestLockfileParsing(unittest.TestCase):
    def test_parse_pins_with_hashes_and_continuation(self) -> None:
        pins = parse_lockfile(LOCK_TEXT)
        self.assertEqual(sorted(pins), ["pytest-plugin", "simple"])
        self.assertEqual(pins["pytest-plugin"].version, "1.2.0")
        self.assertEqual(pins["pytest-plugin"].hashes, ("sha256:aaa", "sha256:bbb"))
        self.assertEqual(pins["simple"].hashes, ("sha256:ccc",))

    def test_empty_text_yields_no_pins(self) -> None:
        self.assertEqual(parse_lockfile(""), {})

    def test_range_pin_rejected(self) -> None:
        with self.assertRaises(LockfileError):
            parse_lockfile("foo>=1.0\n")

    def test_duplicate_pin_rejected(self) -> None:
        with self.assertRaises(LockfileError):
            parse_lockfile("foo==1.0\nFOO==1.0\n")

    def test_unsupported_hash_rejected(self) -> None:
        with self.assertRaises(LockfileError):
            parse_lockfile("foo==1.0 --hash=md5:abc\n")


class TestReconcile(unittest.TestCase):
    def setUp(self) -> None:
        self.baseline = {
            "alpha": LockPin("alpha", "1.0", ("sha256:h1",)),
            "beta": LockPin("beta", "2.0"),
            "gamma": LockPin("gamma", "1.0", ("sha256:h1",)),
        }
        self.current = {
            "alpha": LockPin("alpha", "1.1", ("sha256:h2",)),
            "beta": LockPin("beta", "1.5"),
            "delta": LockPin("delta", "1.0"),
        }

    def test_classification(self) -> None:
        report = reconcile(self.baseline, self.current)
        kinds = [(e.name, e.kind) for e in report.entries]
        self.assertEqual(
            kinds,
            [
                ("alpha", "upgraded"),
                ("beta", "downgraded"),
                ("delta", "added"),
                ("gamma", "removed"),
            ],
        )
        self.assertTrue(report.has_drift)

    def test_hash_mismatch_detected_on_same_version(self) -> None:
        base = {"pkg": LockPin("pkg", "1.0", ("sha256:aa",))}
        cur = {"pkg": LockPin("pkg", "1.0", ("sha256:bb",))}
        report = reconcile(base, cur)
        self.assertEqual([e.kind for e in report.entries], ["hash-mismatch"])
        self.assertEqual(report.entries[0].old_hashes, ("sha256:aa",))
        self.assertEqual(report.entries[0].new_hashes, ("sha256:bb",))

    def test_identical_pins_have_no_drift(self) -> None:
        report = reconcile(self.baseline, dict(self.baseline))
        self.assertFalse(report.has_drift)
        self.assertEqual(report.entries, ())

    def test_upgrade_uses_pep440_ordering(self) -> None:
        report = reconcile({"x": LockPin("x", "1.9")}, {"x": LockPin("x", "1.10")})
        self.assertEqual(report.entries[0].kind, "upgraded")


class TestReportFormatting(unittest.TestCase):
    def setUp(self) -> None:
        self.report = reconcile(
            {
                "alpha": LockPin("alpha", "1.0"),
                "beta": LockPin("beta", "2.0"),
                "gamma": LockPin("gamma", "1.0"),
            },
            {
                "alpha": LockPin("alpha", "1.1"),
                "beta": LockPin("beta", "1.5"),
                "delta": LockPin("delta", "1.0"),
            },
        )

    def test_markdown_exact_output(self) -> None:
        expected = (
            "# Lockfile drift report\n"
            "\n"
            "| Package | Change | Old | New |\n"
            "| --- | --- | --- | --- |\n"
            "| alpha | upgraded | 1.0 | 1.1 |\n"
            "| beta | downgraded | 2.0 | 1.5 |\n"
            "| delta | added | - | 1.0 |\n"
            "| gamma | removed | 1.0 | - |\n"
        )
        self.assertEqual(render_markdown(self.report), expected)

    def test_markdown_without_drift(self) -> None:
        empty = reconcile({}, {})
        self.assertEqual(render_markdown(empty), "# Lockfile drift report\n\nNo drift detected.\n")

    def test_json_is_sorted_and_complete(self) -> None:
        payload = json.loads(render_json(self.report))
        self.assertTrue(payload["has_drift"])
        self.assertEqual(
            [entry["name"] for entry in payload["entries"]],
            ["alpha", "beta", "delta", "gamma"],
        )
        self.assertEqual(payload["entries"][2]["kind"], "added")
        self.assertIsNone(payload["entries"][2]["old_version"])

    def test_json_rendering_is_deterministic(self) -> None:
        self.assertEqual(render_json(self.report), render_json(self.report))


if __name__ == "__main__":
    unittest.main()
