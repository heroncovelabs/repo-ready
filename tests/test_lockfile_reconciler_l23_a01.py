import json
import unittest

from repo_ready.lockfile_reconciler_l23_a01 import (
    LockfileError,
    Pin,
    parse_lockfile,
    reconcile,
    render_json,
    render_markdown,
)
from repo_ready.semver_solver_l23_a01 import (
    InvalidSpecifier,
    InvalidVersion,
    ResolutionError,
    parse_specifiers,
    parse_version,
    resolve,
)


def allowed(spec: str, version: str) -> bool:
    return all(s.contains(parse_version(version)) for s in parse_specifiers(spec))


class TestVersionOrdering(unittest.TestCase):
    def test_trailing_zeros_are_equal(self) -> None:
        self.assertEqual(parse_version("1.0"), parse_version("1.0.0"))

    def test_pre_post_dev_ordering(self) -> None:
        self.assertLess(parse_version("1.0.dev1"), parse_version("1.0a1"))
        self.assertLess(parse_version("1.0a1"), parse_version("1.0b2"))
        self.assertLess(parse_version("1.0b2"), parse_version("1.0rc1"))
        self.assertLess(parse_version("1.0rc1"), parse_version("1.0"))
        self.assertLess(parse_version("1.0"), parse_version("1.0.post1"))

    def test_epoch_dominates(self) -> None:
        self.assertGreater(parse_version("1!0.1"), parse_version("99.0"))

    def test_aliases_and_prefix_v(self) -> None:
        self.assertEqual(parse_version("v1.0-beta.2"), parse_version("1.0b2"))
        self.assertEqual(parse_version("1.0-c1"), parse_version("1.0rc1"))

    def test_invalid_versions_raise(self) -> None:
        for bad in ("", "   ", "abc", "1.x", "1..2"):
            with self.subTest(bad=bad), self.assertRaises(InvalidVersion):
                parse_version(bad)


class TestSpecifiers(unittest.TestCase):
    def test_compatible_release_three_components(self) -> None:
        self.assertTrue(allowed("~=1.4.5", "1.4.5"))
        self.assertTrue(allowed("~=1.4.5", "1.4.9"))
        self.assertFalse(allowed("~=1.4.5", "1.4.4"))
        self.assertFalse(allowed("~=1.4.5", "1.5.0"))

    def test_compatible_release_two_components(self) -> None:
        self.assertTrue(allowed("~=2.2", "2.9"))
        self.assertFalse(allowed("~=2.2", "2.1"))
        self.assertFalse(allowed("~=2.2", "3.0"))

    def test_wildcard_prefix(self) -> None:
        self.assertTrue(allowed("==1.*", "1.9.3"))
        self.assertFalse(allowed("==1.*", "2.0"))
        self.assertFalse(allowed("!=1.*", "1.0"))
        self.assertTrue(allowed("!=1.*", "2.0"))

    def test_ordering_operators(self) -> None:
        self.assertTrue(allowed(">=1.2,<2", "1.2.0"))
        self.assertFalse(allowed(">=1.2,<2", "2.0"))
        self.assertTrue(allowed("<=1.2", "1.2"))
        self.assertFalse(allowed(">1.2", "1.2"))
        self.assertFalse(allowed("<1.2", "1.2"))
        self.assertTrue(allowed("!=1.2", "1.3"))

    def test_arbitrary_equality_is_textual(self) -> None:
        self.assertTrue(allowed("===1.0", "1.0"))
        self.assertFalse(allowed("===1.0", "1.0.0"))

    def test_empty_set_allows_everything(self) -> None:
        self.assertEqual(parse_specifiers("   "), ())
        self.assertTrue(allowed("", "0.0.1"))

    def test_malformed_specifiers_raise(self) -> None:
        for bad in ("1.0", ">=", "~=1", "~=1.*", ">=1.*", ">=1.0,", "==1.0.*a1"):
            with self.subTest(bad=bad), self.assertRaises(InvalidSpecifier):
                parse_specifiers(bad)


class TestResolution(unittest.TestCase):
    def test_selects_highest_compatible(self) -> None:
        index = {
            "app": {"1.0": {"lib": ">=1.0,<2"}, "2.0": {"lib": ">=2"}},
            "lib": {"1.5": {}, "2.0": {}, "1.0": {}},
        }
        result = resolve({"app": ""}, index)
        self.assertEqual(result.selected, {"app": "2.0", "lib": "2.0"})
        self.assertEqual(result["LIB"], "2.0")

    def test_diamond_conflict_backtracks(self) -> None:
        index = {
            "a": {"2.0": {"c": "==2.0"}, "1.0": {"c": "==1.0"}},
            "b": {"2.0": {"c": ">=3"}, "1.0": {"c": ">=1"}},
            "c": {"1.0": {}, "2.0": {}},
        }
        result = resolve({"a": "", "b": ""}, index)
        self.assertEqual(result.selected, {"a": "2.0", "b": "1.0", "c": "2.0"})

    def test_unsatisfiable_explains_conflict(self) -> None:
        index = {
            "a": {"1.0": {"c": "==1.0"}},
            "b": {"1.0": {"c": "==2.0"}},
            "c": {"1.0": {}, "2.0": {}},
        }
        with self.assertRaisesRegex(ResolutionError, "cannot satisfy c"):
            resolve({"a": "", "b": ""}, index)

    def test_unknown_package_is_unsatisfiable(self) -> None:
        with self.assertRaisesRegex(ResolutionError, "no versions of zzz"):
            resolve({"zzz": ""}, {})

    def test_empty_requirements_resolve_to_nothing(self) -> None:
        self.assertEqual(resolve({}, {}).selected, {})

    def test_blank_name_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve({" ": ""}, {})


LOCK_TEXT = """\
# comment
--index-url https://example.invalid/simple
Flask_Login==0.6.3 \\
    --hash=sha256:AAAA \\
    --hash=sha256:bbbb
requests==2.31.0 --hash=sha256:cccc
"""


class TestParseLockfile(unittest.TestCase):
    def test_parses_names_versions_and_hashes(self) -> None:
        pins = parse_lockfile(LOCK_TEXT)
        self.assertEqual(sorted(pins), ["flask-login", "requests"])
        self.assertEqual(
            pins["flask-login"],
            Pin("flask-login", "0.6.3", ("sha256:aaaa", "sha256:bbbb")),
        )
        self.assertEqual(pins["requests"], Pin("requests", "2.31.0", ("sha256:cccc",)))

    def test_empty_text_has_no_pins(self) -> None:
        self.assertEqual(parse_lockfile(""), {})

    def test_malformed_lines_raise(self) -> None:
        cases = {
            "requests==": "not a pinned",
            "--hash=sha256:ab\nfoo==1.0": "before any pin",
            "foo==1.0\nfoo==2.0": "duplicate",
            "foo==1..2": "invalid version",
            "foo==1.0 --hash=md5:zz": "malformed hash",
        }
        for text, fragment in cases.items():
            with self.subTest(text=text), self.assertRaisesRegex(LockfileError, fragment):
                parse_lockfile(text)


class TestReconcile(unittest.TestCase):
    def setUp(self) -> None:
        baseline = {
            "a": Pin("a", "1.0"),
            "b": Pin("b", "2.0"),
            "c": Pin("c", "3.0"),
            "d": Pin("d", "1.0", ("sha256:x",)),
            "e": Pin("e", "1.0"),
        }
        current = {
            "a": Pin("a", "1.1"),
            "b": Pin("b", "1.9"),
            "c": Pin("c", "3.0"),
            "d": Pin("d", "1.0", ("sha256:y",)),
            "f": Pin("f", "0.1"),
        }
        self.report = reconcile(baseline, current)

    def test_classifies_every_kind(self) -> None:
        kinds = {entry.name: entry.kind for entry in self.report.entries}
        self.assertEqual(
            kinds,
            {
                "a": "upgraded",
                "b": "downgraded",
                "d": "hash_mismatch",
                "e": "removed",
                "f": "added",
            },
        )
        self.assertTrue(self.report.has_drift)

    def test_entries_sorted_by_name(self) -> None:
        names = [entry.name for entry in self.report.entries]
        self.assertEqual(names, sorted(names))

    def test_hash_mismatch_records_both_hash_sets(self) -> None:
        (entry,) = self.report.of_kind("hash_mismatch")
        self.assertEqual(entry.old_hashes, ("sha256:x",))
        self.assertEqual(entry.new_hashes, ("sha256:y",))
        self.assertEqual((entry.old_version, entry.new_version), ("1.0", "1.0"))

    def test_identical_snapshots_have_no_drift(self) -> None:
        pins = {"a": Pin("a", "1.0", ("sha256:x",))}
        self.assertFalse(reconcile(pins, dict(pins)).has_drift)

    def test_prerelease_is_a_downgrade(self) -> None:
        report = reconcile({"a": Pin("a", "1.0")}, {"a": Pin("a", "1.0rc1")})
        self.assertEqual(report.of_kind("downgraded")[0].new_version, "1.0rc1")


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = reconcile(
            {"e": Pin("e", "1.0"), "a": Pin("a", "1.0"), "d": Pin("d", "1.0", ("sha256:x",))},
            {"f": Pin("f", "0.1"), "a": Pin("a", "1.1"), "d": Pin("d", "1.0", ("sha256:y",))},
        )

    def test_markdown_table_is_exact_and_sorted(self) -> None:
        expected = (
            "# Lockfile drift report\n\n"
            "| Package | Change | Old version | New version |\n"
            "| --- | --- | --- | --- |\n"
            "| a | upgraded | 1.0 | 1.1 |\n"
            "| d | hash_mismatch | 1.0 | 1.0 |\n"
            "| e | removed | 1.0 | - |\n"
            "| f | added | - | 0.1 |\n"
        )
        self.assertEqual(render_markdown(self.report), expected)

    def test_json_is_sorted_and_structured(self) -> None:
        data = json.loads(render_json(self.report))
        self.assertTrue(data["has_drift"])
        self.assertEqual([e["name"] for e in data["entries"]], ["a", "d", "e", "f"])
        self.assertEqual(
            data["entries"][0],
            {
                "name": "a",
                "kind": "upgraded",
                "old_version": "1.0",
                "new_version": "1.1",
                "old_hashes": [],
                "new_hashes": [],
            },
        )

    def test_rendering_is_deterministic(self) -> None:
        self.assertEqual(render_json(self.report), render_json(self.report))
        self.assertEqual(render_markdown(self.report), render_markdown(self.report))

    def test_empty_report_renders_no_drift(self) -> None:
        empty = reconcile({}, {})
        self.assertIn("No drift detected.", render_markdown(empty))
        data = json.loads(render_json(empty))
        self.assertFalse(data["has_drift"])
        self.assertEqual(data["entries"], [])


if __name__ == "__main__":
    unittest.main()
