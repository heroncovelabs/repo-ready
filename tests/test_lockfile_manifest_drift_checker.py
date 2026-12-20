import dataclasses
import unittest

from repo_ready.lockfile_manifest_drift_checker import (
    LockEntry,
    LockfileDrift,
    PinChange,
    checkLockfileDrift,
)

BEFORE = """\
# Hash-pinned lock
iniconfig==2.3.0 --hash=sha256:aaaa
packaging==26.3 --hash=sha256:bbbb
pluggy==1.6.0 \\
    --hash=sha256:cccc
"""

AFTER = """\
# Hash-pinned lock
iniconfig==2.3.0 --hash=sha256:aaaa
packaging==26.4 --hash=sha256:dddd
pytest>=9.0  # loosely declared
"""


class TestLockEntry(unittest.TestCase):
    def test_exact_pins(self) -> None:
        self.assertEqual(LockEntry("a", "==1.2.3").version, "1.2.3")
        self.assertEqual(LockEntry("a", "===1.0-custom").version, "1.0-custom")
        self.assertTrue(LockEntry("a", "==1.2.3").pinned)

    def test_non_exact_specifiers_are_unpinned(self) -> None:
        for spec in ("", ">=1.0", "==1.*", "==1.0,<2", "~=1.2", "!=1.0", "==", "@https://x/a.whl"):
            with self.subTest(spec=spec):
                self.assertFalse(LockEntry("a", spec).pinned)
                self.assertIsNone(LockEntry("a", spec).version)


class TestLockfileDrift(unittest.TestCase):
    def test_empty_drift(self) -> None:
        drift = LockfileDrift()
        self.assertFalse(drift.has_drift)
        self.assertEqual(
            drift.to_dict(), {"added": [], "removed": [], "changed": [], "unpinned": []}
        )

    def test_unpinned_alone_is_not_drift(self) -> None:
        self.assertFalse(LockfileDrift(unpinned=(LockEntry("a", ""),)).has_drift)

    def test_each_category_is_drift(self) -> None:
        entry = LockEntry("a", "==1")
        self.assertTrue(LockfileDrift(added=(entry,)).has_drift)
        self.assertTrue(LockfileDrift(removed=(entry,)).has_drift)
        self.assertTrue(LockfileDrift(changed=(PinChange("a", "==1", "==2"),)).has_drift)

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            LockfileDrift().added = ()  # type: ignore[misc]


class TestCheckLockfileDriftText(unittest.TestCase):
    def test_happy_path(self) -> None:
        drift = checkLockfileDrift(BEFORE, AFTER)
        self.assertEqual(drift.added, (LockEntry("pytest", ">=9.0"),))
        self.assertEqual(drift.removed, (LockEntry("pluggy", "==1.6.0"),))
        self.assertEqual(drift.changed, (PinChange("packaging", "==26.3", "==26.4"),))
        self.assertEqual(drift.unpinned, (LockEntry("pytest", ">=9.0"),))
        self.assertTrue(drift.has_drift)

    def test_to_dict(self) -> None:
        self.assertEqual(
            checkLockfileDrift(BEFORE, AFTER).to_dict(),
            {
                "added": [{"name": "pytest", "spec": ">=9.0"}],
                "removed": [{"name": "pluggy", "spec": "==1.6.0"}],
                "changed": [{"name": "packaging", "before": "==26.3", "after": "==26.4"}],
                "unpinned": [{"name": "pytest", "spec": ">=9.0"}],
            },
        )

    def test_identical_snapshots_have_no_drift(self) -> None:
        self.assertEqual(checkLockfileDrift(BEFORE, BEFORE), LockfileDrift())

    def test_empty_snapshots(self) -> None:
        self.assertEqual(checkLockfileDrift("", ""), LockfileDrift())
        drift = checkLockfileDrift("", "a==1\n")
        self.assertEqual(drift.added, (LockEntry("a", "==1"),))
        drift = checkLockfileDrift("a==1\n", "")
        self.assertEqual(drift.removed, (LockEntry("a", "==1"),))

    def test_skips_comments_blank_lines_and_options(self) -> None:
        text = "\n".join(
            [
                "",
                "   # comment",
                "-r base.txt",
                "--index-url https://example.invalid/simple",
                "-e ./local",
                "a==1  # trailing comment",
            ]
        )
        drift = checkLockfileDrift("", text)
        self.assertEqual(drift.added, (LockEntry("a", "==1"),))

    def test_ignores_extras_markers_and_whitespace(self) -> None:
        before = "requests[socks] == 2.31.0 ; python_version >= '3.8'\n"
        after = "requests==2.31.0\n"
        self.assertEqual(checkLockfileDrift(before, after), LockfileDrift())

    def test_backslash_continuations(self) -> None:
        text = "a==1 \\\n    --hash=sha256:aa \\\n    --hash=sha256:bb\nb==2\n"
        drift = checkLockfileDrift("", text)
        self.assertEqual(drift.added, (LockEntry("a", "==1"), LockEntry("b", "==2")))

    def test_url_requirement_is_unpinned(self) -> None:
        drift = checkLockfileDrift("", "pkg @ https://example.invalid/pkg-1.0.whl#egg=pkg\n")
        expected = LockEntry("pkg", "@https://example.invalid/pkg-1.0.whl#egg=pkg")
        self.assertEqual(drift.unpinned, (expected,))

    def test_bare_name_is_unpinned(self) -> None:
        drift = checkLockfileDrift("", "pytest\n")
        self.assertEqual(drift.unpinned, (LockEntry("pytest", ""),))

    def test_pin_loosened_is_changed_and_unpinned(self) -> None:
        drift = checkLockfileDrift("a==1\n", "a>=1\n")
        self.assertEqual(drift.changed, (PinChange("a", "==1", ">=1"),))
        self.assertEqual(drift.unpinned, (LockEntry("a", ">=1"),))

    def test_unpinned_in_before_only_is_not_reported(self) -> None:
        drift = checkLockfileDrift("a>=1\n", "a==1\n")
        self.assertEqual(drift.unpinned, ())
        self.assertEqual(drift.changed, (PinChange("a", ">=1", "==1"),))

    def test_names_are_normalized(self) -> None:
        drift = checkLockfileDrift("Typing_Extensions==4.0\n", "typing.extensions==4.1\n")
        self.assertEqual(drift.added, ())
        self.assertEqual(drift.removed, ())
        self.assertEqual(drift.changed, (PinChange("typing.extensions", "==4.0", "==4.1"),))

    def test_output_is_sorted_regardless_of_input_order(self) -> None:
        drift = checkLockfileDrift("", "zeta>=1\nAlpha\nmid==2\n")
        self.assertEqual([entry.name for entry in drift.added], ["Alpha", "mid", "zeta"])
        self.assertEqual([entry.name for entry in drift.unpinned], ["Alpha", "zeta"])

    def test_is_deterministic(self) -> None:
        self.assertEqual(checkLockfileDrift(BEFORE, AFTER), checkLockfileDrift(BEFORE, AFTER))

    def test_identical_duplicates_are_allowed(self) -> None:
        drift = checkLockfileDrift("", "a==1\nA==1\n")
        self.assertEqual(drift.added, (LockEntry("a", "==1"),))

    def test_conflicting_duplicates_raise(self) -> None:
        with self.assertRaisesRegex(ValueError, r"after line 2: 'A' is declared as both"):
            checkLockfileDrift("", "a==1\nA==2\n")

    def test_unparseable_line_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, r"before line 2: cannot parse"):
            checkLockfileDrift("a==1\n!!bad\n", "")


class TestCheckLockfileDriftMapping(unittest.TestCase):
    def test_bare_versions_are_exact_pins(self) -> None:
        drift = checkLockfileDrift({"a": "1.0", "b": "==2"}, {"a": "==1.0", "b": "2"})
        self.assertEqual(drift, LockfileDrift())

    def test_happy_path(self) -> None:
        drift = checkLockfileDrift(
            {"a": "1.0", "b": "2.0", "c": "3.0"},
            {"a": "1.0", "b": "2.1", "d": None, "e": ">= 5"},
        )
        self.assertEqual(drift.added, (LockEntry("d", ""), LockEntry("e", ">=5")))
        self.assertEqual(drift.removed, (LockEntry("c", "==3.0"),))
        self.assertEqual(drift.changed, (PinChange("b", "==2.0", "==2.1"),))
        self.assertEqual(drift.unpinned, (LockEntry("d", ""), LockEntry("e", ">=5")))

    def test_mixed_text_and_mapping(self) -> None:
        drift = checkLockfileDrift("a==1\n", {"a": "1"})
        self.assertEqual(drift, LockfileDrift())

    def test_conflicting_normalized_names_raise(self) -> None:
        with self.assertRaisesRegex(ValueError, "declared as both"):
            checkLockfileDrift({"Foo_Bar": "1", "foo-bar": "2"}, {})

    def test_invalid_name_raises(self) -> None:
        for name in ("", "-bad", "a b", 3):
            with self.subTest(name=name), self.assertRaises(ValueError):
                checkLockfileDrift({name: "1"}, {})

    def test_non_string_specifier_raises(self) -> None:
        with self.assertRaises(TypeError):
            checkLockfileDrift({"a": 1}, {})

    def test_unsupported_snapshot_type_raises(self) -> None:
        for snapshot in (None, 3, ["a==1"], b"a==1"):
            with self.subTest(snapshot=snapshot), self.assertRaisesRegex(TypeError, "after"):
                checkLockfileDrift({}, snapshot)


if __name__ == "__main__":
    unittest.main()
