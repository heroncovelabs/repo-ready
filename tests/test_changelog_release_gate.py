import copy
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.changelog_release_gate import (
    DUPLICATE_CHANGE,
    MALFORMED_CHANGE,
    MALFORMED_ENTRY,
    MISSING_ENTRY,
    RULES,
    UNKNOWN_CHANGE,
    GateFinding,
    evaluateChangelogReleaseGate,
)


def _change(change_id, **extra):
    return {"id": change_id, **extra}


def _entry(*refs, section="Added", summary="Something useful"):
    return {"section": section, "summary": summary, "changes": list(refs)}


def _rules(findings):
    return [finding.rule for finding in findings]


class TestHappyPath(unittest.TestCase):
    def test_every_change_covered_passes(self) -> None:
        changes = [_change("PR-1"), _change("PR-2"), _change("PR-3")]
        entries = [_entry("PR-1", "PR-2"), _entry("PR-3", section="Fixed")]
        self.assertEqual(evaluateChangelogReleaseGate(changes, entries), [])

    def test_empty_release_passes(self) -> None:
        self.assertEqual(evaluateChangelogReleaseGate([], []), [])

    def test_tuples_are_accepted(self) -> None:
        self.assertEqual(evaluateChangelogReleaseGate((_change("PR-1"),), (_entry("PR-1"),)), [])

    def test_every_section_is_accepted(self) -> None:
        sections = ["Added", "Changed", "Deprecated", "Removed", "Fixed", "Security"]
        changes = [_change(f"PR-{index}") for index in range(len(sections))]
        entries = [_entry(f"PR-{index}", section=section) for index, section in enumerate(sections)]
        self.assertEqual(evaluateChangelogReleaseGate(changes, entries), [])

    def test_ids_are_matched_after_stripping_whitespace(self) -> None:
        self.assertEqual(evaluateChangelogReleaseGate([_change(" PR-1 ")], [_entry("PR-1  ")]), [])

    def test_change_covered_by_several_entries_passes(self) -> None:
        entries = [_entry("PR-1"), _entry("PR-1", section="Security")]
        self.assertEqual(evaluateChangelogReleaseGate([_change("PR-1")], entries), [])

    def test_skipped_change_needs_no_entry(self) -> None:
        changes = [_change("PR-1"), _change("PR-2", skip_changelog=True)]
        self.assertEqual(evaluateChangelogReleaseGate(changes, [_entry("PR-1")]), [])

    def test_skipped_change_may_still_be_referenced(self) -> None:
        changes = [_change("PR-1", skip_changelog=True)]
        self.assertEqual(evaluateChangelogReleaseGate(changes, [_entry("PR-1")]), [])


class TestMissingEntries(unittest.TestCase):
    def test_uncovered_change_is_reported(self) -> None:
        findings = evaluateChangelogReleaseGate([_change("PR-1"), _change("PR-2")], [_entry("PR-1")])
        self.assertEqual(
            findings,
            [GateFinding(MISSING_ENTRY, "PR-2", "entries", "change 'PR-2' has no changelog entry")],
        )

    def test_missing_entries_keep_inventory_order(self) -> None:
        changes = [_change("PR-9"), _change("PR-1"), _change("PR-5")]
        findings = evaluateChangelogReleaseGate(changes, [])
        self.assertEqual([finding.subject for finding in findings], ["PR-9", "PR-1", "PR-5"])

    def test_explicit_false_skip_still_requires_entry(self) -> None:
        findings = evaluateChangelogReleaseGate([_change("PR-1", skip_changelog=False)], [])
        self.assertEqual(_rules(findings), [MISSING_ENTRY])

    def test_ids_are_case_sensitive(self) -> None:
        findings = evaluateChangelogReleaseGate([_change("PR-1")], [_entry("pr-1")])
        self.assertEqual(_rules(findings), [UNKNOWN_CHANGE, MISSING_ENTRY])


class TestMalformedEntries(unittest.TestCase):
    def test_non_mapping_entry(self) -> None:
        findings = evaluateChangelogReleaseGate([], ["- Added PR-1"])
        self.assertEqual(
            findings,
            [GateFinding(MALFORMED_ENTRY, "entries[0]", "entries[0]", "entries[0] must be a mapping")],
        )

    def test_unknown_section(self) -> None:
        findings = evaluateChangelogReleaseGate([_change("PR-1")], [_entry("PR-1", section="added")])
        self.assertEqual(_rules(findings), [MALFORMED_ENTRY, MISSING_ENTRY])
        self.assertEqual(findings[0].field, "entries[0].section")

    def test_blank_summary(self) -> None:
        for summary in ("", "   ", None, 7):
            with self.subTest(summary=summary):
                findings = evaluateChangelogReleaseGate([], [_entry("PR-1", summary=summary)])
                self.assertEqual([finding.field for finding in findings], ["entries[0].summary"])

    def test_bad_change_references(self) -> None:
        for refs in (None, [], "PR-1", ["PR-1", ""], ["PR-1", 3]):
            with self.subTest(refs=refs):
                entry = {"section": "Fixed", "summary": "Fix", "changes": refs}
                findings = evaluateChangelogReleaseGate([], [entry])
                self.assertEqual([finding.field for finding in findings], ["entries[0].changes"])

    def test_malformed_entry_does_not_cover_its_changes(self) -> None:
        entry = _entry("PR-1", summary="")
        findings = evaluateChangelogReleaseGate([_change("PR-1")], [entry])
        self.assertEqual(_rules(findings), [MALFORMED_ENTRY, MISSING_ENTRY])

    def test_every_problem_of_an_entry_is_reported(self) -> None:
        findings = evaluateChangelogReleaseGate([], [{}])
        self.assertEqual(
            [finding.field for finding in findings],
            ["entries[0].section", "entries[0].summary", "entries[0].changes"],
        )
        self.assertTrue(all(finding.subject == "entries[0]" for finding in findings))

    def test_unknown_reference(self) -> None:
        findings = evaluateChangelogReleaseGate([_change("PR-1")], [_entry("PR-1", "PR-404")])
        self.assertEqual(
            findings,
            [
                GateFinding(
                    UNKNOWN_CHANGE,
                    "entries[0]",
                    "entries[0].changes[1]",
                    "entries[0] references unknown change 'PR-404'",
                )
            ],
        )


class TestMalformedChanges(unittest.TestCase):
    def test_non_mapping_change(self) -> None:
        findings = evaluateChangelogReleaseGate(["PR-1"], [])
        self.assertEqual(
            findings,
            [GateFinding(MALFORMED_CHANGE, "changes[0]", "changes[0]", "changes[0] must be a mapping")],
        )

    def test_blank_or_missing_id(self) -> None:
        for change in ({}, {"id": ""}, {"id": "  "}, {"id": 12}):
            with self.subTest(change=change):
                findings = evaluateChangelogReleaseGate([change], [])
                self.assertEqual(_rules(findings), [MALFORMED_CHANGE])
                self.assertEqual(findings[0].field, "changes[0].id")

    def test_reference_to_malformed_change_is_unknown(self) -> None:
        findings = evaluateChangelogReleaseGate([{"id": 12}], [_entry("12")])
        self.assertEqual(_rules(findings), [MALFORMED_CHANGE, UNKNOWN_CHANGE])

    def test_non_boolean_skip_is_malformed_and_still_required(self) -> None:
        findings = evaluateChangelogReleaseGate([_change("PR-1", skip_changelog="yes")], [])
        self.assertEqual(_rules(findings), [MALFORMED_CHANGE, MISSING_ENTRY])
        self.assertEqual(findings[0].subject, "PR-1")
        self.assertEqual(findings[0].field, "changes[0].skip_changelog")

    def test_duplicate_change_reported_once_per_repeat(self) -> None:
        changes = [_change("PR-1"), _change("PR-1"), _change(" PR-1")]
        findings = evaluateChangelogReleaseGate(changes, [])
        self.assertEqual(_rules(findings), [DUPLICATE_CHANGE, DUPLICATE_CHANGE, MISSING_ENTRY])
        self.assertEqual([finding.field for finding in findings[:2]], ["changes[1].id", "changes[2].id"])


class TestInputValidation(unittest.TestCase):
    def test_non_sequence_inputs_raise(self) -> None:
        for changes, entries in (
            ("PR-1", []),
            ({"id": "PR-1"}, []),
            ([], None),
            ([], {"section": "Added"}),
        ):
            with self.subTest(changes=changes, entries=entries):
                with self.assertRaises(TypeError):
                    evaluateChangelogReleaseGate(changes, entries)


class TestDeterminism(unittest.TestCase):
    def setUp(self) -> None:
        self.changes = [
            _change("PR-3"),
            "bogus",
            _change("PR-1"),
            _change("PR-1"),
            _change("PR-2", skip_changelog=True),
        ]
        self.entries = [
            _entry("PR-404"),
            _entry("PR-3", section="Nope"),
            _entry("PR-1"),
        ]

    def test_findings_are_sorted_by_rule_order(self) -> None:
        findings = evaluateChangelogReleaseGate(self.changes, self.entries)
        self.assertEqual(
            _rules(findings),
            [MALFORMED_CHANGE, DUPLICATE_CHANGE, MALFORMED_ENTRY, UNKNOWN_CHANGE, MISSING_ENTRY],
        )
        orders = [RULES.index(rule) for rule in _rules(findings)]
        self.assertEqual(orders, sorted(orders))

    def test_repeated_calls_are_identical(self) -> None:
        first = evaluateChangelogReleaseGate(self.changes, self.entries)
        second = evaluateChangelogReleaseGate(copy.deepcopy(self.changes), copy.deepcopy(self.entries))
        self.assertEqual(first, second)

    def test_inputs_are_not_mutated(self) -> None:
        changes, entries = copy.deepcopy(self.changes), copy.deepcopy(self.entries)
        evaluateChangelogReleaseGate(changes, entries)
        self.assertEqual(changes, self.changes)
        self.assertEqual(entries, self.entries)


class TestGateFinding(unittest.TestCase):
    def test_is_frozen(self) -> None:
        finding = GateFinding(MISSING_ENTRY, "PR-1", "entries", "msg")
        with self.assertRaises(FrozenInstanceError):
            finding.rule = MALFORMED_ENTRY  # type: ignore[misc]

    def test_to_dict(self) -> None:
        finding = GateFinding(MISSING_ENTRY, "PR-1", "entries", "msg")
        self.assertEqual(
            finding.to_dict(),
            {"rule": MISSING_ENTRY, "subject": "PR-1", "field": "entries", "message": "msg"},
        )


if __name__ == "__main__":
    unittest.main()
