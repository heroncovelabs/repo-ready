import dataclasses
import json
import unittest
from types import SimpleNamespace

from repo_ready.api_deprecation_scanner import (
    DeprecationRecord,
    scanApiDeprecations,
)

RECORD_KEYS = {"symbol", "replacement", "since", "removal_deadline"}


def scan(symbols):
    return scanApiDeprecations(symbols)


def as_tuples(records):
    return [
        (r.symbol, r.replacement, r.since, r.removal_deadline)
        for r in records
    ]


class TestHappyPaths(unittest.TestCase):
    def test_structured_fields_are_reported(self) -> None:
        records = scan(
            [
                {
                    "name": "pkg.legacy.dump",
                    "deprecated": True,
                    "replacement": "pkg.dump",
                    "since": "2.1",
                    "removal_deadline": "5.0",
                }
            ]
        )
        self.assertEqual(
            records,
            [
                DeprecationRecord(
                    symbol="pkg.legacy.dump",
                    replacement="pkg.dump",
                    since="2.1",
                    removal_deadline="5.0",
                )
            ],
        )

    def test_record_fields_are_optional(self) -> None:
        (record,) = scan([{"name": "pkg.old", "deprecated": True}])
        self.assertEqual(
            record,
            DeprecationRecord(
                symbol="pkg.old",
                replacement=None,
                since=None,
                removal_deadline=None,
            ),
        )

    def test_non_deprecated_symbols_are_skipped(self) -> None:
        records = scan(
            [
                {"name": "pkg.current"},
                {"name": "pkg.also_current", "replacement": None, "since": None},
                {"name": "pkg.deprecated", "since": "1.0"},
            ]
        )
        self.assertEqual(
            as_tuples(records), [("pkg.deprecated", None, "1.0", None)]
        )

    def test_explicit_marker_fields_each_trigger_a_record(self) -> None:
        cases = {
            "since": ("2.0", ("2.0", None, None)),
            "deprecated_since": ("3.1", ("3.1", None, None)),
            "since_version": ("v4.0", ("4.0", None, None)),
            "replacement": ("pkg.new", (None, "pkg.new", None)),
            "replaced_by": ("pkg.new", (None, "pkg.new", None)),
            "use_instead": ("pkg.new", (None, "pkg.new", None)),
            "removal_deadline": ("6.0", (None, None, "6.0")),
            "removed_in": ("6.0", (None, None, "6.0")),
            "sunset": ("2027-01-01", (None, None, "2027-01-01")),
        }
        for field, (value, expected) in cases.items():
            with self.subTest(field=field):
                records = scan([{"name": "pkg.old", field: value}])
                self.assertEqual(len(records), 1)
                record = records[0]
                self.assertEqual(
                    (record.since, record.replacement, record.removal_deadline),
                    expected,
                )

    def test_since_version_normalized_but_deadline_kept_verbatim(self) -> None:
        (record,) = scan(
            [{"name": "pkg.old", "since": "v2.0", "removed_in": "v4.0"}]
        )
        self.assertEqual(record.since, "2.0")
        self.assertEqual(record.removal_deadline, "4.0")

    def test_deadline_may_be_an_iso_date(self) -> None:
        (record,) = scan([{"name": "pkg.old", "removal_deadline": "2027-01-01"}])
        self.assertEqual(record.removal_deadline, "2027-01-01")

    def test_replacement_call_parentheses_are_stripped(self) -> None:
        (record,) = scan([{"name": "pkg.old", "replacement": "pkg.new()"}])
        self.assertEqual(record.replacement, "pkg.new")

    def test_since_and_deadline_fields_accept_numbers(self) -> None:
        (record,) = scan(
            [{"name": "pkg.old", "since": 2, "removed_in": 3.0}]
        )
        self.assertEqual(record.since, "2")
        self.assertEqual(record.removal_deadline, "3.0")


class TestFreeTextMarkers(unittest.TestCase):
    def test_since_and_replacement_from_a_sentence(self) -> None:
        (record,) = scan(
            [
                {
                    "name": "pkg.legacy.parse",
                    "deprecated": "Deprecated since 2.0. Use pkg.parse instead.",
                }
            ]
        )
        self.assertEqual(
            record,
            DeprecationRecord(
                symbol="pkg.legacy.parse",
                replacement="pkg.parse",
                since="2.0",
                removal_deadline=None,
            ),
        )

    def test_use_x_instead_of_y_names_x_pkg_not_of(self) -> None:
        (record,) = scan(
            [
                {
                    "name": "pkg.old",
                    "deprecated": "use pkg.new instead of pkg.old",
                }
            ]
        )
        self.assertEqual(record.replacement, "pkg.new")

    def test_removed_in_names_the_deadline(self) -> None:
        (record,) = scan(
            [
                {
                    "name": "pkg.old",
                    "deprecated": "Use pkg.new instead of pkg.old (removed in 4.0).",
                }
            ]
        )
        self.assertEqual(record.replacement, "pkg.new")
        self.assertEqual(record.removal_deadline, "4.0")

    def test_replacement_and_deadline_prefixes(self) -> None:
        (record,) = scan(
            [
                {
                    "name": "pkg.old",
                    "deprecated": (
                        "deprecated since v2.1, removal deadline 2027-01-01, "
                        "replacement: pkg.dump"
                    ),
                }
            ]
        )
        self.assertEqual(record.since, "2.1")
        self.assertEqual(record.removal_deadline, "2027-01-01")
        self.assertEqual(record.replacement, "pkg.dump")

    def test_marker_sentence_without_details_still_deprecates(self) -> None:
        (record,) = scan([{"name": "pkg.old", "deprecated": "legacy module"}])
        self.assertEqual(
            record,
            DeprecationRecord(symbol="pkg.old"),
        )

    def test_since_phrase_inside_a_sentence(self) -> None:
        (record,) = scan(
            [{"name": "pkg.old", "deprecated": "Old helper since 1.4, use pkg.new"}]
        )
        self.assertEqual(record.since, "1.4")
        self.assertEqual(record.replacement, "pkg.new")

    def test_replaced_by_and_successor_phrases(self) -> None:
        cases = {
            "replaced by pkg.new": "pkg.new",
            "replaced with pkg.new()": "pkg.new",
            "successor: pkg.new": "pkg.new",
            "in favor of pkg.new": "pkg.new",
            "instead: pkg.new": "pkg.new",
        }
        for text, replacement in cases.items():
            with self.subTest(text=text):
                (record,) = scan([{"name": "pkg.old", "deprecated": text}])
                self.assertEqual(record.replacement, replacement)

    def test_removed_in_phrase_without_other_details(self) -> None:
        (record,) = scan([{"name": "pkg.old", "deprecated": "removed in v4.0"}])
        self.assertEqual(record.removal_deadline, "4.0")
        self.assertIsNone(record.replacement)
        self.assertIsNone(record.since)

    def test_date_deadline_in_free_text(self) -> None:
        (record,) = scan(
            [{"name": "pkg.old", "deprecated": "sunset 2027-01-01"}]
        )
        self.assertEqual(record.removal_deadline, "2027-01-01")

    def test_explicit_none_fields_fall_back_to_free_text(self) -> None:
        (record,) = scan(
            [
                {
                    "name": "pkg.old",
                    "deprecated": "use pkg.new since 2.0",
                    "replacement": None,
                    "since": None,
                    "removal_deadline": None,
                }
            ]
        )
        self.assertEqual(record.replacement, "pkg.new")
        self.assertEqual(record.since, "2.0")

    def test_backticked_replacement_is_parsed(self) -> None:
        (record,) = scan([{"name": "pkg.old", "deprecated": "use `pkg.new` instead"}])
        self.assertEqual(record.replacement, "pkg.new")

    def test_deprecation_note_is_scanned_like_the_flag(self) -> None:
        (record,) = scan(
            [{"name": "pkg.old", "deprecation": "Use pkg.new instead since 3.0"}]
        )
        self.assertEqual(record.replacement, "pkg.new")
        self.assertEqual(record.since, "3.0")

    def test_explicit_fields_win_over_free_text(self) -> None:
        (record,) = scan(
            [
                {
                    "name": "pkg.old",
                    "deprecated": "Use pkg.text instead since 1.0 (removed in 9.0)",
                    "replacement": "pkg.explicit",
                    "since": "2.0",
                    "removal_deadline": "5.0",
                }
            ]
        )
        self.assertEqual(record.replacement, "pkg.explicit")
        self.assertEqual(record.since, "2.0")
        self.assertEqual(record.removal_deadline, "5.0")


class TestMarkerFlagEdgeCases(unittest.TestCase):
    def test_false_words_do_not_mark(self) -> None:
        for value in (False, 0, "", "  ", "false", "False", "no", "none", "0", "null", []):
            with self.subTest(value=value):
                self.assertEqual(
                    scan([{"name": "pkg.current", "deprecated": value}]), []
                )

    def test_true_words_mark_without_details(self) -> None:
        for value in (True, 1, "true", "TRUE", "yes"):
            with self.subTest(value=value):
                records = scan([{"name": "pkg.old", "deprecated": value}])
                self.assertEqual(len(records), 1)
                self.assertEqual(records[0].symbol, "pkg.old")
                self.assertIsNone(records[0].replacement)

    def test_other_statuses_do_not_mark(self) -> None:
        for status in ("active", "stable", "beta", ""):
            with self.subTest(status=status):
                self.assertEqual(scan([{"name": "pkg.x", "status": status}]), [])

    def test_deprecated_and_removed_statuses_mark(self) -> None:
        records = scan(
            [
                {"name": "pkg.a", "status": "deprecated"},
                {"name": "pkg.b", "status": "Removed"},
                {"name": "pkg.c", "state": "sunset"},
            ]
        )
        self.assertEqual([r.symbol for r in records], ["pkg.a", "pkg.b", "pkg.c"])

    def test_nested_deprecated_mapping_with_details(self) -> None:
        (record,) = scan(
            [
                {
                    "name": "pkg.old",
                    "deprecated": {
                        "deprecated": True,
                        "replacement": "pkg.new",
                        "since": "2.0",
                        "removal_deadline": "4.0",
                    },
                }
            ]
        )
        self.assertEqual(
            record,
            DeprecationRecord(
                symbol="pkg.old",
                replacement="pkg.new",
                since="2.0",
                removal_deadline="4.0",
            ),
        )

    def test_nested_deprecated_mapping_details_mark_on_their_own(self) -> None:
        (record,) = scan(
            [{"name": "pkg.old", "deprecated": {"since": "2.0"}}]
        )
        self.assertEqual(record.since, "2.0")

    def test_nested_deprecated_mapping_false_does_not_mark(self) -> None:
        self.assertEqual(
            scan(
                [
                    {
                        "name": "pkg.current",
                        "deprecated": {"deprecated": False, "since": "2.0"},
                    }
                ]
            ),
            [],
        )

    def test_empty_nested_mapping_does_not_mark(self) -> None:
        self.assertEqual(scan([{"name": "pkg.current", "deprecated": {}}]), [])

    def test_nested_mapping_without_details_does_not_mark(self) -> None:
        self.assertEqual(
            scan([{"name": "pkg.current", "deprecated": {"reason": "old"}}]), []
        )

    def test_nested_deprecated_false_word_does_not_mark(self) -> None:
        self.assertEqual(
            scan(
                [
                    {
                        "name": "pkg.current",
                        "deprecated": {"deprecated": "false", "since": "2.0"},
                    }
                ]
            ),
            [],
        )

    def test_list_of_notes_marks_and_is_scanned(self) -> None:
        (record,) = scan(
            [
                {
                    "name": "pkg.old",
                    "deprecated": ["since 2.0", "Use pkg.new instead"],
                }
            ]
        )
        self.assertEqual(record.since, "2.0")
        self.assertEqual(record.replacement, "pkg.new")

    def test_empty_or_false_collection_does_not_mark(self) -> None:
        self.assertEqual(scan([{"name": "pkg.x", "deprecated": []}]), [])
        self.assertEqual(scan([{"name": "pkg.x", "deprecated": ()}]), [])
        self.assertEqual(scan([{"name": "pkg.x", "deprecated": "none"}]), [])

    def test_replacement_none_word_does_not_mark(self) -> None:
        self.assertEqual(scan([{"name": "pkg.x", "replacement": "none"}]), [])

    def test_false_flag_never_clears_another_marker(self) -> None:
        records = scan(
            [
                {"name": "pkg.a", "deprecated": False, "since": "1.0"},
                {"name": "pkg.b", "deprecated": "false", "removed_in": "3.0"},
                {"name": "pkg.c", "deprecated": None, "replacement": "pkg.new"},
            ]
        )
        self.assertEqual(
            as_tuples(records),
            [
                ("pkg.a", None, "1.0", None),
                ("pkg.b", None, None, "3.0"),
                ("pkg.c", "pkg.new", None, None),
            ],
        )

    def test_false_words_in_detail_fields_are_ignored(self) -> None:
        (record,) = scan(
            [
                {
                    "name": "pkg.old",
                    "deprecated": True,
                    "replacement": "none",
                    "since": "n/a",
                    "removal_deadline": "none",
                }
            ]
        )
        self.assertEqual(record, DeprecationRecord(symbol="pkg.old"))


class TestNamingAndOrdering(unittest.TestCase):
    def test_name_aliases(self) -> None:
        records = scan(
            [
                {"symbol": "pkg.one", "since": "1.0"},
                {"id": "pkg.two", "since": "1.0"},
                {"qualname": "pkg.three", "since": "1.0"},
                {"fqn": "pkg.four", "since": "1.0"},
            ]
        )
        self.assertEqual(
            [r.symbol for r in records],
            ["pkg.four", "pkg.one", "pkg.three", "pkg.two"],
        )

    def test_symbol_names_are_normalized(self) -> None:
        records = scan(
            [
                {"name": " pkg/legacy::parse ", "since": "1.0"},
                {"name": "pkg\\legacy.parse", "since": "2.0"},
            ]
        )
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].symbol, "pkg.legacy.parse")
        self.assertEqual(records[0].since, "1.0")

    def test_field_names_are_matched_case_insensitively(self) -> None:
        (record,) = scan(
            [{"Name": "pkg.old", "Deprecated": True, "Replacement": "pkg.new"}]
        )
        self.assertEqual(record.symbol, "pkg.old")
        self.assertEqual(record.replacement, "pkg.new")

    def test_records_are_sorted_by_symbol_then_details(self) -> None:
        records = scan(
            [
                {"name": "pkg.z", "since": "2.0"},
                {"name": "pkg.b", "since": "2.0"},
                {"name": "pkg.a", "since": "2.0", "replacement": "pkg.b"},
                {"name": "pkg.a", "since": "1.0"},
                {"name": "pkg.a", "since": "1.0", "removal_deadline": "9.0"},
            ]
        )
        self.assertEqual([r.symbol for r in records], ["pkg.a", "pkg.b", "pkg.z"])
        # First deprecated occurrence per symbol wins.
        self.assertEqual(records[0], DeprecationRecord(symbol="pkg.a", since="2.0", replacement="pkg.b"))

    def test_output_does_not_depend_on_input_order(self) -> None:
        items = [
            {"name": "pkg.b", "deprecated": "Use pkg.c since 1.0"},
            {"name": "pkg.a", "deprecated": True, "removed_in": "3.0"},
            {"name": "pkg.c"},
            {"name": "pkg.d", "since": "2.0", "replacement": "pkg.e"},
        ]
        first = scan(items)
        second = scan(reversed(items))
        self.assertEqual(first, second)

    def test_empty_inventories(self) -> None:
        self.assertEqual(scan([]), [])
        self.assertEqual(scan(()), [])
        self.assertEqual(scan(iter([])), [])
        self.assertEqual(scan(None), [])

    def test_inventory_accepts_any_iterable(self) -> None:
        def generate():
            yield {"name": "pkg.old", "since": "1.0"}

        records = scan(generate())
        self.assertEqual(as_tuples(records), [("pkg.old", None, "1.0", None)])


class TestObjectsAndRecords(unittest.TestCase):
    def test_attribute_objects_are_accepted(self) -> None:
        item = SimpleNamespace(
            name="pkg.old",
            deprecated="Use pkg.new instead",
            since="2.0",
        )
        (record,) = scan([item])
        self.assertEqual(record.replacement, "pkg.new")
        self.assertEqual(record.since, "2.0")

    def test_record_is_frozen_and_serializable(self) -> None:
        record = DeprecationRecord(
            symbol="pkg.old",
            replacement="pkg.new",
            since="1.0",
            removal_deadline="3.0",
        )
        with self.assertRaises(dataclasses.FrozenInstanceError):
            record.since = "2.0"
        data = record.to_dict()
        self.assertEqual(set(data), RECORD_KEYS)
        self.assertEqual(json.loads(json.dumps(data)), data)
        self.assertEqual(dataclasses.asdict(record), data)

    def test_records_are_deterministically_repeatable(self) -> None:
        items = [{"name": "pkg.old", "deprecated": "Use pkg.new since 1.0"}]
        self.assertEqual(scan(items), scan(items))


class TestErrors(unittest.TestCase):
    def test_inventory_type_errors(self) -> None:
        for bad in ("pkg.old", b"pkg.old", {"name": "pkg.old"}, 42):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    scan(bad)

    def test_entry_without_fields_is_a_type_error(self) -> None:
        with self.assertRaises(TypeError):
            scan(["pkg.old"])
        with self.assertRaises(TypeError):
            scan([object()])

    def test_missing_or_blank_name_is_a_value_error(self) -> None:
        with self.assertRaises(ValueError):
            scan([{"deprecated": True}])
        with self.assertRaises(ValueError):
            scan([{"name": "   ", "deprecated": True}])

    def test_non_string_name_is_a_type_error(self) -> None:
        with self.assertRaises(TypeError):
            scan([{"name": 123, "deprecated": True}])

    def test_unsupported_field_type_is_a_type_error(self) -> None:
        with self.assertRaises(TypeError):
            scan([{"name": "pkg.old", "deprecated": object()}])
        with self.assertRaises(TypeError):
            scan([{"name": "pkg.old", "deprecated": True, "since": {"1.0": True}}])

    def test_non_string_collection_entry_is_a_value_error(self) -> None:
        with self.assertRaises(ValueError):
            scan([{"name": "pkg.old", "deprecated": True, "since": ["1.0", 2]}])


if __name__ == "__main__":
    unittest.main()
