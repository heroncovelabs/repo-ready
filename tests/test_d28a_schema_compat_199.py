import dataclasses
import unittest

from repo_ready.d28a_schema_compat_199 import (
    JSON_TYPES,
    SchemaCompatFinding,
    SchemaCompatInputError,
    SchemaCompatReport,
    check_schema_compat,
)


def kinds(report: SchemaCompatReport) -> list[tuple[str, str]]:
    return [(f.kind, f.property) for f in report.findings]


class TestHappyPaths(unittest.TestCase):
    def test_identical_schemas_are_compatible(self) -> None:
        props = {"id": {"type": "integer"}, "name": {"type": "string"}}
        report = check_schema_compat(props, props, ["id"], ["id"])
        self.assertTrue(report.is_compatible)
        self.assertEqual(report.findings, ())

    def test_required_key_removed_is_flagged(self) -> None:
        old = {"id": {"type": "integer"}, "name": {"type": "string"}}
        new = {"id": {"type": "integer"}}
        report = check_schema_compat(old, new, ["id", "name"], ["id"])
        self.assertFalse(report.is_compatible)
        self.assertEqual(kinds(report), [("required_key_removed", "name")])
        finding = report.findings[0]
        self.assertEqual(finding.old, ("required",))
        self.assertEqual(finding.new, ("absent",))

    def test_optional_key_removed_is_not_flagged(self) -> None:
        old = {"id": {"type": "integer"}, "note": {"type": "string"}}
        new = {"id": {"type": "integer"}}
        report = check_schema_compat(old, new, ["id"], ["id"])
        self.assertTrue(report.is_compatible)

    def test_required_key_relaxed_but_kept_is_not_flagged(self) -> None:
        props = {"id": {"type": "integer"}}
        report = check_schema_compat(props, props, ["id"], [])
        self.assertTrue(report.is_compatible)

    def test_type_narrowed_from_list_to_single(self) -> None:
        old = {"v": {"type": ["string", "null"]}}
        new = {"v": {"type": "string"}}
        report = check_schema_compat(old, new)
        self.assertEqual(kinds(report), [("type_narrowed", "v")])
        self.assertEqual(report.findings[0].old, ("null", "string"))
        self.assertEqual(report.findings[0].new, ("string",))

    def test_type_widened_is_not_flagged(self) -> None:
        old = {"v": {"type": "string"}}
        new = {"v": {"type": ["string", "null"]}}
        self.assertTrue(check_schema_compat(old, new).is_compatible)

    def test_missing_type_admits_all_types(self) -> None:
        old = {"v": {}}
        new = {"v": {"type": "string"}}
        report = check_schema_compat(old, new)
        self.assertEqual(kinds(report), [("type_narrowed", "v")])
        self.assertEqual(report.findings[0].old, tuple(sorted(JSON_TYPES)))

    def test_adding_type_to_untyped_schema_is_narrowing(self) -> None:
        report = check_schema_compat({"v": {}}, {"v": {"type": "number"}})
        self.assertEqual(kinds(report), [("type_narrowed", "v")])

    def test_untyped_to_untyped_is_compatible(self) -> None:
        self.assertTrue(check_schema_compat({"v": {}}, {"v": {}}).is_compatible)

    def test_integer_is_covered_by_number(self) -> None:
        old = {"n": {"type": "integer"}}
        new = {"n": {"type": "number"}}
        self.assertTrue(check_schema_compat(old, new).is_compatible)

    def test_number_narrowed_to_integer(self) -> None:
        old = {"n": {"type": "number"}}
        new = {"n": {"type": "integer"}}
        report = check_schema_compat(old, new)
        self.assertEqual(kinds(report), [("type_narrowed", "n")])

    def test_type_list_with_duplicates_is_tolerated_as_set(self) -> None:
        old = {"v": {"type": ["string", "string"]}}
        new = {"v": {"type": ["string", "null"]}}
        self.assertTrue(check_schema_compat(old, new).is_compatible)

    def test_new_property_is_never_flagged(self) -> None:
        report = check_schema_compat({}, {"extra": {"type": "string"}}, [], ["extra"])
        self.assertTrue(report.is_compatible)

    def test_findings_sorted_by_property_then_kind(self) -> None:
        old = {
            "b": {"type": ["string", "null"]},
            "a": {"type": ["string", "null"]},
        }
        new = {"b": {"type": "string"}, "a": {"type": "string"}}
        report = check_schema_compat(old, new, ["z", "a", "b"], [])
        self.assertEqual(
            kinds(report),
            [
                ("type_narrowed", "a"),
                ("type_narrowed", "b"),
                ("required_key_removed", "z"),
            ],
        )

    def test_output_is_deterministic_regardless_of_input_order(self) -> None:
        old_a = {"x": {"type": ["string", "null"]}, "y": {"type": ["string", "null"]}}
        old_b = {"y": {"type": ["string", "null"]}, "x": {"type": ["string", "null"]}}
        new = {"x": {"type": "string"}, "y": {"type": "string"}}
        req_a = ["x", "y", "gone1"]
        req_b = ["gone1", "y", "x"]
        self.assertEqual(
            check_schema_compat(old_a, new, req_a),
            check_schema_compat(old_b, new, req_b),
        )

    def test_report_and_findings_are_frozen(self) -> None:
        report = check_schema_compat({}, {}, ["k"])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.findings = ()  # type: ignore[misc]
        finding = report.findings[0]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            finding.kind = "x"  # type: ignore[misc]
        self.assertIsInstance(finding, SchemaCompatFinding)


class TestEmptyAndBoundaryInputs(unittest.TestCase):
    def test_both_maps_empty(self) -> None:
        report = check_schema_compat({}, {})
        self.assertTrue(report.is_compatible)
        self.assertEqual(report.findings, ())

    def test_empty_required_lists_default(self) -> None:
        report = check_schema_compat({"a": {"type": "string"}}, {"a": {"type": "string"}})
        self.assertTrue(report.is_compatible)

    def test_all_properties_removed_flags_every_required_key(self) -> None:
        report = check_schema_compat({}, {}, ["b", "a"], [])
        self.assertEqual(
            kinds(report),
            [("required_key_removed", "a"), ("required_key_removed", "b")],
        )

    def test_empty_string_property_name_is_valid(self) -> None:
        report = check_schema_compat({"": {"type": "string"}}, {}, [""], [])
        self.assertEqual(kinds(report), [("required_key_removed", "")])

    def test_single_type_list_entry(self) -> None:
        report = check_schema_compat({"v": {"type": ["null"]}}, {"v": {"type": ["null"]}})
        self.assertTrue(report.is_compatible)

    def test_tuple_required_accepted(self) -> None:
        report = check_schema_compat({"a": {}}, {}, ("a",), ())
        self.assertEqual(kinds(report), [("required_key_removed", "a")])

    def test_all_json_types_round_trip(self) -> None:
        for t in JSON_TYPES:
            with self.subTest(type=t):
                self.assertTrue(
                    check_schema_compat({"v": {"type": t}}, {"v": {"type": t}}).is_compatible
                )


class TestMalformedInputs(unittest.TestCase):
    def assertInputError(self, fn, fragment: str) -> None:
        with self.assertRaises(SchemaCompatInputError) as ctx:
            fn()
        self.assertIn(fragment, str(ctx.exception))
        self.assertIsInstance(ctx.exception, ValueError)

    def test_old_properties_not_mapping(self) -> None:
        self.assertInputError(
            lambda: check_schema_compat([], {}), "old_properties must be a mapping"
        )

    def test_new_properties_not_mapping(self) -> None:
        self.assertInputError(
            lambda: check_schema_compat({}, None), "new_properties must be a mapping"
        )

    def test_non_str_property_name(self) -> None:
        self.assertInputError(
            lambda: check_schema_compat({1: {}}, {}), "keys must be str"
        )

    def test_schema_not_mapping(self) -> None:
        self.assertInputError(
            lambda: check_schema_compat({"a": "string"}, {}),
            "old_properties['a'] must be a mapping schema",
        )

    def test_new_schema_not_mapping(self) -> None:
        self.assertInputError(
            lambda: check_schema_compat({}, {"a": 3}),
            "new_properties['a'] must be a mapping schema",
        )

    def test_required_is_string_not_sequence(self) -> None:
        self.assertInputError(
            lambda: check_schema_compat({}, {}, "abc"), "old_required must be a sequence"
        )

    def test_required_is_none(self) -> None:
        self.assertInputError(
            lambda: check_schema_compat({}, {}, None), "old_required must be a sequence"
        )

    def test_new_required_is_int(self) -> None:
        self.assertInputError(
            lambda: check_schema_compat({}, {}, [], 5), "new_required must be a sequence"
        )

    def test_required_entry_not_str(self) -> None:
        self.assertInputError(
            lambda: check_schema_compat({}, {}, [1]), "old_required entries must be str"
        )

    def test_required_duplicate(self) -> None:
        self.assertInputError(
            lambda: check_schema_compat({}, {}, ["a", "a"]),
            "duplicate entry 'a'",
        )

    def test_new_required_duplicate(self) -> None:
        self.assertInputError(
            lambda: check_schema_compat({}, {}, [], ["a", "a"]),
            "new_required contains duplicate entry",
        )

    def test_type_is_int(self) -> None:
        self.assertInputError(
            lambda: check_schema_compat({"a": {"type": 3}}, {}),
            "old_properties['a'].type must be a str or a list",
        )

    def test_type_is_empty_list(self) -> None:
        self.assertInputError(
            lambda: check_schema_compat({"a": {"type": []}}, {}),
            "must not be empty",
        )

    def test_type_list_entry_not_str(self) -> None:
        self.assertInputError(
            lambda: check_schema_compat({}, {"a": {"type": ["string", 2]}}),
            "new_properties['a'].type entries must be str",
        )

    def test_unknown_type_name(self) -> None:
        self.assertInputError(
            lambda: check_schema_compat({"a": {"type": "float"}}, {}),
            "unknown JSON type 'float'",
        )

    def test_type_bytes_rejected(self) -> None:
        self.assertInputError(
            lambda: check_schema_compat({"a": {"type": b"string"}}, {}),
            "must be a str or a list",
        )

    def test_malformed_type_on_removed_property_still_rejected(self) -> None:
        self.assertInputError(
            lambda: check_schema_compat({"a": {"type": "floaty"}}, {}, ["a"]),
            "unknown JSON type 'floaty'",
        )

    def test_malformed_type_on_added_property_still_rejected(self) -> None:
        self.assertInputError(
            lambda: check_schema_compat({}, {"b": {"type": 7}}),
            "new_properties['b'].type must be a str or a list",
        )

    def test_error_is_value_error_subclass(self) -> None:
        self.assertTrue(issubclass(SchemaCompatInputError, ValueError))


if __name__ == "__main__":
    unittest.main()
