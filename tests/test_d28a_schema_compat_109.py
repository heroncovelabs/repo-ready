import dataclasses
import unittest

from repo_ready.d28a_schema_compat_109 import (
    JSON_TYPES,
    CompatIssue,
    CompatReport,
    PropertySpec,
    check_schema_compat,
    parse_property_map,
)


class TestParsePropertyMap(unittest.TestCase):
    def test_defaults_and_types(self) -> None:
        specs = parse_property_map({"a": {"type": "string"}, "b": {"type": ["integer", "null"], "required": True}})
        self.assertEqual(specs["a"], PropertySpec("a", frozenset({"string"}), False))
        self.assertEqual(specs["b"], PropertySpec("b", frozenset({"integer", "null"}), True))

    def test_empty_map(self) -> None:
        self.assertEqual(parse_property_map({}), {})

    def test_result_is_sorted_by_name(self) -> None:
        specs = parse_property_map({"z": {"type": "string"}, "a": {"type": "string"}})
        self.assertEqual(list(specs), ["a", "z"])

    def test_all_json_types_accepted(self) -> None:
        for name in sorted(JSON_TYPES):
            with self.subTest(type=name):
                self.assertEqual(parse_property_map({"p": {"type": name}})["p"].types, frozenset({name}))

    def test_rejects_non_mapping_schema(self) -> None:
        for bad in (None, [], "x", 3):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "must be a mapping"):
                    parse_property_map(bad)

    def test_rejects_non_string_property_name(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be strings"):
            parse_property_map({1: {"type": "string"}})

    def test_rejects_empty_property_name(self) -> None:
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            parse_property_map({"": {"type": "string"}})

    def test_rejects_non_mapping_record(self) -> None:
        for bad in ("string", ["string"], None, 1):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "must be a mapping"):
                    parse_property_map({"p": bad})

    def test_rejects_unknown_record_keys(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown keys"):
            parse_property_map({"p": {"type": "string", "format": "email"}})

    def test_rejects_missing_type(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing 'type'"):
            parse_property_map({"p": {"required": True}})

    def test_rejects_non_bool_required(self) -> None:
        for bad in ("yes", 1, None):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "'required' must be a bool"):
                    parse_property_map({"p": {"type": "string", "required": bad}})

    def test_rejects_bad_type_container(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be a string or a list"):
            parse_property_map({"p": {"type": 5}})

    def test_rejects_empty_type_list(self) -> None:
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            parse_property_map({"p": {"type": []}})

    def test_rejects_non_string_type_item(self) -> None:
        with self.assertRaisesRegex(ValueError, "type names must be strings"):
            parse_property_map({"p": {"type": ["string", 1]}})

    def test_rejects_unknown_json_type(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown JSON type 'int'"):
            parse_property_map({"p": {"type": "int"}})

    def test_rejects_duplicate_type(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate type 'string'"):
            parse_property_map({"p": {"type": ["string", "string"]}})

    def test_error_message_uses_label(self) -> None:
        with self.assertRaisesRegex(ValueError, "^old schema:"):
            parse_property_map({"p": {}}, "old schema")
        with self.assertRaisesRegex(ValueError, "^new schema: property 'p': unknown JSON type"):
            parse_property_map({"p": {"type": "bogus"}}, "new schema")


class TestCheckSchemaCompat(unittest.TestCase):
    def test_identical_schemas_are_compatible(self) -> None:
        s = {"id": {"type": "integer", "required": True}, "name": {"type": "string"}}
        report = check_schema_compat(s, s)
        self.assertIsInstance(report, CompatReport)
        self.assertTrue(report.is_compatible)
        self.assertEqual(report.issues, ())

    def test_two_empty_maps_are_compatible(self) -> None:
        self.assertTrue(check_schema_compat({}, {}).is_compatible)

    def test_empty_old_any_new_is_compatible(self) -> None:
        new = {"x": {"type": "string", "required": True}}
        self.assertTrue(check_schema_compat({}, new).is_compatible)

    def test_removed_optional_property_is_compatible(self) -> None:
        old = {"nick": {"type": "string"}}
        self.assertTrue(check_schema_compat(old, {}).is_compatible)

    def test_removed_required_property_is_flagged(self) -> None:
        old = {"id": {"type": "integer", "required": True}}
        report = check_schema_compat(old, {})
        self.assertEqual(
            report.issues,
            (CompatIssue("removed_required", "id", "required property 'id' was removed"),),
        )
        self.assertFalse(report.is_compatible)

    def test_required_made_optional_is_compatible(self) -> None:
        old = {"id": {"type": "integer", "required": True}}
        new = {"id": {"type": "integer"}}
        self.assertTrue(check_schema_compat(old, new).is_compatible)

    def test_optional_made_required_is_not_flagged(self) -> None:
        old = {"id": {"type": "integer"}}
        new = {"id": {"type": "integer", "required": True}}
        self.assertTrue(check_schema_compat(old, new).is_compatible)

    def test_widening_type_is_compatible(self) -> None:
        old = {"p": {"type": "string"}}
        new = {"p": {"type": ["string", "null"]}}
        self.assertTrue(check_schema_compat(old, new).is_compatible)

    def test_integer_to_number_is_widening(self) -> None:
        old = {"p": {"type": "integer"}}
        new = {"p": {"type": "number"}}
        self.assertTrue(check_schema_compat(old, new).is_compatible)

    def test_number_to_integer_is_narrowing(self) -> None:
        old = {"p": {"type": "number"}}
        new = {"p": {"type": "integer"}}
        report = check_schema_compat(old, new)
        self.assertEqual([i.kind for i in report.issues], ["narrowed_type"])
        self.assertEqual(report.issues[0].property, "p")
        self.assertIn("'number'", report.issues[0].detail)

    def test_type_replaced_is_narrowing(self) -> None:
        old = {"p": {"type": "string"}}
        new = {"p": {"type": "integer"}}
        report = check_schema_compat(old, new)
        self.assertEqual([i.kind for i in report.issues], ["narrowed_type"])
        self.assertIn("['string']", report.issues[0].detail)

    def test_union_losing_member_is_narrowing(self) -> None:
        old = {"p": {"type": ["string", "null"]}}
        new = {"p": {"type": "string"}}
        report = check_schema_compat(old, new)
        self.assertEqual([i.kind for i in report.issues], ["narrowed_type"])
        self.assertIn("['null']", report.issues[0].detail)

    def test_narrowing_on_optional_property_is_still_flagged(self) -> None:
        old = {"p": {"type": ["string", "boolean"]}}
        new = {"p": {"type": "string"}}
        self.assertFalse(check_schema_compat(old, new).is_compatible)

    def test_narrowed_type_on_required_property_reports_only_narrowing(self) -> None:
        old = {"p": {"type": "string", "required": True}}
        new = {"p": {"type": "integer", "required": True}}
        report = check_schema_compat(old, new)
        self.assertEqual([i.kind for i in report.issues], ["narrowed_type"])

    def test_added_property_is_compatible(self) -> None:
        new = {"extra": {"type": "string", "required": True}}
        self.assertTrue(check_schema_compat({}, new).is_compatible)

    def test_issues_sorted_by_property_then_kind(self) -> None:
        old = {
            "zeta": {"type": "string", "required": True},
            "beta": {"type": "number"},
            "alpha": {"type": "string", "required": True},
            "gamma": {"type": "string"},
        }
        new = {
            "beta": {"type": "integer"},
            "gamma": {"type": "integer"},
        }
        report = check_schema_compat(old, new)
        self.assertEqual(
            [(i.property, i.kind) for i in report.issues],
            [
                ("alpha", "removed_required"),
                ("beta", "narrowed_type"),
                ("gamma", "narrowed_type"),
                ("zeta", "removed_required"),
            ],
        )

    def test_narrowed_and_removed_issues_interleave_by_property(self) -> None:
        old = {"a": {"type": "number", "required": True}, "b": {"type": "string", "required": True}}
        new = {"a": {"type": "integer"}}
        report = check_schema_compat(old, new)
        self.assertEqual(
            [(i.property, i.kind) for i in report.issues],
            [("a", "narrowed_type"), ("b", "removed_required")],
        )

    def test_output_is_deterministic_and_inputs_not_mutated(self) -> None:
        old = {"b": {"type": ["string", "null"], "required": True}, "a": {"type": "number"}}
        new = {"a": {"type": "integer"}}
        snapshot = repr(old), repr(new)
        first = check_schema_compat(old, new)
        for _ in range(3):
            self.assertEqual(check_schema_compat(old, new), first)
        self.assertEqual((repr(old), repr(new)), snapshot)

    def test_report_is_frozen(self) -> None:
        report = check_schema_compat({}, {})
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.issues = ()  # type: ignore[misc]

    def test_malformed_old_or_new_raises(self) -> None:
        good = {"p": {"type": "string"}}
        with self.assertRaisesRegex(ValueError, "old schema"):
            check_schema_compat(["p"], good)
        with self.assertRaisesRegex(ValueError, "new schema"):
            check_schema_compat(good, {"p": {"type": "bogus"}})

    def test_malformed_records_raise_in_compat_check(self) -> None:
        with self.assertRaises(ValueError):
            check_schema_compat({"p": {"type": "string", "required": "true"}}, {})
        with self.assertRaises(ValueError):
            check_schema_compat({}, {"p": "string"})


if __name__ == "__main__":
    unittest.main()
