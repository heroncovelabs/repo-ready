import copy
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28a_schema_compat_159 import (
    REMOVED_REQUIRED,
    TYPE_NARROWED,
    PropertySpec,
    SchemaCompatError,
    check_schema_compat,
    parse_property_map,
)


class TestCheckSchemaCompat(unittest.TestCase):
    def test_identical_maps_are_compatible(self) -> None:
        schema = {
            "id": {"type": "integer", "required": True},
            "name": {"type": ["null", "string"]},
        }
        report = check_schema_compat(schema, schema)
        self.assertTrue(report.compatible)
        self.assertEqual(report.issues, ())

    def test_empty_maps(self) -> None:
        self.assertTrue(check_schema_compat({}, {}).compatible)
        self.assertTrue(check_schema_compat({}, {"a": {"type": "string"}}).compatible)
        self.assertTrue(check_schema_compat({"a": {"type": "string"}}, {}).compatible)

    def test_removed_required_key_is_flagged(self) -> None:
        report = check_schema_compat(
            {"id": {"type": "integer", "required": True}}, {}
        )
        self.assertFalse(report.compatible)
        (issue,) = report.issues
        self.assertEqual(issue.key, "id")
        self.assertEqual(issue.kind, REMOVED_REQUIRED)
        self.assertEqual(issue.old_types, ("integer",))
        self.assertEqual(issue.new_types, ())
        self.assertEqual(issue.message, "required property 'id' was removed")

    def test_removed_optional_key_is_not_flagged(self) -> None:
        report = check_schema_compat(
            {"nick": {"type": "string", "required": False}, "x": {"type": "string"}},
            {},
        )
        self.assertTrue(report.compatible)

    def test_narrowed_type_is_flagged(self) -> None:
        report = check_schema_compat(
            {"name": {"type": ["string", "null"]}},
            {"name": {"type": "string"}},
        )
        (issue,) = report.issues
        self.assertEqual(issue.kind, TYPE_NARROWED)
        self.assertEqual(issue.old_types, ("null", "string"))
        self.assertEqual(issue.new_types, ("string",))
        self.assertEqual(
            issue.message,
            "property 'name' no longer accepts null (null|string -> string)",
        )

    def test_changed_type_is_narrowing(self) -> None:
        report = check_schema_compat(
            {"age": {"type": "string"}}, {"age": {"type": "integer"}}
        )
        self.assertEqual(report.keys_with(TYPE_NARROWED), ("age",))

    def test_widened_type_is_compatible(self) -> None:
        report = check_schema_compat(
            {"name": {"type": "string"}},
            {"name": {"type": ["null", "string"]}},
        )
        self.assertTrue(report.compatible)

    def test_integer_to_number_is_widening(self) -> None:
        report = check_schema_compat(
            {"n": {"type": "integer"}}, {"n": {"type": "number"}}
        )
        self.assertTrue(report.compatible)

    def test_number_to_integer_is_narrowing(self) -> None:
        report = check_schema_compat(
            {"n": {"type": "number"}}, {"n": {"type": "integer"}}
        )
        (issue,) = report.issues
        self.assertEqual(issue.kind, TYPE_NARROWED)
        self.assertIn("no longer accepts number", issue.message)

    def test_required_flag_change_alone_is_not_flagged(self) -> None:
        report = check_schema_compat(
            {"id": {"type": "string", "required": True}},
            {"id": {"type": "string"}},
        )
        self.assertTrue(report.compatible)

    def test_issues_sorted_by_key_then_kind(self) -> None:
        old = {
            "zeta": {"type": "string", "required": True},
            "alpha": {"type": ["integer", "string"]},
            "mid": {"type": "boolean", "required": True},
        }
        new = {"alpha": {"type": "integer"}, "mid": {"type": "null"}}
        report = check_schema_compat(old, new)
        self.assertEqual(
            [(i.key, i.kind) for i in report.issues],
            [
                ("alpha", TYPE_NARROWED),
                ("mid", TYPE_NARROWED),
                ("zeta", REMOVED_REQUIRED),
            ],
        )
        self.assertEqual(report.keys_with(REMOVED_REQUIRED), ("zeta",))

    def test_output_independent_of_input_order(self) -> None:
        old_a = {"b": {"type": "string", "required": True}, "a": {"type": "number"}}
        old_b = {"a": {"type": "number"}, "b": {"type": "string", "required": True}}
        new = {"a": {"type": "integer"}}
        self.assertEqual(check_schema_compat(old_a, new), check_schema_compat(old_b, new))

    def test_extra_spec_keys_are_ignored(self) -> None:
        report = check_schema_compat(
            {"a": {"type": "string", "description": "old", "format": "email"}},
            {"a": {"type": "string", "description": "new"}},
        )
        self.assertTrue(report.compatible)

    def test_inputs_not_mutated(self) -> None:
        old = {"a": {"type": ["string", "null"], "required": True}}
        new = {"a": {"type": ["string"]}}
        old_copy, new_copy = copy.deepcopy(old), copy.deepcopy(new)
        check_schema_compat(old, new)
        self.assertEqual(old, old_copy)
        self.assertEqual(new, new_copy)

    def test_results_are_frozen(self) -> None:
        report = check_schema_compat({"a": {"type": "string", "required": True}}, {})
        with self.assertRaises(FrozenInstanceError):
            report.issues[0].key = "b"  # type: ignore[misc]


class TestParsePropertyMap(unittest.TestCase):
    def test_parses_and_sorts_types(self) -> None:
        parsed = parse_property_map(
            {"a": {"type": ["string", "null"], "required": True}}
        )
        self.assertEqual(parsed, {"a": PropertySpec("a", ("null", "string"), True)})

    def test_tuple_type_list_accepted(self) -> None:
        parsed = parse_property_map({"a": {"type": ("array", "object")}})
        self.assertEqual(parsed["a"].types, ("array", "object"))
        self.assertFalse(parsed["a"].required)


class TestInvalidInput(unittest.TestCase):
    def assert_error(self, old: object, new: object, fragment: str) -> None:
        with self.assertRaises(SchemaCompatError) as ctx:
            check_schema_compat(old, new)  # type: ignore[arg-type]
        self.assertIn(fragment, str(ctx.exception))

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SchemaCompatError, ValueError))

    def test_non_mapping_property_map(self) -> None:
        self.assert_error([], {}, "old: property map must be a mapping, got list")
        self.assert_error({}, None, "new: property map must be a mapping, got NoneType")

    def test_bad_property_names(self) -> None:
        self.assert_error({"": {"type": "string"}}, {}, "non-empty strings, got ''")
        self.assert_error({"  ": {"type": "string"}}, {}, "non-empty strings")
        self.assert_error({}, {1: {"type": "string"}}, "new: property names")

    def test_spec_not_mapping(self) -> None:
        self.assert_error({"a": "string"}, {}, "old['a']: spec must be a mapping, got str")

    def test_missing_type(self) -> None:
        self.assert_error({"a": {"required": True}}, {}, "old['a']: missing 'type'")

    def test_bad_type_values(self) -> None:
        self.assert_error({"a": {"type": 3}}, {}, "'type' must be a string or list")
        self.assert_error({"a": {"type": []}}, {}, "'type' list must not be empty")
        self.assert_error({"a": {"type": [1]}}, {}, "type names must be strings, got int")
        self.assert_error({}, {"a": {"type": "str"}}, "new['a']: unknown JSON type 'str'")
        self.assert_error(
            {"a": {"type": ["string", "string"]}}, {}, "duplicate type names"
        )

    def test_bad_required_value(self) -> None:
        self.assert_error(
            {"a": {"type": "string", "required": "yes"}},
            {},
            "old['a']: 'required' must be a bool, got str",
        )
        self.assert_error(
            {"a": {"type": "string", "required": 1}}, {}, "must be a bool, got int"
        )


if __name__ == "__main__":
    unittest.main()
