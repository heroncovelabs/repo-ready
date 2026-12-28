import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28a_schema_compat_079 import (
    JSON_TYPES,
    SchemaFinding,
    check_schema_compat,
)


def schema(properties=None, required=None):
    out = {}
    if properties is not None:
        out["properties"] = properties
    if required is not None:
        out["required"] = required
    return out


def kinds(findings):
    return [(f.kind, f.property) for f in findings]


class TestHappyPaths(unittest.TestCase):
    def test_identical_schemas_are_compatible(self):
        s = schema({"id": {"type": "integer"}}, ["id"])
        self.assertEqual(check_schema_compat(s, s), ())

    def test_empty_schemas_are_compatible(self):
        self.assertEqual(check_schema_compat({}, {}), ())

    def test_added_optional_property_is_compatible(self):
        old = schema({"a": {"type": "string"}})
        new = schema({"a": {"type": "string"}, "b": {"type": "integer"}})
        self.assertEqual(check_schema_compat(old, new), ())

    def test_removed_optional_property_is_compatible(self):
        old = schema({"a": {"type": "string"}, "b": {"type": "string"}}, ["a"])
        new = schema({"a": {"type": "string"}})
        self.assertEqual(check_schema_compat(old, new), ())

    def test_widening_type_is_compatible(self):
        old = schema({"n": {"type": "integer"}})
        new = schema({"n": {"type": "number"}})
        self.assertEqual(check_schema_compat(old, new), ())

    def test_adding_type_union_member_is_compatible(self):
        old = schema({"v": {"type": "string"}})
        new = schema({"v": {"type": ["string", "null"]}})
        self.assertEqual(check_schema_compat(old, new), ())

    def test_untyped_old_and_untyped_new_is_compatible(self):
        old = schema({"v": {}})
        new = schema({"v": {"description": "any"}})
        self.assertEqual(check_schema_compat(old, new), ())

    def test_typed_old_to_untyped_new_is_compatible(self):
        old = schema({"v": {"type": "string"}})
        new = schema({"v": {}})
        self.assertEqual(check_schema_compat(old, new), ())

    def test_required_relaxed_to_optional_is_compatible(self):
        old = schema({"a": {"type": "string"}}, ["a"])
        new = schema({"a": {"type": "string"}}, [])
        self.assertEqual(check_schema_compat(old, new), ())

    def test_inputs_are_not_mutated(self):
        old = schema({"a": {"type": ["string", "null"]}}, ["a"])
        new = schema({"a": {"type": "string"}}, [])
        old_copy = {"properties": {"a": {"type": ["string", "null"]}}, "required": ["a"]}
        new_copy = {"properties": {"a": {"type": "string"}}, "required": []}
        check_schema_compat(old, new)
        self.assertEqual(old, old_copy)
        self.assertEqual(new, new_copy)


class TestRemovedRequired(unittest.TestCase):
    def test_removed_required_key_is_flagged(self):
        old = schema({"id": {"type": "integer"}}, ["id"])
        new = schema({})
        findings = check_schema_compat(old, new)
        self.assertEqual(kinds(findings), [("removed_required", "id")])
        self.assertIsInstance(findings[0], SchemaFinding)
        self.assertIn("'id'", findings[0].detail)

    def test_required_key_missing_from_new_properties_is_flagged_even_if_in_new_required(self):
        old = schema({"id": {"type": "integer"}}, ["id"])
        new = schema({}, ["id"])
        self.assertEqual(kinds(check_schema_compat(old, new)), [("removed_required", "id")])

    def test_required_key_without_properties_entry_is_flagged(self):
        old = schema({}, ["ghost"])
        new = schema({})
        self.assertEqual(kinds(check_schema_compat(old, new)), [("removed_required", "ghost")])

    def test_required_key_present_in_new_is_not_flagged(self):
        old = schema({"id": {"type": "integer"}}, ["id"])
        new = schema({"id": {"type": "integer"}}, ["id"])
        self.assertEqual(check_schema_compat(old, new), ())


class TestNarrowedType(unittest.TestCase):
    def test_type_narrowed_to_subtype_is_flagged(self):
        old = schema({"n": {"type": "number"}})
        new = schema({"n": {"type": "integer"}})
        findings = check_schema_compat(old, new)
        self.assertEqual(kinds(findings), [("narrowed_type", "n")])
        self.assertIn("number -> integer", findings[0].detail)

    def test_union_dropped_member_is_flagged(self):
        old = schema({"v": {"type": ["string", "null"]}})
        new = schema({"v": {"type": "string"}})
        self.assertEqual(kinds(check_schema_compat(old, new)), [("narrowed_type", "v")])

    def test_typed_new_from_untyped_old_is_flagged(self):
        old = schema({"v": {}})
        new = schema({"v": {"type": "string"}})
        self.assertEqual(kinds(check_schema_compat(old, new)), [("narrowed_type", "v")])

    def test_type_changed_to_different_type_is_flagged(self):
        old = schema({"v": {"type": "string"}})
        new = schema({"v": {"type": "integer"}})
        self.assertEqual(kinds(check_schema_compat(old, new)), [("narrowed_type", "v")])

    def test_integer_to_string_is_flagged(self):
        old = schema({"v": {"type": "integer"}})
        new = schema({"v": {"type": "string"}})
        self.assertEqual(kinds(check_schema_compat(old, new)), [("narrowed_type", "v")])

    def test_same_union_in_different_order_is_compatible(self):
        old = schema({"v": {"type": ["string", "null"]}})
        new = schema({"v": {"type": ["null", "string"]}})
        self.assertEqual(check_schema_compat(old, new), ())

    def test_number_covers_integer_in_union(self):
        old = schema({"v": {"type": ["integer", "string"]}})
        new = schema({"v": {"type": ["number", "string"]}})
        self.assertEqual(check_schema_compat(old, new), ())

    def test_new_property_is_never_narrowed(self):
        old = schema({})
        new = schema({"v": {"type": "string"}})
        self.assertEqual(check_schema_compat(old, new), ())


class TestOrderingAndCombination(unittest.TestCase):
    def test_findings_sorted_by_property_then_kind(self):
        old = schema(
            {
                "zeta": {"type": "number"},
                "alpha": {"type": "string"},
                "beta": {"type": "string"},
            },
            ["zeta", "beta"],
        )
        new = schema({"zeta": {"type": "integer"}, "alpha": {"type": "integer"}})
        findings = check_schema_compat(old, new)
        self.assertEqual(
            kinds(findings),
            [
                ("narrowed_type", "alpha"),
                ("removed_required", "beta"),
                ("narrowed_type", "zeta"),
            ],
        )

    def test_removed_property_is_not_also_reported_as_narrowed(self):
        old = schema({"p": {"type": "string"}}, ["p"])
        new = schema({"q": {"type": "string"}})
        findings = check_schema_compat(old, new)
        self.assertEqual(kinds(findings), [("removed_required", "p")])

    def test_output_is_deterministic_across_key_orders(self):
        old_a = schema({"b": {"type": "number"}, "a": {"type": "number"}}, ["b", "a"])
        old_b = schema({"a": {"type": "number"}, "b": {"type": "number"}}, ["a", "b"])
        new_a = schema({"a": {"type": "integer"}, "b": {"type": "integer"}})
        new_b = schema({"b": {"type": "integer"}, "a": {"type": "integer"}})
        self.assertEqual(check_schema_compat(old_a, new_a), check_schema_compat(old_b, new_b))

    def test_returns_tuple_of_frozen_findings(self):
        findings = check_schema_compat(schema({"x": {}}, ["x"]), schema({}))
        self.assertIsInstance(findings, tuple)
        with self.assertRaises(FrozenInstanceError):
            findings[0].property = "y"  # type: ignore[misc]

    def test_json_types_constant(self):
        self.assertEqual(
            JSON_TYPES,
            {"array", "boolean", "integer", "null", "number", "object", "string"},
        )


class TestInvalidInput(unittest.TestCase):
    def test_non_mapping_schema_raises_type_error(self):
        with self.assertRaisesRegex(TypeError, "old schema must be a mapping"):
            check_schema_compat([], schema())
        with self.assertRaisesRegex(TypeError, "new schema must be a mapping"):
            check_schema_compat(schema(), None)

    def test_non_mapping_properties_raises(self):
        with self.assertRaisesRegex(TypeError, "'properties' must be a mapping"):
            check_schema_compat({"properties": ["a"]}, schema())

    def test_non_mapping_property_schema_raises(self):
        with self.assertRaisesRegex(TypeError, "property 'a' must be a mapping"):
            check_schema_compat(schema({"a": "string"}), schema())

    def test_empty_property_name_raises(self):
        with self.assertRaisesRegex(ValueError, "property names must be non-empty"):
            check_schema_compat(schema({"": {}}), schema())

    def test_non_string_property_name_raises(self):
        with self.assertRaisesRegex(ValueError, "property names must be non-empty"):
            check_schema_compat(schema({1: {}}), schema())

    def test_required_as_string_raises(self):
        with self.assertRaisesRegex(TypeError, "'required' must be a list"):
            check_schema_compat({"required": "abc"}, schema())

    def test_required_with_non_string_entry_raises(self):
        with self.assertRaisesRegex(ValueError, "'required' entries must be non-empty"):
            check_schema_compat({"required": [1]}, schema())

    def test_required_with_empty_entry_raises(self):
        with self.assertRaisesRegex(ValueError, "'required' entries must be non-empty"):
            check_schema_compat({"required": [""]}, schema())

    def test_required_duplicate_raises(self):
        with self.assertRaisesRegex(ValueError, "more than once"):
            check_schema_compat({"required": ["a", "a"]}, schema())

    def test_type_not_string_or_list_raises(self):
        with self.assertRaisesRegex(TypeError, "must be a string or list"):
            check_schema_compat(schema({"a": {"type": 5}}), schema())

    def test_empty_type_list_raises(self):
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            check_schema_compat(schema({"a": {"type": []}}), schema())

    def test_type_list_with_non_string_raises(self):
        with self.assertRaisesRegex(TypeError, "entries must be strings"):
            check_schema_compat(schema({"a": {"type": ["string", 3]}}), schema())

    def test_unknown_type_name_raises(self):
        with self.assertRaisesRegex(ValueError, "unknown: 'str'"):
            check_schema_compat(schema({"a": {"type": "str"}}), schema())

    def test_repeated_type_raises(self):
        with self.assertRaisesRegex(ValueError, "repeats 'string'"):
            check_schema_compat(schema({"a": {"type": ["string", "string"]}}), schema())

    def test_new_side_type_error_is_reported_as_new(self):
        with self.assertRaisesRegex(ValueError, "new schema type"):
            check_schema_compat(schema({"a": {"type": "string"}}), schema({"a": {"type": "bogus"}}))

    def test_malformed_new_property_raises_even_without_old_counterpart(self):
        with self.assertRaisesRegex(TypeError, "new schema property 'b'"):
            check_schema_compat(schema(), schema({"b": None}))


if __name__ == "__main__":
    unittest.main()
