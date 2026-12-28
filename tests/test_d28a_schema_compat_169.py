import unittest
from types import MappingProxyType

from repo_ready.d28a_schema_compat_169 import (
    JSON_TYPES,
    NARROWED_TYPE,
    REMOVED_REQUIRED,
    CompatIssue,
    PropertySpec,
    SchemaCompatError,
    check_compat,
    parse_property_map,
)


class TestParsePropertyMap(unittest.TestCase):
    def test_empty_map(self) -> None:
        self.assertEqual(parse_property_map({}), {})

    def test_single_type_and_defaults(self) -> None:
        parsed = parse_property_map({"a": {"type": "string"}})
        self.assertEqual(parsed, {"a": PropertySpec(frozenset({"string"}), False)})

    def test_type_list_and_required(self) -> None:
        parsed = parse_property_map({"a": {"type": ["string", "null"], "required": True}})
        self.assertEqual(parsed["a"], PropertySpec(frozenset({"string", "null"}), True))

    def test_missing_type_accepts_any(self) -> None:
        self.assertEqual(parse_property_map({"a": {}})["a"].types, JSON_TYPES)

    def test_extra_spec_keys_ignored(self) -> None:
        parsed = parse_property_map({"a": {"type": "integer", "description": "x"}})
        self.assertEqual(parsed["a"].types, frozenset({"integer"}))

    def test_accepts_any_mapping(self) -> None:
        parsed = parse_property_map(MappingProxyType({"a": MappingProxyType({"type": "null"})}))
        self.assertEqual(parsed["a"].types, frozenset({"null"}))

    def test_invalid_inputs(self) -> None:
        cases = {
            "not a mapping": ([("a", {})], "property map must be a mapping"),
            "none map": (None, "property map must be a mapping"),
            "empty key": ({"": {}}, "non-empty strings"),
            "non-str key": ({1: {}}, "non-empty strings"),
            "spec not mapping": ({"a": "string"}, "schema.a: spec must be a mapping"),
            "required not bool": ({"a": {"required": 1}}, "'required' must be a bool"),
            "type wrong kind": ({"a": {"type": 3}}, "'type' must be a string"),
            "empty type list": ({"a": {"type": []}}, "must not be empty"),
            "unknown type": ({"a": {"type": "float"}}, "unknown JSON type 'float'"),
            "non-str in list": ({"a": {"type": ["string", None]}}, "unknown JSON type None"),
            "duplicate types": ({"a": {"type": ["string", "string"]}}, "duplicates"),
        }
        for label, (value, message) in cases.items():
            with self.subTest(label):
                with self.assertRaises(SchemaCompatError) as ctx:
                    parse_property_map(value)
                self.assertIn(message, str(ctx.exception))

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SchemaCompatError, ValueError))


class TestCheckCompat(unittest.TestCase):
    def test_empty_inputs_compatible(self) -> None:
        report = check_compat({}, {})
        self.assertTrue(report.compatible)
        self.assertEqual(report.issues, ())

    def test_identical_maps_compatible(self) -> None:
        props = {"a": {"type": "string", "required": True}, "b": {"type": "integer"}}
        self.assertTrue(check_compat(props, props).compatible)

    def test_removed_required(self) -> None:
        report = check_compat({"id": {"type": "string", "required": True}}, {})
        self.assertFalse(report.compatible)
        self.assertEqual(
            report.issues,
            (CompatIssue("id", REMOVED_REQUIRED, "required property 'id' was removed"),),
        )

    def test_removed_optional_is_compatible(self) -> None:
        self.assertTrue(check_compat({"note": {"type": "string"}}, {}).compatible)

    def test_added_properties_are_compatible(self) -> None:
        new = {"x": {"type": "string", "required": True}, "y": {}}
        self.assertTrue(check_compat({}, new).compatible)

    def test_narrowed_type(self) -> None:
        report = check_compat(
            {"a": {"type": ["string", "null", "array"]}}, {"a": {"type": "string"}}
        )
        self.assertEqual(
            report.issues,
            (
                CompatIssue(
                    "a", NARROWED_TYPE, "property 'a' no longer accepts type(s): array, null"
                ),
            ),
        )

    def test_widened_type_is_compatible(self) -> None:
        old = {"a": {"type": "string"}}
        new = {"a": {"type": ["string", "null"]}}
        self.assertTrue(check_compat(old, new).compatible)

    def test_integer_to_number_is_widening(self) -> None:
        self.assertTrue(check_compat({"n": {"type": "integer"}}, {"n": {"type": "number"}}).compatible)

    def test_number_to_integer_is_narrowing(self) -> None:
        report = check_compat({"n": {"type": "number"}}, {"n": {"type": "integer"}})
        self.assertEqual([i.kind for i in report.issues], [NARROWED_TYPE])
        self.assertIn("number", report.issues[0].detail)

    def test_untyped_to_typed_is_narrowing(self) -> None:
        report = check_compat({"a": {}}, {"a": {"type": "string"}})
        self.assertEqual(len(report.issues), 1)
        self.assertEqual(
            report.issues[0].detail,
            "property 'a' no longer accepts type(s): array, boolean, integer, null, number, object",
        )

    def test_typed_to_untyped_is_compatible(self) -> None:
        self.assertTrue(check_compat({"a": {"type": "object"}}, {"a": {}}).compatible)

    def test_required_flag_changes_alone_not_flagged(self) -> None:
        old = {"a": {"type": "string", "required": True}}
        new = {"a": {"type": "string"}}
        self.assertTrue(check_compat(old, new).compatible)

    def test_deterministic_ordering(self) -> None:
        old = {
            "zeta": {"required": True},
            "alpha": {"type": "number"},
            "mid": {"type": "string", "required": True},
        }
        new = {"alpha": {"type": "integer"}}
        report = check_compat(old, new)
        self.assertEqual(
            [(i.key, i.kind) for i in report.issues],
            [("alpha", NARROWED_TYPE), ("mid", REMOVED_REQUIRED), ("zeta", REMOVED_REQUIRED)],
        )
        reordered = dict(reversed(list(old.items())))
        self.assertEqual(check_compat(reordered, new), report)

    def test_inputs_not_mutated(self) -> None:
        old = {"a": {"type": ["string", "null"], "required": True}}
        new = {"a": {"type": ["string"]}}
        snapshot = (repr(old), repr(new))
        check_compat(old, new)
        self.assertEqual((repr(old), repr(new)), snapshot)

    def test_errors_name_side(self) -> None:
        with self.assertRaisesRegex(SchemaCompatError, r"^old\.a: "):
            check_compat({"a": {"type": "bogus"}}, {})
        with self.assertRaisesRegex(SchemaCompatError, r"^new\.b: "):
            check_compat({}, {"b": {"required": "yes"}})
        with self.assertRaisesRegex(SchemaCompatError, r"^new: property map"):
            check_compat({}, None)


if __name__ == "__main__":
    unittest.main()
