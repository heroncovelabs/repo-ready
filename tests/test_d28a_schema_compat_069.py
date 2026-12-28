import copy
import unittest

from repo_ready.d28a_schema_compat_069 import (
    NARROWED_TYPE,
    REMOVED_REQUIRED,
    CompatIssue,
    CompatReport,
    SchemaCompatError,
    check_compatibility,
)


def schema(properties=None, required=None):
    result = {}
    if properties is not None:
        result["properties"] = properties
    if required is not None:
        result["required"] = required
    return result


class TestCompatibleChanges(unittest.TestCase):
    def test_identical_schemas_are_compatible(self) -> None:
        old = schema({"id": {"type": "integer"}, "name": {"type": "string"}}, ["id"])
        report = check_compatibility(old, copy.deepcopy(old))
        self.assertEqual(report, CompatReport())
        self.assertTrue(report.is_compatible)

    def test_empty_schemas_are_compatible(self) -> None:
        self.assertTrue(check_compatibility({}, {}).is_compatible)
        self.assertTrue(
            check_compatibility(schema({}, []), schema({}, [])).is_compatible
        )

    def test_adding_properties_and_required_keys_is_not_flagged(self) -> None:
        old = schema({"id": {"type": "integer"}})
        new = schema(
            {"id": {"type": "integer"}, "email": {"type": "string"}}, ["email"]
        )
        self.assertTrue(check_compatibility(old, new).is_compatible)

    def test_widening_types_is_compatible(self) -> None:
        cases = [
            ("string", ["string", "null"]),
            ("integer", "number"),
            (["integer", "null"], ["number", "null"]),
            ("object", None),
        ]
        for old_type, new_type in cases:
            with self.subTest(old=old_type, new=new_type):
                new_spec = {} if new_type is None else {"type": new_type}
                report = check_compatibility(
                    schema({"v": {"type": old_type}}), schema({"v": new_spec})
                )
                self.assertTrue(report.is_compatible)

    def test_removing_optional_property_is_not_flagged(self) -> None:
        old = schema({"id": {"type": "integer"}, "note": {"type": "string"}}, ["id"])
        new = schema({"id": {"type": "integer"}}, ["id"])
        self.assertTrue(check_compatibility(old, new).is_compatible)

    def test_required_key_kept_only_in_required_list_is_not_removed(self) -> None:
        old = schema({"id": {"type": "integer"}}, ["id"])
        new = schema({}, ["id"])
        self.assertTrue(check_compatibility(old, new).is_compatible)

    def test_required_key_kept_as_optional_property_is_not_removed(self) -> None:
        old = schema({"id": {"type": "integer"}}, ["id"])
        new = schema({"id": {"type": "integer"}})
        self.assertTrue(check_compatibility(old, new).is_compatible)

    def test_inputs_are_not_mutated(self) -> None:
        old = schema({"id": {"type": ["integer", "null"]}}, ["id", "name"])
        new = schema({"id": {"type": "integer"}})
        old_copy, new_copy = copy.deepcopy(old), copy.deepcopy(new)
        check_compatibility(old, new)
        self.assertEqual(old, old_copy)
        self.assertEqual(new, new_copy)


class TestIncompatibleChanges(unittest.TestCase):
    def test_removed_required_key(self) -> None:
        old = schema({"id": {"type": "integer"}, "name": {"type": "string"}}, ["id"])
        new = schema({"name": {"type": "string"}})
        report = check_compatibility(old, new)
        self.assertFalse(report.is_compatible)
        self.assertEqual(
            report.issues,
            (CompatIssue("id", REMOVED_REQUIRED, "required key 'id' was removed"),),
        )

    def test_removed_required_key_declared_only_in_required(self) -> None:
        report = check_compatibility(schema(required=["token"]), {})
        self.assertEqual([i.kind for i in report.issues], [REMOVED_REQUIRED])

    def test_narrowed_type(self) -> None:
        old = schema({"age": {"type": ["integer", "null"]}})
        new = schema({"age": {"type": "integer"}})
        self.assertEqual(
            check_compatibility(old, new).issues,
            (
                CompatIssue(
                    "age", NARROWED_TYPE, "type of 'age' no longer accepts: null"
                ),
            ),
        )

    def test_number_to_integer_is_narrowing(self) -> None:
        report = check_compatibility(
            schema({"price": {"type": "number"}}),
            schema({"price": {"type": "integer"}}),
        )
        self.assertEqual(
            report.issues[0].message, "type of 'price' no longer accepts: number"
        )

    def test_untyped_to_typed_lists_all_lost_types_sorted(self) -> None:
        report = check_compatibility(
            schema({"x": {}}), schema({"x": {"type": ["string", "null"]}})
        )
        self.assertEqual(
            report.issues[0].message,
            "type of 'x' no longer accepts: array, boolean, integer, number, object",
        )

    def test_changed_type(self) -> None:
        report = check_compatibility(
            schema({"id": {"type": "string"}}), schema({"id": {"type": "integer"}})
        )
        self.assertEqual(report.issues[0].kind, NARROWED_TYPE)

    def test_issues_are_sorted_by_key_then_kind(self) -> None:
        old = schema(
            {
                "zeta": {"type": "string"},
                "alpha": {"type": ["string", "null"]},
                "mid": {"type": "integer"},
            },
            ["zeta", "mid", "gone"],
        )
        new = schema({"alpha": {"type": "string"}, "mid": {"type": "boolean"}})
        report = check_compatibility(old, new)
        self.assertEqual(
            [(i.key, i.kind) for i in report.issues],
            [
                ("alpha", NARROWED_TYPE),
                ("gone", REMOVED_REQUIRED),
                ("mid", NARROWED_TYPE),
                ("zeta", REMOVED_REQUIRED),
            ],
        )

    def test_output_is_deterministic_regardless_of_input_order(self) -> None:
        old_a = schema(
            {"b": {"type": "string"}, "a": {"type": "number"}}, ["c", "b", "a"]
        )
        old_b = schema(
            {"a": {"type": "number"}, "b": {"type": "string"}}, ["a", "b", "c"]
        )
        new = schema({"a": {"type": "integer"}})
        self.assertEqual(check_compatibility(old_a, new), check_compatibility(old_b, new))


class TestInvalidInput(unittest.TestCase):
    def assert_invalid(self, old, new, fragment: str) -> None:
        with self.assertRaises(SchemaCompatError) as ctx:
            check_compatibility(old, new)
        self.assertIn(fragment, str(ctx.exception))

    def test_schema_must_be_mapping(self) -> None:
        for bad in (None, [], "schema", 3):
            with self.subTest(bad=bad):
                self.assert_invalid(bad, {}, "old schema must be a mapping")
                self.assert_invalid({}, bad, "new schema must be a mapping")

    def test_properties_must_be_mapping(self) -> None:
        self.assert_invalid({"properties": ["id"]}, {}, "'properties' must be a mapping")

    def test_property_names_must_be_non_empty_strings(self) -> None:
        for bad in ("", 1, None):
            with self.subTest(bad=bad):
                self.assert_invalid(
                    {}, schema({bad: {}}), "new schema: property names must be"
                )

    def test_property_spec_must_be_mapping(self) -> None:
        for bad in (True, "string", None):
            with self.subTest(bad=bad):
                self.assert_invalid(
                    schema({"id": bad}), {}, "property 'id' must be a mapping"
                )

    def test_required_must_be_list_of_strings(self) -> None:
        self.assert_invalid(schema(required="id"), {}, "'required' must be a list")
        self.assert_invalid(schema(required={"id"}), {}, "'required' must be a list")
        for bad in ("", 7, None):
            with self.subTest(bad=bad):
                self.assert_invalid(
                    schema(required=[bad]), {}, "'required' entries must be"
                )

    def test_required_rejects_duplicates(self) -> None:
        self.assert_invalid(schema(required=["id", "id"]), {}, "duplicate keys")

    def test_type_must_be_known_name_or_non_empty_list(self) -> None:
        for bad in ([], None, 5, {"string": True}):
            with self.subTest(bad=bad):
                self.assert_invalid(
                    schema({"id": {"type": bad}}), {}, "'type' must be a type name"
                )
        for bad in ("text", ["string", "float"], ["string", 1]):
            with self.subTest(bad=bad):
                self.assert_invalid(
                    {}, schema({"id": {"type": bad}}), "unknown JSON type"
                )

    def test_type_rejects_duplicates(self) -> None:
        self.assert_invalid(
            schema({"id": {"type": ["string", "string"]}}), {}, "duplicate names"
        )

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SchemaCompatError, ValueError))


if __name__ == "__main__":
    unittest.main()
