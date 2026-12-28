import unittest

from repo_ready.d28a_schema_compat_139 import (
    ISSUE_KINDS,
    JSON_TYPES,
    SchemaIssue,
    check_schema_compat,
)


def kinds(issues):
    return [(i.path, i.kind) for i in issues]


class TestCheckSchemaCompat(unittest.TestCase):
    def test_identical_schemas_have_no_issues(self) -> None:
        schema = {"properties": {"a": {"type": "string"}}, "required": ["a"]}
        self.assertEqual(check_schema_compat(schema, schema), ())

    def test_empty_schemas_have_no_issues(self) -> None:
        self.assertEqual(check_schema_compat({}, {}), ())

    def test_returns_tuple_of_schema_issues(self) -> None:
        issues = check_schema_compat({"required": ["a"]}, {})
        self.assertIsInstance(issues, tuple)
        self.assertIsInstance(issues[0], SchemaIssue)

    def test_removed_required_key_is_flagged(self) -> None:
        old = {"properties": {"a": {}}, "required": ["a"]}
        issues = check_schema_compat(old, {"properties": {}})
        self.assertEqual(kinds(issues), [("#", "required_key_removed")])
        self.assertIn("'a'", issues[0].message)

    def test_required_key_missing_from_old_properties_is_still_flagged(self) -> None:
        issues = check_schema_compat({"required": ["ghost"]}, {})
        self.assertEqual(kinds(issues), [("#", "required_key_removed")])

    def test_removed_optional_key_is_not_flagged(self) -> None:
        old = {"properties": {"a": {}, "b": {}}, "required": ["a"]}
        self.assertEqual(check_schema_compat(old, {"properties": {"a": {}}, "required": ["a"]}), ())

    def test_required_key_relaxed_to_optional_is_not_flagged(self) -> None:
        old = {"properties": {"a": {}}, "required": ["a"]}
        self.assertEqual(check_schema_compat(old, {"properties": {"a": {}}, "required": []}), ())

    def test_newly_required_key_is_not_flagged(self) -> None:
        old = {"properties": {"a": {}}}
        self.assertEqual(check_schema_compat(old, {"properties": {"a": {}}, "required": ["a"]}), ())

    def test_type_narrowed_from_list_to_single(self) -> None:
        old = {"properties": {"a": {"type": ["string", "null"]}}}
        new = {"properties": {"a": {"type": "string"}}}
        issues = check_schema_compat(old, new)
        self.assertEqual(kinds(issues), [("#/properties/a", "type_narrowed")])
        self.assertIn("'null'", issues[0].message)

    def test_type_widened_is_not_flagged(self) -> None:
        old = {"properties": {"a": {"type": "string"}}}
        new = {"properties": {"a": {"type": ["string", "null"]}}}
        self.assertEqual(check_schema_compat(old, new), ())

    def test_type_changed_to_other_type_is_flagged(self) -> None:
        old = {"properties": {"a": {"type": "string"}}}
        new = {"properties": {"a": {"type": "integer"}}}
        self.assertEqual(kinds(check_schema_compat(old, new)), [("#/properties/a", "type_narrowed")])

    def test_number_covers_integer(self) -> None:
        old = {"properties": {"a": {"type": "integer"}}}
        new = {"properties": {"a": {"type": "number"}}}
        self.assertEqual(check_schema_compat(old, new), ())

    def test_integer_does_not_cover_number(self) -> None:
        old = {"properties": {"a": {"type": "number"}}}
        new = {"properties": {"a": {"type": "integer"}}}
        self.assertEqual(kinds(check_schema_compat(old, new)), [("#/properties/a", "type_narrowed")])

    def test_missing_type_in_new_is_widening(self) -> None:
        old = {"properties": {"a": {"type": "string"}}}
        new = {"properties": {"a": {}}}
        self.assertEqual(check_schema_compat(old, new), ())

    def test_missing_type_in_old_narrowed_by_typed_new(self) -> None:
        old = {"properties": {"a": {}}}
        new = {"properties": {"a": {"type": "string"}}}
        self.assertEqual(kinds(check_schema_compat(old, new)), [("#/properties/a", "type_narrowed")])

    def test_same_type_is_not_flagged(self) -> None:
        schema = {"properties": {"a": {"type": ["string", "null"]}}}
        self.assertEqual(check_schema_compat(schema, schema), ())

    def test_nested_properties_are_checked_with_path(self) -> None:
        old = {"properties": {"user": {"properties": {"name": {"type": "string"}}, "required": ["name"]}}}
        new = {"properties": {"user": {"properties": {"name": {"type": "integer"}}}}}
        issues = check_schema_compat(old, new)
        self.assertEqual(kinds(issues), [("#/properties/user/properties/name", "type_narrowed")])

    def test_nested_removed_required_key_is_flagged(self) -> None:
        old = {"properties": {"user": {"properties": {"id": {}}, "required": ["id"]}}}
        new = {"properties": {"user": {"properties": {}}}}
        self.assertEqual(kinds(check_schema_compat(old, new)), [("#/properties/user", "required_key_removed")])

    def test_removed_parent_property_is_not_recursed(self) -> None:
        old = {"properties": {"user": {"properties": {"id": {"type": "string"}}, "required": ["id"]}}}
        self.assertEqual(check_schema_compat(old, {}), ())

    def test_output_is_sorted_by_path_then_kind(self) -> None:
        old = {
            "properties": {
                "z": {"type": "string"},
                "b": {"type": ["string", "null"], "properties": {}},
                "a": {"type": "string"},
            },
            "required": ["q", "p"],
        }
        new = {"properties": {"z": {"type": "integer"}, "b": {"type": "string"}, "a": {"type": "number"}}}
        issues = check_schema_compat(old, new)
        self.assertEqual(
            kinds(issues),
            [
                ("#", "required_key_removed"),
                ("#", "required_key_removed"),
                ("#/properties/a", "type_narrowed"),
                ("#/properties/b", "type_narrowed"),
                ("#/properties/z", "type_narrowed"),
            ],
        )
        self.assertEqual([i.message for i in issues[:2]], ["required property 'p' was removed", "required property 'q' was removed"])

    def test_repeated_calls_are_deterministic(self) -> None:
        old = {"properties": {"a": {"type": "string"}, "b": {"type": "string"}}, "required": ["b", "a"]}
        first = check_schema_compat(old, {})
        self.assertEqual(first, check_schema_compat(old, {}))

    def test_duplicate_required_entries_report_once(self) -> None:
        issues = check_schema_compat({"required": ["a", "a"]}, {})
        self.assertEqual(len(issues), 1)


class TestInvalidInput(unittest.TestCase):
    def test_non_mapping_old_raises_type_error(self) -> None:
        with self.assertRaisesRegex(TypeError, "old schema must be a mapping"):
            check_schema_compat([], {})

    def test_non_mapping_new_raises_type_error(self) -> None:
        with self.assertRaisesRegex(TypeError, "new schema must be a mapping"):
            check_schema_compat({}, None)

    def test_properties_not_mapping_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "old 'properties'"):
            check_schema_compat({"properties": []}, {})

    def test_new_properties_not_mapping_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "new 'properties'"):
            check_schema_compat({}, {"properties": "x"})

    def test_property_schema_not_mapping_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "property 'a' at #"):
            check_schema_compat({"properties": {"a": "string"}}, {})

    def test_non_string_property_name_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be a string"):
            check_schema_compat({"properties": {1: {}}}, {})

    def test_required_not_list_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "'required' at #"):
            check_schema_compat({"required": "a"}, {})

    def test_required_with_non_string_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "list of strings"):
            check_schema_compat({"required": ["a", 2]}, {})

    def test_unknown_type_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown type 'float'"):
            check_schema_compat({"properties": {"a": {"type": "float"}}}, {"properties": {"a": {}}})

    def test_empty_type_list_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-empty"):
            check_schema_compat({"properties": {"a": {"type": []}}}, {"properties": {"a": {}}})

    def test_non_string_type_entry_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown type 1"):
            check_schema_compat({"properties": {"a": {"type": [1]}}}, {"properties": {"a": {}}})

    def test_type_not_string_or_list_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-empty"):
            check_schema_compat({"properties": {"a": {"type": 5}}}, {"properties": {"a": {}}})


class TestConstants(unittest.TestCase):
    def test_json_types_are_the_seven_primitives(self) -> None:
        self.assertEqual(
            JSON_TYPES,
            {"null", "boolean", "integer", "number", "string", "array", "object"},
        )

    def test_issue_kinds(self) -> None:
        self.assertEqual(ISSUE_KINDS, ("required_key_removed", "type_narrowed"))

    def test_schema_issue_is_frozen(self) -> None:
        issue = SchemaIssue("#", "type_narrowed", "m")
        with self.assertRaises(AttributeError):
            issue.path = "x"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
