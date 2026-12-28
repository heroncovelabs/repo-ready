import copy
import unittest

from repo_ready.d28a_schema_compat_149 import (
    ISSUE_KINDS,
    JSON_TYPES,
    CompatIssue,
    CompatReport,
    SchemaCompatError,
    check_schema_compat,
)


def kinds(report: CompatReport) -> list[tuple[str, str]]:
    return [(issue.key, issue.kind) for issue in report.issues]


class TestHappyPaths(unittest.TestCase):
    def test_identical_maps_are_compatible(self) -> None:
        props = {"id": {"type": "integer", "required": True}, "name": {"type": "string"}}
        report = check_schema_compat(props, props)
        self.assertTrue(report.compatible)
        self.assertEqual(report.issues, ())

    def test_removed_required_key_is_flagged(self) -> None:
        old = {"id": {"type": "integer", "required": True}}
        report = check_schema_compat(old, {})
        self.assertFalse(report.compatible)
        self.assertEqual(
            report.issues,
            (
                CompatIssue(
                    key="id",
                    kind="removed_required",
                    old_types=("integer",),
                    new_types=(),
                    message="required property 'id' was removed",
                ),
            ),
        )

    def test_removed_optional_key_is_not_flagged(self) -> None:
        old = {"nick": {"type": "string"}, "tag": {"type": "string", "required": False}}
        self.assertTrue(check_schema_compat(old, {}).compatible)

    def test_narrowed_type_is_flagged(self) -> None:
        old = {"value": {"type": ["string", "null"]}}
        new = {"value": {"type": "string"}}
        (issue,) = check_schema_compat(old, new).issues
        self.assertEqual(issue.kind, "narrowed_type")
        self.assertEqual(issue.old_types, ("null", "string"))
        self.assertEqual(issue.new_types, ("string",))
        self.assertEqual(
            issue.message, "property 'value' type narrowed from null|string to string"
        )

    def test_changed_type_counts_as_narrowing(self) -> None:
        report = check_schema_compat({"a": {"type": "string"}}, {"a": {"type": "boolean"}})
        self.assertEqual(kinds(report), [("a", "narrowed_type")])

    def test_widened_type_is_compatible(self) -> None:
        old = {"value": {"type": "string"}}
        new = {"value": {"type": ["string", "null"]}}
        self.assertTrue(check_schema_compat(old, new).compatible)

    def test_integer_is_covered_by_number(self) -> None:
        old = {"n": {"type": "integer"}}
        new = {"n": {"type": "number"}}
        self.assertTrue(check_schema_compat(old, new).compatible)

    def test_number_to_integer_is_narrowing(self) -> None:
        old = {"n": {"type": "number"}}
        new = {"n": {"type": "integer"}}
        self.assertEqual(kinds(check_schema_compat(old, new)), [("n", "narrowed_type")])

    def test_added_keys_are_compatible(self) -> None:
        new = {"extra": {"type": "string", "required": True}}
        self.assertTrue(check_schema_compat({}, new).compatible)

    def test_required_flag_change_on_kept_key_is_not_flagged(self) -> None:
        old = {"id": {"type": "string", "required": True}}
        new = {"id": {"type": "string"}}
        self.assertTrue(check_schema_compat(old, new).compatible)

    def test_extra_spec_keys_are_ignored(self) -> None:
        old = {"id": {"type": "string", "description": "old", "format": "uuid"}}
        new = {"id": {"type": "string", "description": "new"}}
        self.assertTrue(check_schema_compat(old, new).compatible)


class TestEdgeCases(unittest.TestCase):
    def test_both_empty(self) -> None:
        self.assertEqual(check_schema_compat({}, {}), CompatReport(issues=()))

    def test_missing_type_accepts_everything(self) -> None:
        self.assertTrue(check_schema_compat({"a": {"type": "string"}}, {"a": {}}).compatible)
        self.assertTrue(check_schema_compat({"a": {}}, {"a": {}}).compatible)

    def test_adding_type_to_untyped_property_is_narrowing(self) -> None:
        (issue,) = check_schema_compat({"a": {}}, {"a": {"type": "string"}}).issues
        self.assertEqual(issue.kind, "narrowed_type")
        self.assertEqual(issue.old_types, ())
        self.assertEqual(issue.message, "property 'a' type narrowed from any to string")

    def test_removed_untyped_required_key(self) -> None:
        (issue,) = check_schema_compat({"a": {"required": True}}, {}).issues
        self.assertEqual((issue.kind, issue.old_types), ("removed_required", ()))

    def test_all_json_types_accepted(self) -> None:
        props = {"a": {"type": sorted(JSON_TYPES)}}
        self.assertTrue(check_schema_compat(props, props).compatible)

    def test_output_is_sorted_by_key_regardless_of_input_order(self) -> None:
        old = {
            "zeta": {"type": "string", "required": True},
            "alpha": {"type": ["string", "integer"]},
            "mid": {"type": "number", "required": True},
        }
        new = {"mid": {"type": "integer"}, "alpha": {"type": "string"}}
        expected = [
            ("alpha", "narrowed_type"),
            ("mid", "narrowed_type"),
            ("zeta", "removed_required"),
        ]
        self.assertEqual(kinds(check_schema_compat(old, new)), expected)
        reordered = dict(reversed(list(old.items())))
        self.assertEqual(kinds(check_schema_compat(reordered, new)), expected)

    def test_type_list_order_does_not_matter(self) -> None:
        old = {"a": {"type": ["null", "string"]}}
        new = {"a": {"type": ["string", "null"]}}
        self.assertTrue(check_schema_compat(old, new).compatible)

    def test_inputs_are_not_mutated(self) -> None:
        old = {"a": {"type": ["string", "null"], "required": True}}
        new = {"a": {"type": ["string"]}}
        old_copy, new_copy = copy.deepcopy(old), copy.deepcopy(new)
        check_schema_compat(old, new)
        self.assertEqual((old, new), (old_copy, new_copy))

    def test_issue_kinds_constant(self) -> None:
        self.assertEqual(ISSUE_KINDS, ("removed_required", "narrowed_type"))


class TestInvalidInput(unittest.TestCase):
    def assert_error(self, old, new, fragment: str) -> None:
        with self.assertRaises(SchemaCompatError) as ctx:
            check_schema_compat(old, new)
        self.assertIn(fragment, str(ctx.exception))

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SchemaCompatError, ValueError))

    def test_non_mapping_properties(self) -> None:
        self.assert_error([], {}, "old properties must be a mapping, got list")
        self.assert_error({}, None, "new properties must be a mapping, got NoneType")

    def test_bad_property_names(self) -> None:
        self.assert_error({"": {}}, {}, "old property names must be non-empty strings")
        self.assert_error({}, {1: {}}, "new property names must be non-empty strings, got 1")

    def test_non_mapping_spec(self) -> None:
        self.assert_error({"a": "string"}, {}, "old property 'a': spec must be a mapping, got str")

    def test_non_boolean_required(self) -> None:
        self.assert_error({"a": {"required": 1}}, {}, "'required' must be a boolean")
        self.assert_error({}, {"a": {"required": "yes"}}, "new property 'a'")

    def test_bad_type_shape(self) -> None:
        self.assert_error({"a": {"type": []}}, {}, "'type' must be a string or a non-empty list")
        self.assert_error({"a": {"type": None}}, {}, "'type' must be a string or a non-empty list")
        self.assert_error({"a": {"type": ("string",)}}, {}, "non-empty list")

    def test_unknown_type_names(self) -> None:
        self.assert_error({"a": {"type": "str"}}, {}, "old property 'a': unknown type 'str'")
        self.assert_error({}, {"a": {"type": ["string", 3]}}, "unknown type 3")

    def test_duplicate_type_names(self) -> None:
        self.assert_error({"a": {"type": ["string", "string"]}}, {}, "duplicate type names")

    def test_new_side_is_validated_even_without_overlap(self) -> None:
        self.assert_error({"a": {"type": "string"}}, {"b": {"type": "bogus"}}, "new property 'b'")


if __name__ == "__main__":
    unittest.main()
