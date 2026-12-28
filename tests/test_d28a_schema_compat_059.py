import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28a_schema_compat_059 import (
    ISSUE_KINDS,
    JSON_TYPES,
    SchemaCompatError,
    SchemaIssue,
    check_schema_compat,
)


def kinds(issues) -> list[tuple[str, str]]:
    return [(i.property, i.kind) for i in issues]


class TestHappyPaths(unittest.TestCase):
    def test_identical_maps_have_no_issues(self) -> None:
        props = {"id": {"type": "integer", "required": True}, "name": {"type": "string"}}
        self.assertEqual(check_schema_compat(props, props), ())

    def test_added_optional_property_is_compatible(self) -> None:
        old = {"id": {"type": "integer", "required": True}}
        new = {"id": {"type": "integer", "required": True}, "note": {"type": "string"}}
        self.assertEqual(check_schema_compat(old, new), ())

    def test_removed_optional_property_is_compatible(self) -> None:
        old = {"id": {"type": "integer"}, "note": {"type": "string"}}
        new = {"id": {"type": "integer"}}
        self.assertEqual(check_schema_compat(old, new), ())

    def test_relaxing_required_to_optional_is_compatible(self) -> None:
        old = {"id": {"type": "integer", "required": True}}
        new = {"id": {"type": "integer", "required": False}}
        self.assertEqual(check_schema_compat(old, new), ())

    def test_widening_type_to_any_is_compatible(self) -> None:
        old = {"v": {"type": "string"}}
        new = {"v": {}}
        self.assertEqual(check_schema_compat(old, new), ())

    def test_integer_to_number_is_compatible(self) -> None:
        old = {"n": {"type": "integer"}}
        new = {"n": {"type": "number"}}
        self.assertEqual(check_schema_compat(old, new), ())

    def test_widening_union_is_compatible(self) -> None:
        old = {"v": {"type": "string"}}
        new = {"v": {"type": ["string", "null"]}}
        self.assertEqual(check_schema_compat(old, new), ())


class TestRemovedRequired(unittest.TestCase):
    def test_removed_required_property_is_flagged(self) -> None:
        old = {"id": {"type": "integer", "required": True}}
        issues = check_schema_compat(old, {})
        self.assertEqual(kinds(issues), [("id", "removed_required")])
        self.assertEqual(issues[0].detail, "required property removed")

    def test_removed_required_with_other_props_kept(self) -> None:
        old = {"id": {"required": True}, "name": {"type": "string"}}
        new = {"name": {"type": "string"}}
        self.assertEqual(kinds(check_schema_compat(old, new)), [("id", "removed_required")])

    def test_required_defaults_to_false(self) -> None:
        old = {"id": {"type": "integer"}}
        self.assertEqual(check_schema_compat(old, {}), ())

    def test_required_false_removal_not_flagged(self) -> None:
        old = {"id": {"type": "integer", "required": False}}
        self.assertEqual(check_schema_compat(old, {}), ())

    def test_removed_required_is_flagged_even_when_type_is_absent(self) -> None:
        old = {"blob": {"required": True}}
        self.assertEqual(kinds(check_schema_compat(old, {})), [("blob", "removed_required")])


class TestNarrowedType(unittest.TestCase):
    def test_string_to_integer_is_narrowed(self) -> None:
        issues = check_schema_compat({"v": {"type": "string"}}, {"v": {"type": "integer"}})
        self.assertEqual(kinds(issues), [("v", "narrowed_type")])
        self.assertIn("string", issues[0].detail)
        self.assertIn("integer", issues[0].detail)

    def test_number_to_integer_is_narrowed(self) -> None:
        issues = check_schema_compat({"n": {"type": "number"}}, {"n": {"type": "integer"}})
        self.assertEqual(kinds(issues), [("n", "narrowed_type")])

    def test_any_to_typed_is_narrowed(self) -> None:
        issues = check_schema_compat({"v": {}}, {"v": {"type": "string"}})
        self.assertEqual(kinds(issues), [("v", "narrowed_type")])
        self.assertIn("any", issues[0].detail)

    def test_union_dropping_member_is_narrowed(self) -> None:
        old = {"v": {"type": ["string", "null"]}}
        new = {"v": {"type": "string"}}
        issues = check_schema_compat(old, new)
        self.assertEqual(kinds(issues), [("v", "narrowed_type")])
        self.assertIn("null", issues[0].detail)

    def test_narrowing_without_required_change_keeps_required_flag_separate(self) -> None:
        old = {"v": {"type": "string", "required": True}}
        new = {"v": {"type": "integer", "required": True}}
        self.assertEqual(kinds(check_schema_compat(old, new)), [("v", "narrowed_type")])

    def test_same_type_in_different_order_is_not_narrowed(self) -> None:
        old = {"v": {"type": ["string", "null"]}}
        new = {"v": {"type": ["null", "string"]}}
        self.assertEqual(check_schema_compat(old, new), ())

    def test_duplicate_type_entries_are_tolerated(self) -> None:
        old = {"v": {"type": ["string", "string"]}}
        new = {"v": {"type": "string"}}
        self.assertEqual(check_schema_compat(old, new), ())


class TestOrderingAndMultipleIssues(unittest.TestCase):
    def test_issues_sorted_by_property_then_kind(self) -> None:
        old = {
            "zeta": {"type": "string", "required": True},
            "alpha": {"type": "string"},
            "mid": {"type": "number"},
        }
        new = {
            "alpha": {"type": "integer"},
            "mid": {"type": "integer"},
        }
        self.assertEqual(
            kinds(check_schema_compat(old, new)),
            [("alpha", "narrowed_type"), ("mid", "narrowed_type"), ("zeta", "removed_required")],
        )

    def test_same_property_both_issues_sorted_by_kind(self) -> None:
        old = {"a": {"type": "string", "required": True}, "b": {"type": "string"}}
        new = {"b": {"type": "integer"}}
        self.assertEqual(
            kinds(check_schema_compat(old, new)),
            [("a", "removed_required"), ("b", "narrowed_type")],
        )

    def test_output_is_deterministic_regardless_of_insertion_order(self) -> None:
        old_a = {"x": {"type": "string", "required": True}, "y": {"type": "number"}}
        old_b = {"y": {"type": "number"}, "x": {"type": "string", "required": True}}
        new = {"y": {"type": "integer"}}
        self.assertEqual(check_schema_compat(old_a, new), check_schema_compat(old_b, new))

    def test_result_is_tuple_of_schema_issues(self) -> None:
        issues = check_schema_compat({"a": {"required": True}}, {})
        self.assertIsInstance(issues, tuple)
        self.assertIsInstance(issues[0], SchemaIssue)


class TestEmptyAndBoundary(unittest.TestCase):
    def test_both_empty(self) -> None:
        self.assertEqual(check_schema_compat({}, {}), ())

    def test_empty_old_any_new_is_compatible(self) -> None:
        self.assertEqual(check_schema_compat({}, {"a": {"type": "string", "required": True}}), ())

    def test_empty_new_with_optional_old_is_compatible(self) -> None:
        self.assertEqual(check_schema_compat({"a": {"type": "string"}}, {}), ())

    def test_property_with_empty_spec_is_valid(self) -> None:
        self.assertEqual(check_schema_compat({"a": {}}, {"a": {}}), ())

    def test_single_element_type_list_equals_string(self) -> None:
        self.assertEqual(
            check_schema_compat({"a": {"type": ["string"]}}, {"a": {"type": "string"}}), ()
        )

    def test_all_json_types_accepted_in_union(self) -> None:
        union = sorted(JSON_TYPES)
        self.assertEqual(check_schema_compat({"a": {"type": union}}, {"a": {"type": union}}), ())

    def test_whole_union_to_single_type_flags_every_lost_type(self) -> None:
        issues = check_schema_compat({"a": {"type": sorted(JSON_TYPES)}}, {"a": {"type": "string"}})
        self.assertEqual(kinds(issues), [("a", "narrowed_type")])
        for name in JSON_TYPES - {"string"}:
            self.assertIn(name, issues[0].detail)

    def test_issue_kinds_constant(self) -> None:
        self.assertEqual(ISSUE_KINDS, ("removed_required", "narrowed_type"))

    def test_issue_is_frozen(self) -> None:
        issue = check_schema_compat({"a": {"required": True}}, {})[0]
        with self.assertRaises(FrozenInstanceError):
            issue.property = "other"  # type: ignore[misc]


class TestInvalidInput(unittest.TestCase):
    def assertInvalid(self, old, new, fragment: str) -> None:
        with self.assertRaises(SchemaCompatError) as ctx:
            check_schema_compat(old, new)
        self.assertIn(fragment, str(ctx.exception))

    def test_schema_compat_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SchemaCompatError, ValueError))

    def test_old_not_mapping(self) -> None:
        self.assertInvalid([], {}, "old must be a mapping, got list")

    def test_new_not_mapping(self) -> None:
        self.assertInvalid({}, None, "new must be a mapping, got NoneType")

    def test_empty_property_name(self) -> None:
        self.assertInvalid({"": {}}, {}, "non-empty strings")

    def test_non_string_property_name(self) -> None:
        self.assertInvalid({1: {}}, {}, "non-empty strings")

    def test_property_spec_not_mapping(self) -> None:
        self.assertInvalid({"a": "string"}, {}, "property 'a' must be a mapping, got str")

    def test_new_property_spec_not_mapping(self) -> None:
        self.assertInvalid({}, {"a": None}, "new: property 'a' must be a mapping")

    def test_unknown_type_name(self) -> None:
        self.assertInvalid({"a": {"type": "float"}}, {}, "unknown type 'float'")

    def test_non_string_type_item(self) -> None:
        self.assertInvalid({"a": {"type": ["string", 3]}}, {}, "unknown type 3")

    def test_empty_type_list(self) -> None:
        self.assertInvalid({"a": {"type": []}}, {}, "non-empty list")

    def test_type_wrong_container(self) -> None:
        self.assertInvalid({"a": {"type": 5}}, {}, "type must be a type name")

    def test_required_not_bool(self) -> None:
        self.assertInvalid({"a": {"required": "yes"}}, {}, "'required' must be a bool, got str")

    def test_required_int_is_not_bool(self) -> None:
        self.assertInvalid({"a": {"required": 1}}, {}, "'required' must be a bool, got int")

    def test_error_names_the_side(self) -> None:
        self.assertInvalid({}, {"a": {"type": "nope"}}, "new:")


if __name__ == "__main__":
    unittest.main()
