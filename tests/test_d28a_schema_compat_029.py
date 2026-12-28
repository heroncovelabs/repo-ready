import unittest

from repo_ready.d28a_schema_compat_029 import (
    KIND_NARROWED_TYPE,
    KIND_REMOVED_REQUIRED,
    CompatibilityIssue,
    CompatibilityReport,
    check_schema_compat,
)


class TestHappyPaths(unittest.TestCase):
    def test_identical_schemas_are_compatible(self) -> None:
        props = {"id": {"type": "integer"}, "name": {"type": "string"}}
        report = check_schema_compat(props, props, ["id"])
        self.assertTrue(report.compatible)
        self.assertEqual(report.issues, ())

    def test_added_optional_property_is_compatible(self) -> None:
        old = {"id": {"type": "integer"}}
        new = {"id": {"type": "integer"}, "extra": {"type": "string"}}
        self.assertTrue(check_schema_compat(old, new, ["id"]).compatible)

    def test_removed_optional_property_is_compatible(self) -> None:
        old = {"id": {"type": "integer"}, "note": {"type": "string"}}
        new = {"id": {"type": "integer"}}
        self.assertTrue(check_schema_compat(old, new, ["id"]).compatible)

    def test_widening_type_is_compatible(self) -> None:
        old = {"n": {"type": "integer"}}
        new = {"n": {"type": "number"}}
        self.assertTrue(check_schema_compat(old, new).compatible)

    def test_adding_type_alternative_is_compatible(self) -> None:
        old = {"v": {"type": "string"}}
        new = {"v": {"type": ["string", "null"]}}
        self.assertTrue(check_schema_compat(old, new).compatible)

    def test_dropping_type_constraint_is_compatible(self) -> None:
        old = {"v": {"type": "string"}}
        new = {"v": {"description": "anything"}}
        self.assertTrue(check_schema_compat(old, new).compatible)

    def test_relaxing_required_is_compatible(self) -> None:
        props = {"id": {"type": "integer"}}
        self.assertTrue(check_schema_compat(props, props, [], new_required=["id"]).compatible)
        self.assertTrue(check_schema_compat(props, props, ["id"], new_required=[]).compatible)

    def test_extra_schema_keywords_are_ignored(self) -> None:
        old = {"v": {"type": "string", "maxLength": 10}}
        new = {"v": {"type": "string", "maxLength": 3}}
        self.assertTrue(check_schema_compat(old, new).compatible)


class TestEmptyAndBoundary(unittest.TestCase):
    def test_both_empty(self) -> None:
        report = check_schema_compat({}, {})
        self.assertIsInstance(report, CompatibilityReport)
        self.assertTrue(report.compatible)

    def test_empty_old_any_new_is_compatible(self) -> None:
        self.assertTrue(check_schema_compat({}, {"a": {"type": "string"}}, []).compatible)

    def test_all_removed_when_all_required(self) -> None:
        old = {"a": {"type": "string"}, "b": {"type": "string"}}
        report = check_schema_compat(old, {}, ["a", "b"])
        self.assertEqual([i.property_name for i in report.issues], ["a", "b"])

    def test_empty_type_string_is_unknown_type(self) -> None:
        with self.assertRaises(ValueError):
            check_schema_compat({"a": {"type": ""}}, {"a": {"type": "string"}})

    def test_empty_schema_mapping_is_unconstrained(self) -> None:
        self.assertTrue(check_schema_compat({"a": {}}, {"a": {}}).compatible)

    def test_required_name_without_property_entry_is_flagged_when_absent_from_new(self) -> None:
        report = check_schema_compat({}, {}, ["ghost"])
        self.assertEqual([i.kind for i in report.issues], [KIND_REMOVED_REQUIRED])

    def test_required_name_without_property_entry_kept_is_compatible(self) -> None:
        self.assertTrue(check_schema_compat({}, {"ghost": {}}, ["ghost"]).compatible)


class TestRemovedRequired(unittest.TestCase):
    def test_removed_required_key_is_flagged(self) -> None:
        old = {"id": {"type": "integer"}, "name": {"type": "string"}}
        new = {"name": {"type": "string"}}
        report = check_schema_compat(old, new, ["id"])
        self.assertFalse(report.compatible)
        self.assertEqual(
            report.issues,
            (CompatibilityIssue(KIND_REMOVED_REQUIRED, "id", "required property 'id' was removed"),),
        )

    def test_removed_required_key_without_type_is_flagged(self) -> None:
        report = check_schema_compat({"id": {}}, {}, ["id"])
        self.assertEqual([i.kind for i in report.issues], [KIND_REMOVED_REQUIRED])

    def test_removed_optional_key_not_flagged(self) -> None:
        report = check_schema_compat({"id": {}, "x": {}}, {"id": {}}, ["id"])
        self.assertTrue(report.compatible)

    def test_required_key_still_present_is_not_removed(self) -> None:
        report = check_schema_compat({"id": {}}, {"id": {}}, ["id"])
        self.assertTrue(report.compatible)


class TestNarrowedType(unittest.TestCase):
    def test_number_to_integer_is_narrowing(self) -> None:
        report = check_schema_compat({"n": {"type": "number"}}, {"n": {"type": "integer"}})
        self.assertEqual([i.kind for i in report.issues], [KIND_NARROWED_TYPE])
        self.assertEqual(report.issues[0].property_name, "n")

    def test_string_to_integer_is_narrowing(self) -> None:
        report = check_schema_compat({"v": {"type": "string"}}, {"v": {"type": "integer"}})
        self.assertFalse(report.compatible)

    def test_union_to_single_member_is_narrowing(self) -> None:
        old = {"v": {"type": ["string", "null"]}}
        new = {"v": {"type": "string"}}
        report = check_schema_compat(old, new)
        self.assertEqual([i.kind for i in report.issues], [KIND_NARROWED_TYPE])
        self.assertIn("'null'", report.issues[0].detail)

    def test_added_constraint_is_narrowing(self) -> None:
        report = check_schema_compat({"v": {}}, {"v": {"type": "string"}})
        self.assertEqual([i.kind for i in report.issues], [KIND_NARROWED_TYPE])

    def test_same_type_list_order_insensitive(self) -> None:
        old = {"v": {"type": ["string", "null"]}}
        new = {"v": {"type": ["null", "string"]}}
        self.assertTrue(check_schema_compat(old, new).compatible)

    def test_integer_to_number_with_integer_kept_is_compatible(self) -> None:
        old = {"v": {"type": ["integer", "string"]}}
        new = {"v": {"type": ["number", "string"]}}
        self.assertTrue(check_schema_compat(old, new).compatible)


class TestOrderingAndCombined(unittest.TestCase):
    def test_issues_sorted_by_property_then_kind(self) -> None:
        old = {
            "z": {"type": "string"},
            "b": {"type": "number"},
            "a": {"type": "string"},
        }
        new = {
            "z": {"type": "integer"},
            "b": {"type": "integer"},
        }
        report = check_schema_compat(old, new, ["a", "b"])
        keys = [(i.property_name, i.kind) for i in report.issues]
        self.assertEqual(
            keys,
            [
                ("a", KIND_REMOVED_REQUIRED),
                ("b", KIND_NARROWED_TYPE),
                ("z", KIND_NARROWED_TYPE),
            ],
        )

    def test_same_property_both_kinds_ordered_by_kind(self) -> None:
        old = {"a": {"type": "number"}}
        report = check_schema_compat(old, {}, ["a"])
        self.assertEqual([i.kind for i in report.issues], [KIND_REMOVED_REQUIRED])

    def test_deterministic_across_calls(self) -> None:
        old = {f"p{i}": {"type": "number"} for i in range(20)}
        new = {f"p{i}": {"type": "integer"} for i in range(20)}
        req = [f"p{i}" for i in range(0, 20, 3)]
        first = check_schema_compat(old, new, req)
        for _ in range(3):
            self.assertEqual(check_schema_compat(old, new, list(reversed(req))), first)

    def test_report_is_frozen(self) -> None:
        report = check_schema_compat({}, {})
        with self.assertRaises(AttributeError):
            report.issues = ()  # type: ignore[misc]


class TestInvalidInputs(unittest.TestCase):
    def test_old_properties_not_mapping(self) -> None:
        with self.assertRaises(TypeError):
            check_schema_compat(["a"], {})  # type: ignore[arg-type]

    def test_new_properties_not_mapping(self) -> None:
        with self.assertRaises(TypeError):
            check_schema_compat({}, None)  # type: ignore[arg-type]

    def test_property_name_not_str(self) -> None:
        with self.assertRaises(TypeError):
            check_schema_compat({1: {}}, {})  # type: ignore[dict-item]

    def test_property_name_empty(self) -> None:
        with self.assertRaises(ValueError):
            check_schema_compat({"": {}}, {})

    def test_property_schema_not_mapping(self) -> None:
        with self.assertRaises(TypeError):
            check_schema_compat({"a": "string"}, {})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            check_schema_compat({}, {"a": ["string"]})  # type: ignore[dict-item]

    def test_unknown_type_name(self) -> None:
        with self.assertRaises(ValueError):
            check_schema_compat({"a": {"type": "float"}}, {})

    def test_type_wrong_container(self) -> None:
        with self.assertRaises(TypeError):
            check_schema_compat({"a": {"type": 5}}, {})

    def test_type_list_empty(self) -> None:
        with self.assertRaises(ValueError):
            check_schema_compat({"a": {"type": []}}, {})

    def test_type_list_non_str_entry(self) -> None:
        with self.assertRaises(TypeError):
            check_schema_compat({"a": {"type": ["string", 1]}}, {})

    def test_type_list_duplicate_entries(self) -> None:
        with self.assertRaises(ValueError):
            check_schema_compat({"a": {"type": ["string", "string"]}}, {})

    def test_new_type_invalid_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            check_schema_compat({"a": {"type": "string"}}, {"a": {"type": "any"}})

    def test_required_as_bare_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            check_schema_compat({}, {}, "id")  # type: ignore[arg-type]

    def test_required_not_iterable_rejected(self) -> None:
        with self.assertRaises(TypeError):
            check_schema_compat({}, {}, 5)  # type: ignore[arg-type]

    def test_required_entry_not_str(self) -> None:
        with self.assertRaises(TypeError):
            check_schema_compat({}, {}, [1])  # type: ignore[list-item]

    def test_required_entry_empty(self) -> None:
        with self.assertRaises(ValueError):
            check_schema_compat({}, {}, [""])

    def test_required_duplicates_rejected(self) -> None:
        with self.assertRaises(ValueError):
            check_schema_compat({}, {}, ["a", "a"])

    def test_new_required_validated(self) -> None:
        with self.assertRaises(ValueError):
            check_schema_compat({}, {}, [], new_required=["x", "x"])
        with self.assertRaises(TypeError):
            check_schema_compat({}, {}, [], new_required=[None])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
