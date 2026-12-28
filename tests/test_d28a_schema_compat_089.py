import copy
import json
import unittest

from repo_ready.d28a_schema_compat_089 import (
    JSON_TYPES,
    REQUIRED_REMOVED,
    TYPE_NARROWED,
    CompatIssue,
    CompatReport,
    check_schema_compat,
)

OLD = {
    "id": {"type": "integer"},
    "name": {"type": "string"},
    "note": {"type": ["string", "null"]},
    "score": {"type": "number"},
}


def _kinds(report):
    return [(issue.kind, issue.key) for issue in report.issues]


class TestHappyPaths(unittest.TestCase):
    def test_identical_maps_are_compatible(self) -> None:
        report = check_schema_compat(OLD, copy.deepcopy(OLD), required=["id", "name"])
        self.assertIsInstance(report, CompatReport)
        self.assertEqual(report.issues, ())
        self.assertTrue(report.is_compatible)

    def test_added_property_is_compatible(self) -> None:
        new = {**OLD, "email": {"type": "string"}}
        self.assertTrue(check_schema_compat(OLD, new, required=["id"]).is_compatible)

    def test_removed_optional_property_is_not_flagged(self) -> None:
        new = {k: v for k, v in OLD.items() if k != "note"}
        self.assertEqual(check_schema_compat(OLD, new, required=["id"]).issues, ())

    def test_removed_required_property_is_flagged(self) -> None:
        new = {k: v for k, v in OLD.items() if k != "name"}
        report = check_schema_compat(OLD, new, required=["id", "name"])
        self.assertEqual(_kinds(report), [(REQUIRED_REMOVED, "name")])
        self.assertEqual(report.issues[0].message, "required property 'name' was removed")
        self.assertEqual(report.issues[0].lost_types, ())
        self.assertFalse(report.is_compatible)

    def test_type_narrowed_from_union(self) -> None:
        new = {**OLD, "note": {"type": "string"}}
        report = check_schema_compat(OLD, new)
        self.assertEqual(_kinds(report), [(TYPE_NARROWED, "note")])
        self.assertEqual(report.issues[0].lost_types, ("null",))
        self.assertIn("null", report.issues[0].message)

    def test_type_widened_is_compatible(self) -> None:
        new = {**OLD, "name": {"type": ["string", "null"]}}
        self.assertTrue(check_schema_compat(OLD, new).is_compatible)

    def test_type_replaced_is_narrowing(self) -> None:
        new = {**OLD, "name": {"type": "boolean"}}
        report = check_schema_compat(OLD, new)
        self.assertEqual(report.issues[0].lost_types, ("string",))

    def test_integer_to_number_is_widening(self) -> None:
        new = {**OLD, "id": {"type": "number"}}
        self.assertTrue(check_schema_compat(OLD, new).is_compatible)

    def test_number_to_integer_is_narrowing(self) -> None:
        new = {**OLD, "score": {"type": "integer"}}
        report = check_schema_compat(OLD, new)
        self.assertEqual(_kinds(report), [(TYPE_NARROWED, "score")])
        self.assertEqual(report.issues[0].lost_types, ("number",))


class TestEdgeCases(unittest.TestCase):
    def test_empty_maps(self) -> None:
        self.assertTrue(check_schema_compat({}, {}).is_compatible)

    def test_everything_removed(self) -> None:
        report = check_schema_compat(OLD, {}, required=["name", "id"])
        self.assertEqual(_kinds(report), [(REQUIRED_REMOVED, "id"), (REQUIRED_REMOVED, "name")])

    def test_missing_type_accepts_everything(self) -> None:
        self.assertTrue(check_schema_compat({"x": {"type": "string"}}, {"x": {}}).is_compatible)
        report = check_schema_compat({"x": {}}, {"x": {"type": "string"}})
        self.assertEqual(
            report.issues[0].lost_types,
            tuple(sorted(JSON_TYPES - {"string"})),
        )

    def test_tuple_type_and_order_are_ignored(self) -> None:
        old = {"x": {"type": ["null", "string"]}}
        new = {"x": {"type": ("string", "null")}}
        self.assertTrue(check_schema_compat(old, new).is_compatible)

    def test_required_accepts_any_iterable(self) -> None:
        report = check_schema_compat(OLD, {}, required=iter(("id",)))
        self.assertEqual(_kinds(report), [(REQUIRED_REMOVED, "id")])

    def test_output_is_sorted_by_key(self) -> None:
        old = {"b": {"type": "string"}, "a": {"type": "number"}, "c": {"type": "null"}}
        new = {"b": {"type": "null"}, "a": {"type": "integer"}}
        report = check_schema_compat(old, new, required=["c"])
        self.assertEqual(
            _kinds(report),
            [(TYPE_NARROWED, "a"), (TYPE_NARROWED, "b"), (REQUIRED_REMOVED, "c")],
        )

    def test_result_is_deterministic_and_inputs_untouched(self) -> None:
        old, new = copy.deepcopy(OLD), {"note": {"type": "null"}}
        snapshot = (copy.deepcopy(old), copy.deepcopy(new))
        first = check_schema_compat(old, new, required=["id"])
        self.assertEqual(first, check_schema_compat(old, new, required=["id"]))
        self.assertEqual((old, new), snapshot)

    def test_to_dict_is_json_serialisable(self) -> None:
        report = check_schema_compat(OLD, {"note": {"type": "null"}}, required=["id"])
        data = json.loads(json.dumps(report.to_dict()))
        self.assertFalse(data["is_compatible"])
        self.assertEqual(
            data["issues"],
            [
                CompatIssue(REQUIRED_REMOVED, "id", "required property 'id' was removed").to_dict(),
                report.issues[1].to_dict(),
            ],
        )
        self.assertEqual(data["issues"][1]["lost_types"], ["string"])


class TestInvalidInput(unittest.TestCase):
    def test_property_map_must_be_mapping(self) -> None:
        with self.assertRaisesRegex(TypeError, "old_properties must be a mapping, got list"):
            check_schema_compat([], {})
        with self.assertRaisesRegex(TypeError, "new_properties must be a mapping, got NoneType"):
            check_schema_compat({}, None)

    def test_keys_must_be_non_empty_strings(self) -> None:
        with self.assertRaisesRegex(TypeError, "old_properties keys must be strings, got int"):
            check_schema_compat({1: {}}, {})
        with self.assertRaisesRegex(ValueError, "new_properties keys must be non-empty"):
            check_schema_compat({}, {"": {}})

    def test_subschema_must_be_mapping(self) -> None:
        with self.assertRaisesRegex(TypeError, r"old_properties\['x'\] must be a mapping, got str"):
            check_schema_compat({"x": "string"}, {})

    def test_type_must_be_string_or_list(self) -> None:
        with self.assertRaisesRegex(TypeError, r"\['x'\]\.type must be a string or list"):
            check_schema_compat({"x": {"type": 3}}, {})

    def test_type_list_must_be_non_empty(self) -> None:
        with self.assertRaisesRegex(ValueError, "must not be an empty list"):
            check_schema_compat({}, {"x": {"type": []}})

    def test_type_entries_must_be_strings(self) -> None:
        with self.assertRaisesRegex(TypeError, "type entries must be strings, got NoneType"):
            check_schema_compat({"x": {"type": [None]}}, {})

    def test_unknown_type_name(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown JSON type 'float'"):
            check_schema_compat({"x": {"type": "float"}}, {})

    def test_duplicate_type_entries(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate entries"):
            check_schema_compat({"x": {"type": ["null", "null"]}}, {})

    def test_required_must_be_iterable_of_strings(self) -> None:
        with self.assertRaisesRegex(TypeError, "required must be an iterable of strings, got str"):
            check_schema_compat(OLD, {}, required="id")
        with self.assertRaisesRegex(TypeError, "required must be an iterable of strings, got int"):
            check_schema_compat(OLD, {}, required=5)
        with self.assertRaisesRegex(TypeError, "required entries must be strings, got int"):
            check_schema_compat(OLD, {}, required=[1])

    def test_required_duplicates_and_unknown_keys(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate key 'id'"):
            check_schema_compat(OLD, {}, required=["id", "id"])
        with self.assertRaisesRegex(ValueError, "'ghost' is not a property of old_properties"):
            check_schema_compat(OLD, {}, required=["ghost"])


if __name__ == "__main__":
    unittest.main()
