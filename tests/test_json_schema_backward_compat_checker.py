import copy
import json
import unittest

from repo_ready.json_schema_backward_compat_checker import (
    BREAKING_KINDS,
    CHANGE_KINDS,
    SchemaCompatFinding,
    SchemaCompatReport,
    checkJsonSchemaCompat,
)

BASE = {
    "type": "object",
    "required": ["id", "name"],
    "properties": {
        "id": {"type": "integer", "minimum": 1},
        "name": {"type": "string", "maxLength": 50},
        "status": {"type": "string", "enum": ["active", "inactive"]},
        "tags": {"type": "array", "items": {"type": "string"}},
    },
}


def _kinds(report):
    return [(f.kind, f.path, f.keyword) for f in report.findings]


def _changed(**updates):
    schema = copy.deepcopy(BASE)
    schema.update(updates)
    return schema


def _with_property(name, subschema):
    schema = copy.deepcopy(BASE)
    schema["properties"][name] = subschema
    return schema


class TestNoChanges(unittest.TestCase):
    def test_identical_schemas(self) -> None:
        report = checkJsonSchemaCompat(BASE, copy.deepcopy(BASE))
        self.assertEqual(report.findings, ())
        self.assertTrue(report.summary.is_backward_compatible)
        self.assertEqual(report.summary.total, 0)

    def test_json_text_input(self) -> None:
        report = checkJsonSchemaCompat(json.dumps(BASE), json.dumps(BASE).encode())
        self.assertEqual(report.findings, ())

    def test_true_and_empty_schema_are_equivalent(self) -> None:
        self.assertEqual(checkJsonSchemaCompat(True, {}).findings, ())

    def test_enum_order_is_ignored(self) -> None:
        new = _with_property("status", {"type": "string", "enum": ["inactive", "active"]})
        self.assertEqual(checkJsonSchemaCompat(BASE, new).findings, ())


class TestRemovalsAndRenames(unittest.TestCase):
    def test_property_removed_is_breaking(self) -> None:
        new = copy.deepcopy(BASE)
        del new["properties"]["status"]
        report = checkJsonSchemaCompat(BASE, new)
        self.assertEqual(_kinds(report), [("property_removed", "#/properties/status", "properties")])
        self.assertTrue(report.findings[0].breaking)
        self.assertFalse(report.summary.is_backward_compatible)

    def test_removed_required_property_reports_only_removal(self) -> None:
        new = copy.deepcopy(BASE)
        del new["properties"]["name"]
        new["required"] = ["id"]
        self.assertEqual(
            _kinds(checkJsonSchemaCompat(BASE, new)),
            [("property_removed", "#/properties/name", "properties")],
        )

    def test_rename_detected_by_identical_subschema(self) -> None:
        new = copy.deepcopy(BASE)
        new["properties"]["labels"] = new["properties"].pop("tags")
        report = checkJsonSchemaCompat(BASE, new)
        self.assertEqual(_kinds(report), [("property_renamed", "#/properties/tags", "properties")])
        finding = report.findings[0]
        self.assertEqual((finding.old, finding.new), ("tags", "labels"))
        self.assertTrue(finding.breaking)

    def test_rename_of_required_property_keeps_required_quiet(self) -> None:
        new = copy.deepcopy(BASE)
        new["properties"]["title"] = new["properties"].pop("name")
        new["required"] = ["id", "title"]
        self.assertEqual(
            _kinds(checkJsonSchemaCompat(BASE, new)),
            [("property_renamed", "#/properties/name", "properties")],
        )

    def test_rename_to_newly_required_property(self) -> None:
        new = copy.deepcopy(BASE)
        new["properties"]["labels"] = new["properties"].pop("tags")
        new["required"] = ["id", "name", "labels"]
        self.assertEqual(
            _kinds(checkJsonSchemaCompat(BASE, new)),
            [
                ("required_added", "#/properties/labels", "required"),
                ("property_renamed", "#/properties/tags", "properties"),
            ],
        )

    def test_different_subschema_is_removal_plus_addition(self) -> None:
        new = copy.deepcopy(BASE)
        del new["properties"]["tags"]
        new["properties"]["labels"] = {"type": "object"}
        report = checkJsonSchemaCompat(BASE, new)
        self.assertEqual(
            _kinds(report),
            [
                ("property_added", "#/properties/labels", "properties"),
                ("property_removed", "#/properties/tags", "properties"),
            ],
        )
        self.assertEqual((report.summary.breaking, report.summary.compatible), (1, 1))

    def test_rename_pairs_each_new_name_once(self) -> None:
        old = {"properties": {"a": {"type": "string"}, "b": {"type": "string"}}}
        new = {"properties": {"x": {"type": "string"}}}
        self.assertEqual(
            _kinds(checkJsonSchemaCompat(old, new)),
            [
                ("property_renamed", "#/properties/a", "properties"),
                ("property_removed", "#/properties/b", "properties"),
            ],
        )

    def test_pointer_tokens_are_escaped(self) -> None:
        old = {"properties": {"a/b~c": {"type": "string"}}}
        report = checkJsonSchemaCompat(old, {"properties": {}})
        self.assertEqual(report.findings[0].path, "#/properties/a~1b~0c")


class TestAdditionsAndRequired(unittest.TestCase):
    def test_optional_property_added_is_compatible(self) -> None:
        report = checkJsonSchemaCompat(BASE, _with_property("email", {"type": "string", "format": "email"}))
        self.assertEqual(_kinds(report), [("property_added", "#/properties/email", "properties")])
        self.assertFalse(report.findings[0].breaking)
        self.assertTrue(report.summary.is_backward_compatible)

    def test_required_property_added_is_breaking(self) -> None:
        new = _with_property("email", {"type": "string", "format": "email"})
        new["required"] = ["id", "name", "email"]
        self.assertEqual(
            _kinds(checkJsonSchemaCompat(BASE, new)),
            [
                ("property_added", "#/properties/email", "properties"),
                ("required_added", "#/properties/email", "required"),
            ],
        )

    def test_existing_property_made_required(self) -> None:
        report = checkJsonSchemaCompat(BASE, _changed(required=["id", "name", "status"]))
        self.assertEqual(_kinds(report), [("required_added", "#/properties/status", "required")])
        self.assertTrue(report.findings[0].breaking)

    def test_required_removed_is_compatible(self) -> None:
        report = checkJsonSchemaCompat(BASE, _changed(required=["id"]))
        self.assertEqual(_kinds(report), [("required_removed", "#/properties/name", "required")])
        self.assertFalse(report.findings[0].breaking)


class TestTypes(unittest.TestCase):
    def test_type_narrowed(self) -> None:
        old = {"type": ["string", "null"]}
        report = checkJsonSchemaCompat(old, {"type": "string"})
        self.assertEqual(_kinds(report), [("type_narrowed", "#", "type")])

    def test_type_widened(self) -> None:
        report = checkJsonSchemaCompat({"type": "string"}, {"type": ["string", "null"]})
        self.assertEqual(_kinds(report), [("type_widened", "#", "type")])

    def test_type_replaced_reports_both(self) -> None:
        report = checkJsonSchemaCompat({"type": "string"}, {"type": "boolean"})
        self.assertEqual(_kinds(report), [("type_narrowed", "#", "type"), ("type_widened", "#", "type")])

    def test_integer_to_number_is_widening(self) -> None:
        report = checkJsonSchemaCompat({"type": "integer"}, {"type": "number"})
        self.assertEqual(_kinds(report), [("type_widened", "#", "type")])

    def test_number_to_integer_is_narrowing(self) -> None:
        report = checkJsonSchemaCompat({"type": "number"}, {"type": "integer"})
        self.assertEqual(_kinds(report), [("type_narrowed", "#", "type")])

    def test_type_added_and_dropped(self) -> None:
        self.assertEqual(_kinds(checkJsonSchemaCompat({}, {"type": "string"})), [("type_narrowed", "#", "type")])
        self.assertEqual(_kinds(checkJsonSchemaCompat({"type": "string"}, {})), [("type_widened", "#", "type")])


class TestEnum(unittest.TestCase):
    def test_enum_value_removed(self) -> None:
        new = _with_property("status", {"type": "string", "enum": ["active"]})
        report = checkJsonSchemaCompat(BASE, new)
        self.assertEqual(_kinds(report), [("enum_narrowed", "#/properties/status", "enum")])
        self.assertIn('"inactive"', report.findings[0].message)

    def test_enum_value_added(self) -> None:
        new = _with_property("status", {"type": "string", "enum": ["active", "inactive", "banned"]})
        self.assertEqual(
            _kinds(checkJsonSchemaCompat(BASE, new)),
            [("enum_widened", "#/properties/status", "enum")],
        )

    def test_enum_introduced_and_dropped(self) -> None:
        self.assertEqual(_kinds(checkJsonSchemaCompat({}, {"enum": [1]})), [("enum_narrowed", "#", "enum")])
        self.assertEqual(_kinds(checkJsonSchemaCompat({"enum": [1]}, {})), [("enum_widened", "#", "enum")])


class TestConstraints(unittest.TestCase):
    def test_lower_bound_raised_is_tightened(self) -> None:
        new = _with_property("id", {"type": "integer", "minimum": 10})
        report = checkJsonSchemaCompat(BASE, new)
        self.assertEqual(_kinds(report), [("constraint_tightened", "#/properties/id", "minimum")])
        self.assertEqual((report.findings[0].old, report.findings[0].new), (1, 10))

    def test_upper_bound_lowered_is_tightened(self) -> None:
        new = _with_property("name", {"type": "string", "maxLength": 20})
        self.assertEqual(
            _kinds(checkJsonSchemaCompat(BASE, new)),
            [("constraint_tightened", "#/properties/name", "maxLength")],
        )

    def test_upper_bound_raised_is_relaxed(self) -> None:
        new = _with_property("name", {"type": "string", "maxLength": 100})
        report = checkJsonSchemaCompat(BASE, new)
        self.assertEqual(_kinds(report), [("constraint_relaxed", "#/properties/name", "maxLength")])
        self.assertTrue(report.summary.is_backward_compatible)

    def test_bound_added_and_removed(self) -> None:
        self.assertEqual(
            _kinds(checkJsonSchemaCompat({}, {"minItems": 1})),
            [("constraint_tightened", "#", "minItems")],
        )
        self.assertEqual(
            _kinds(checkJsonSchemaCompat({"maxProperties": 3}, {})),
            [("constraint_relaxed", "#", "maxProperties")],
        )

    def test_non_numeric_bounds_are_ignored(self) -> None:
        old = {"minimum": 0, "exclusiveMinimum": False}
        new = {"minimum": 0, "exclusiveMinimum": True}
        self.assertEqual(checkJsonSchemaCompat(old, new).findings, ())

    def test_pattern_added_changed_removed(self) -> None:
        self.assertEqual(
            _kinds(checkJsonSchemaCompat({}, {"pattern": "^a"})),
            [("constraint_tightened", "#", "pattern")],
        )
        self.assertEqual(
            _kinds(checkJsonSchemaCompat({"pattern": "^a"}, {"pattern": "^b"})),
            [("constraint_tightened", "#", "pattern")],
        )
        self.assertEqual(
            _kinds(checkJsonSchemaCompat({"pattern": "^a"}, {})),
            [("constraint_relaxed", "#", "pattern")],
        )

    def test_const_null_is_a_real_value(self) -> None:
        self.assertEqual(
            _kinds(checkJsonSchemaCompat({}, {"const": None})),
            [("constraint_tightened", "#", "const")],
        )
        self.assertEqual(checkJsonSchemaCompat({"const": None}, {"const": None}).findings, ())

    def test_multiple_of(self) -> None:
        self.assertEqual(
            _kinds(checkJsonSchemaCompat({"multipleOf": 4}, {"multipleOf": 2})),
            [("constraint_relaxed", "#", "multipleOf")],
        )
        self.assertEqual(
            _kinds(checkJsonSchemaCompat({"multipleOf": 2}, {"multipleOf": 4})),
            [("constraint_tightened", "#", "multipleOf")],
        )
        self.assertEqual(
            _kinds(checkJsonSchemaCompat({}, {"multipleOf": 3})),
            [("constraint_tightened", "#", "multipleOf")],
        )

    def test_unique_items(self) -> None:
        self.assertEqual(
            _kinds(checkJsonSchemaCompat({}, {"uniqueItems": True})),
            [("constraint_tightened", "#", "uniqueItems")],
        )
        self.assertEqual(
            _kinds(checkJsonSchemaCompat({"uniqueItems": True}, {"uniqueItems": False})),
            [("constraint_relaxed", "#", "uniqueItems")],
        )

    def test_additional_properties_closed_and_reopened(self) -> None:
        self.assertEqual(
            _kinds(checkJsonSchemaCompat(BASE, _changed(additionalProperties=False))),
            [("constraint_tightened", "#/additionalProperties", "schema")],
        )
        self.assertEqual(
            _kinds(checkJsonSchemaCompat(_changed(additionalProperties=False), BASE)),
            [("constraint_relaxed", "#/additionalProperties", "schema")],
        )

    def test_additional_properties_schema_is_compared(self) -> None:
        old = {"additionalProperties": {"type": "string"}}
        new = {"additionalProperties": {"type": "string", "maxLength": 5}}
        self.assertEqual(
            _kinds(checkJsonSchemaCompat(old, new)),
            [("constraint_tightened", "#/additionalProperties", "maxLength")],
        )


class TestNesting(unittest.TestCase):
    def test_array_items_are_compared(self) -> None:
        new = _with_property("tags", {"type": "array", "items": {"type": "string", "enum": ["a"]}})
        self.assertEqual(
            _kinds(checkJsonSchemaCompat(BASE, new)),
            [("enum_narrowed", "#/properties/tags/items", "enum")],
        )

    def test_nested_objects(self) -> None:
        old = {"properties": {"user": {"properties": {"name": {"type": "string"}}}}}
        new = {"properties": {"user": {"properties": {}, "required": []}}}
        self.assertEqual(
            _kinds(checkJsonSchemaCompat(old, new)),
            [("property_removed", "#/properties/user/properties/name", "properties")],
        )

    def test_boolean_subschema_to_false(self) -> None:
        old = {"properties": {"x": True}}
        new = {"properties": {"x": False}}
        self.assertEqual(
            _kinds(checkJsonSchemaCompat(old, new)),
            [("constraint_tightened", "#/properties/x", "schema")],
        )


class TestReportShape(unittest.TestCase):
    def test_findings_are_sorted_and_summary_counts(self) -> None:
        new = copy.deepcopy(BASE)
        del new["properties"]["status"]
        new["properties"]["id"]["minimum"] = 0
        new["properties"]["name"]["maxLength"] = 10
        new["required"] = ["id"]
        report = checkJsonSchemaCompat(BASE, new)
        self.assertIsInstance(report, SchemaCompatReport)
        self.assertEqual(
            _kinds(report),
            [
                ("constraint_relaxed", "#/properties/id", "minimum"),
                ("required_removed", "#/properties/name", "required"),
                ("constraint_tightened", "#/properties/name", "maxLength"),
                ("property_removed", "#/properties/status", "properties"),
            ],
        )
        self.assertEqual(report.summary.to_dict(), {
            "breaking": 2, "compatible": 2, "total": 4, "is_backward_compatible": False,
        })

    def test_result_is_deterministic(self) -> None:
        new = _changed(required=["status"], additionalProperties=False)
        self.assertEqual(checkJsonSchemaCompat(BASE, new), checkJsonSchemaCompat(BASE, new))

    def test_to_dict_is_json_serialisable(self) -> None:
        report = checkJsonSchemaCompat(BASE, _changed(required=["id"]))
        data = json.loads(json.dumps(report.to_dict()))
        self.assertEqual(data["findings"][0]["kind"], "required_removed")
        self.assertIs(data["findings"][0]["breaking"], False)
        self.assertTrue(data["summary"]["is_backward_compatible"])

    def test_breaking_flag_matches_kind(self) -> None:
        self.assertTrue(BREAKING_KINDS <= set(CHANGE_KINDS))
        finding = checkJsonSchemaCompat({}, {"type": "string"}).findings[0]
        self.assertIsInstance(finding, SchemaCompatFinding)
        self.assertEqual(finding.breaking, finding.kind in BREAKING_KINDS)


class TestInvalidInput(unittest.TestCase):
    def test_invalid_json_text(self) -> None:
        with self.assertRaisesRegex(ValueError, "oldSchema is not valid JSON"):
            checkJsonSchemaCompat("{", {})

    def test_non_object_schema(self) -> None:
        with self.assertRaisesRegex(TypeError, "newSchema must be a JSON object"):
            checkJsonSchemaCompat({}, [1, 2])


if __name__ == "__main__":
    unittest.main()
