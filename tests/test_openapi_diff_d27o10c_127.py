import copy
import json
import unittest

from repo_ready.openapi_diff_d27o10c_127 import (
    ApiChange,
    OpenApiDiffReport,
    diff_openapi,
)


def doc(paths=None, schemas=None):
    out = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths or {}}
    if schemas is not None:
        out["components"] = {"schemas": schemas}
    return out


def body_op(schema, required=None, method="post"):
    body = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        body["required"] = required
    return {method: {"requestBody": body, "responses": {"200": {"description": "ok"}}}}


def response_op(schema, method="get", status="200"):
    return {
        method: {
            "responses": {
                status: {"description": "ok", "content": {"application/json": {"schema": schema}}}
            }
        }
    }


def kinds(report: OpenApiDiffReport) -> list[tuple[str, bool]]:
    return [(c.kind, c.breaking) for c in report.changes]


def only(report: OpenApiDiffReport) -> ApiChange:
    assert len(report.changes) == 1, report.changes
    return report.changes[0]


class BreakingRemovalTests(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        base = doc({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        report = diff_openapi(base, doc({}))
        change = only(report)
        self.assertEqual((change.kind, change.breaking, change.path), ("path_removed", True, "/a"))
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method_is_breaking(self):
        base = doc({"/a": {"get": {"responses": {}}, "delete": {"responses": {}}}})
        cand = doc({"/a": {"get": {"responses": {}}}})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking, change.method), ("method_removed", True, "delete"))

    def test_removed_status_code_is_breaking(self):
        base = doc({"/a": {"get": {"responses": {"200": {"description": "ok"}, "404": {"description": "no"}}}}})
        cand = doc({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking, change.status), ("response_status_removed", True, "404"))

    def test_removed_response_property_is_breaking(self):
        base = doc({"/a": response_op({"type": "object", "properties": {"id": {"type": "string"}, "name": {"type": "string"}}})})
        cand = doc({"/a": response_op({"type": "object", "properties": {"id": {"type": "string"}}})})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking, change.name), ("response_field_removed", True, "name"))


class RequiredParameterTests(unittest.TestCase):
    def test_new_required_query_parameter_is_breaking(self):
        base = doc({"/a": {"get": {"parameters": [], "responses": {}}}})
        param = {"name": "q", "in": "query", "required": True, "schema": {"type": "string"}}
        cand = doc({"/a": {"get": {"parameters": [param], "responses": {}}}})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking, change.location, change.name),
                         ("parameter_added_required", True, "query", "q"))

    def test_optional_parameter_becoming_required_is_breaking(self):
        p = {"name": "q", "in": "query", "schema": {"type": "string"}}
        base = doc({"/a": {"get": {"parameters": [p], "responses": {}}}})
        cand = doc({"/a": {"get": {"parameters": [dict(p, required=True)], "responses": {}}}})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking), ("parameter_became_required", True))

    def test_new_path_parameter_is_required_and_breaking(self):
        base = doc({"/a": {"get": {"responses": {}}}})
        cand = doc({"/a": {"get": {"parameters": [{"name": "id", "in": "path", "schema": {"type": "string"}}], "responses": {}}}})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking), ("parameter_added_required", True))

    def test_path_level_parameter_is_inherited_by_operations(self):
        p = {"name": "v", "in": "header", "required": True, "schema": {"type": "string"}}
        base = doc({"/a": {"parameters": [p], "get": {"responses": {}}}})
        cand = doc({"/a": {"parameters": [p], "get": {"responses": {}}}})
        self.assertEqual(diff_openapi(base, cand).changes, ())


class AdditiveTests(unittest.TestCase):
    def test_added_optional_request_field_is_non_breaking(self):
        base = doc({"/a": body_op({"type": "object", "properties": {"a": {"type": "string"}}}, required=True)})
        cand = doc({"/a": body_op({"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "integer"}}}, required=True)})
        report = diff_openapi(base, cand)
        change = only(report)
        self.assertEqual((change.kind, change.breaking, change.name), ("request_field_added_optional", False, "b"))
        self.assertFalse(report.has_breaking_changes)

    def test_added_optional_response_property_is_non_breaking(self):
        base = doc({"/a": response_op({"type": "object", "properties": {"id": {"type": "string"}}})})
        cand = doc({"/a": response_op({"type": "object", "properties": {"id": {"type": "string"}, "extra": {"type": "string"}}})})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking), ("response_field_added", False))

    def test_added_optional_parameter_is_non_breaking(self):
        base = doc({"/a": {"get": {"responses": {}}}})
        cand = doc({"/a": {"get": {"parameters": [{"name": "q", "in": "query", "schema": {"type": "string"}}], "responses": {}}}})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking), ("parameter_added_optional", False))

    def test_identical_documents_have_no_changes(self):
        base = doc({"/a": body_op({"type": "object", "properties": {"a": {"type": "string"}}})})
        report = diff_openapi(base, copy.deepcopy(base))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)


class NestedSchemaTests(unittest.TestCase):
    def test_nested_required_field_added_is_breaking_with_dotted_name(self):
        address = {"type": "object", "properties": {"city": {"type": "string"}}}
        base = doc({"/a": body_op({"type": "object", "properties": {"address": address}})})
        new_address = {"type": "object", "properties": {"city": {"type": "string"}, "zip": {"type": "string"}}, "required": ["zip"]}
        cand = doc({"/a": body_op({"type": "object", "properties": {"address": new_address}})})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking, change.name), ("request_field_added_required", True, "address.zip"))

    def test_nested_array_item_type_change_is_breaking(self):
        base = doc({"/a": response_op({"type": "array", "items": {"type": "object", "properties": {"n": {"type": "integer"}}}})})
        cand = doc({"/a": response_op({"type": "array", "items": {"type": "object", "properties": {"n": {"type": "string"}}}})})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking, change.name), ("response_field_type_changed", True, "[].n"))

    def test_refs_are_resolved_for_schemas(self):
        schemas = {"U": {"type": "object", "properties": {"id": {"type": "string"}}}}
        base = doc({"/a": response_op({"$ref": "#/components/schemas/U"})}, schemas)
        cand_schemas = {"U": {"type": "object", "properties": {}}}
        cand = doc({"/a": response_op({"$ref": "#/components/schemas/U"})}, cand_schemas)
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking, change.name), ("response_field_removed", True, "id"))

    def test_recursive_schema_terminates(self):
        node = {"type": "object", "properties": {
            "child": {"$ref": "#/components/schemas/N"},
            "value": {"type": "integer"},
        }}
        base = doc({"/a": response_op({"$ref": "#/components/schemas/N"})}, {"N": node})
        cand = copy.deepcopy(base)
        cand["components"]["schemas"]["N"]["properties"]["value"]["type"] = "string"
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking, change.name), ("response_field_type_changed", True, "value"))


class ChangeClassTests(unittest.TestCase):
    """One test per difference class the classification must cover."""

    def test_request_enum_gained_value_is_non_breaking(self):
        base = doc({"/a": body_op({"type": "object", "properties": {"s": {"type": "string", "enum": ["a"]}}})})
        cand = doc({"/a": body_op({"type": "object", "properties": {"s": {"type": "string", "enum": ["a", "b"]}}})})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking), ("request_field_enum_widened", False))

    def test_request_enum_removed_entirely_is_non_breaking(self):
        base = doc({"/a": body_op({"type": "object", "properties": {"s": {"type": "string", "enum": ["a"]}}})})
        cand = doc({"/a": body_op({"type": "object", "properties": {"s": {"type": "string"}}})})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking), ("request_field_enum_removed", False))

    def test_request_enum_value_removed_is_breaking(self):
        base = doc({"/a": body_op({"type": "object", "properties": {"s": {"type": "string", "enum": ["a", "b"]}}})})
        cand = doc({"/a": body_op({"type": "object", "properties": {"s": {"type": "string", "enum": ["a"]}}})})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking), ("request_field_enum_narrowed", True))

    def test_enum_added_to_request_field_that_had_none_is_breaking(self):
        base = doc({"/a": body_op({"type": "object", "properties": {"s": {"type": "string"}}})})
        cand = doc({"/a": body_op({"type": "object", "properties": {"s": {"type": "string", "enum": ["a"]}}})})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking), ("request_field_enum_added", True))

    def test_enum_added_to_parameter_that_had_none_is_breaking(self):
        base = doc({"/a": {"get": {"parameters": [{"name": "s", "in": "query", "schema": {"type": "string"}}], "responses": {}}}})
        cand = doc({"/a": {"get": {"parameters": [{"name": "s", "in": "query", "schema": {"type": "string", "enum": ["x"]}}], "responses": {}}}})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking, change.location), ("parameter_enum_added", True, "query"))

    def test_parameter_enum_value_removed_is_breaking(self):
        base = doc({"/a": {"get": {"parameters": [{"name": "s", "in": "query", "schema": {"type": "string", "enum": ["x", "y"]}}], "responses": {}}}})
        cand = doc({"/a": {"get": {"parameters": [{"name": "s", "in": "query", "schema": {"type": "string", "enum": ["x"]}}], "responses": {}}}})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking), ("parameter_enum_narrowed", True))

    def test_parameter_enum_removed_is_non_breaking(self):
        base = doc({"/a": {"get": {"parameters": [{"name": "s", "in": "query", "schema": {"type": "string", "enum": ["x"]}}], "responses": {}}}})
        cand = doc({"/a": {"get": {"parameters": [{"name": "s", "in": "query", "schema": {"type": "string"}}], "responses": {}}}})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking), ("parameter_enum_removed", False))

    def test_response_enum_narrowed_is_breaking(self):
        base = doc({"/a": response_op({"type": "string", "enum": ["a", "b"]})})
        cand = doc({"/a": response_op({"type": "string", "enum": ["a"]})})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking), ("response_field_enum_narrowed", True))

    def test_response_enum_added_where_none_is_breaking(self):
        base = doc({"/a": response_op({"type": "string"})})
        cand = doc({"/a": response_op({"type": "string", "enum": ["a"]})})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking), ("response_field_enum_added", True))

    def test_response_enum_widened_is_non_breaking(self):
        base = doc({"/a": response_op({"type": "string", "enum": ["a"]})})
        cand = doc({"/a": response_op({"type": "string", "enum": ["a", "b"]})})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking), ("response_field_enum_widened", False))

    def test_parameter_becoming_optional_is_non_breaking(self):
        base = doc({"/a": {"get": {"parameters": [{"name": "q", "in": "query", "required": True, "schema": {"type": "string"}}], "responses": {}}}})
        cand = doc({"/a": {"get": {"parameters": [{"name": "q", "in": "query", "schema": {"type": "string"}}], "responses": {}}}})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking), ("parameter_became_optional", False))

    def test_request_field_becoming_optional_is_non_breaking(self):
        base = doc({"/a": body_op({"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]})})
        cand = doc({"/a": body_op({"type": "object", "properties": {"a": {"type": "string"}}})})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking), ("request_field_became_optional", False))

    def test_request_field_becoming_required_is_breaking(self):
        base = doc({"/a": body_op({"type": "object", "properties": {"a": {"type": "string"}}})})
        cand = doc({"/a": body_op({"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]})})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking), ("request_field_became_required", True))

    def test_request_field_removed_is_non_breaking(self):
        base = doc({"/a": body_op({"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}}})})
        cand = doc({"/a": body_op({"type": "object", "properties": {"a": {"type": "string"}}})})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking, change.name), ("request_field_removed", False, "b"))

    def test_request_body_becoming_required_is_breaking(self):
        schema = {"type": "object", "properties": {"a": {"type": "string"}}}
        base = doc({"/a": body_op(schema, required=False)})
        cand = doc({"/a": body_op(schema, required=True)})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking), ("request_body_became_required", True))

    def test_request_body_becoming_optional_is_non_breaking(self):
        schema = {"type": "object", "properties": {"a": {"type": "string"}}}
        base = doc({"/a": body_op(schema, required=True)})
        cand = doc({"/a": body_op(schema)})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking), ("request_body_became_optional", False))

    def test_optional_request_body_added_is_non_breaking(self):
        base = doc({"/a": {"post": {"responses": {"200": {"description": "ok"}}}}})
        cand = doc({"/a": body_op({"type": "object"}, required=False)})
        cand["paths"]["/a"]["post"]["responses"] = {"200": {"description": "ok"}}
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking), ("request_body_added_optional", False))

    def test_added_path_is_non_breaking(self):
        change = only(diff_openapi(doc({}), doc({"/new": {"get": {"responses": {}}}})))
        self.assertEqual((change.kind, change.breaking, change.path), ("path_added", False, "/new"))

    def test_added_method_is_non_breaking(self):
        base = doc({"/a": {"get": {"responses": {}}}})
        cand = doc({"/a": {"get": {"responses": {}}, "put": {"responses": {}}}})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking, change.method), ("method_added", False, "put"))

    def test_added_status_code_is_non_breaking(self):
        base = doc({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        cand = doc({"/a": {"get": {"responses": {"200": {"description": "ok"}, "404": {"description": "no"}}}}})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking, change.status), ("response_status_added", False, "404"))

    def test_response_property_becoming_optional_is_breaking(self):
        base = doc({"/a": response_op({"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]})})
        cand = doc({"/a": response_op({"type": "object", "properties": {"id": {"type": "string"}}})})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking), ("response_field_became_optional", True))

    def test_response_property_becoming_required_is_non_breaking(self):
        base = doc({"/a": response_op({"type": "object", "properties": {"id": {"type": "string"}}})})
        cand = doc({"/a": response_op({"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]})})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking), ("response_field_became_required", False))

    def test_parameter_type_change_is_breaking(self):
        base = doc({"/a": {"get": {"parameters": [{"name": "n", "in": "query", "schema": {"type": "integer"}}], "responses": {}}}})
        cand = doc({"/a": {"get": {"parameters": [{"name": "n", "in": "query", "schema": {"type": "string"}}], "responses": {}}}})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking), ("parameter_type_changed", True))

    def test_request_field_type_change_is_breaking(self):
        base = doc({"/a": body_op({"type": "object", "properties": {"n": {"type": "integer"}}})})
        cand = doc({"/a": body_op({"type": "object", "properties": {"n": {"type": "string"}}})})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking), ("request_field_type_changed", True))

    def test_response_property_type_change_is_breaking(self):
        base = doc({"/a": response_op({"type": "object", "properties": {"n": {"type": "integer"}}})})
        cand = doc({"/a": response_op({"type": "object", "properties": {"n": {"type": "string"}}})})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking), ("response_field_type_changed", True))

    def test_removed_parameter_is_non_breaking(self):
        base = doc({"/a": {"get": {"parameters": [{"name": "q", "in": "query", "schema": {"type": "string"}}], "responses": {}}}})
        cand = doc({"/a": {"get": {"responses": {}}}})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking), ("parameter_removed", False))

    def test_request_media_type_removed_is_breaking(self):
        base = doc({"/a": {"post": {"requestBody": {"content": {
            "application/json": {"schema": {"type": "object"}},
            "text/plain": {"schema": {"type": "string"}}}}, "responses": {}}}})
        cand = doc({"/a": {"post": {"requestBody": {"content": {
            "application/json": {"schema": {"type": "object"}}}}, "responses": {}}}})
        change = only(diff_openapi(base, cand))
        self.assertEqual((change.kind, change.breaking, change.name), ("request_media_type_removed", True, "text/plain"))


class OutputTests(unittest.TestCase):
    def test_changes_are_sorted_and_stable_across_key_order(self):
        base = doc({
            "/b": {"get": {"responses": {"200": {"description": "ok"}}}},
            "/a": {"get": {"responses": {"200": {"description": "ok"}, "500": {"description": "x"}}}},
        })
        cand = doc({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        first = diff_openapi(base, cand)
        second = diff_openapi(json.loads(json.dumps(base, sort_keys=True)), cand)
        self.assertEqual(first, second)
        self.assertEqual([c.path for c in first.changes], ["/a", "/b"])
        self.assertEqual(first.to_dict(), second.to_dict())

    def test_gate_verdict_is_false_for_additive_only(self):
        report = diff_openapi(doc({}), doc({"/n": {"get": {"responses": {}}}}))
        self.assertIs(report.has_breaking_changes, False)
        self.assertEqual(report.to_dict()["has_breaking_changes"], False)

    def test_accepts_json_text(self):
        base = json.dumps(doc({"/a": {"get": {"responses": {}}}}))
        cand = json.dumps(doc({}))
        report = diff_openapi(base, cand)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(report.to_dict()["changes"][0]["kind"], "path_removed")

    def test_invalid_json_raises(self):
        with self.assertRaises(ValueError):
            diff_openapi("{nope", doc({}))

    def test_non_mapping_document_raises(self):
        with self.assertRaises(ValueError):
            diff_openapi([], doc({}))

    def test_unresolved_ref_raises(self):
        base = doc({"/a": response_op({"$ref": "#/components/schemas/Missing"})})
        cand = doc({"/a": response_op({"type": "string"})})
        with self.assertRaises(ValueError):
            diff_openapi(base, cand)


if __name__ == "__main__":
    unittest.main()
