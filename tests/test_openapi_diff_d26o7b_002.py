import copy
import unittest

from repo_ready.openapi_diff_d26o7b_002 import (
    ChangeRecord,
    OpenApiDiffReport,
    compare_openapi,
)


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _json(schema):
    return {"content": {"application/json": {"schema": schema}}}


def _body_spec(schema, required=False):
    op = {"requestBody": {"required": required, **_json(schema)}, "responses": {"200": {"description": "ok"}}}
    return _spec({"/items": {"post": op}})


def _response_spec(schema, status="200"):
    return _spec({"/items": {"get": {"responses": {status: _json(schema)}}}})


def _kinds(report):
    return [(c.kind, c.breaking) for c in report.changes]


class TestBreakingRemovals(unittest.TestCase):
    BASE = _spec(
        {
            "/users": {
                "get": {"responses": {"200": {"description": "ok"}, "404": {"description": "no"}}},
                "post": {"responses": {"201": {"description": "ok"}}},
            },
            "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
        }
    )

    def test_removed_path_is_breaking(self):
        candidate = copy.deepcopy(self.BASE)
        del candidate["paths"]["/health"]
        report = compare_openapi(self.BASE, candidate)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(
            [(c.kind, c.path, c.method) for c in report.changes],
            [("path_removed", "/health", None)],
        )

    def test_removed_operation_is_breaking(self):
        candidate = copy.deepcopy(self.BASE)
        del candidate["paths"]["/users"]["post"]
        report = compare_openapi(self.BASE, candidate)
        self.assertEqual(_kinds(report), [("operation_removed", True)])
        self.assertEqual(report.changes[0].method, "post")

    def test_removed_response_status_is_breaking(self):
        candidate = copy.deepcopy(self.BASE)
        del candidate["paths"]["/users"]["get"]["responses"]["404"]
        report = compare_openapi(self.BASE, candidate)
        self.assertEqual(_kinds(report), [("status_removed", True)])
        self.assertEqual(report.changes[0].location, "response:404")

    def test_removed_media_type_is_breaking(self):
        base = _body_spec({"type": "object"})
        candidate = copy.deepcopy(base)
        candidate["paths"]["/items"]["post"]["requestBody"]["content"] = {
            "application/xml": {"schema": {"type": "object"}}
        }
        report = compare_openapi(base, candidate)
        self.assertIn(("media_type_removed", True), _kinds(report))
        self.assertIn(("media_type_added", False), _kinds(report))

    def test_removed_response_property_is_breaking(self):
        base = _response_spec({"type": "object", "properties": {"id": {"type": "integer"}, "name": {"type": "string"}}})
        candidate = _response_spec({"type": "object", "properties": {"id": {"type": "integer"}}})
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [("field_removed", True)])
        self.assertEqual(report.changes[0].field, "$.name")

    def test_removed_request_field_is_not_breaking(self):
        base = _body_spec({"type": "object", "properties": {"id": {"type": "integer"}, "note": {"type": "string"}}})
        candidate = _body_spec({"type": "object", "properties": {"id": {"type": "integer"}}})
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [("field_removed", False)])
        self.assertFalse(report.has_breaking_changes)


class TestNewlyRequiredParameters(unittest.TestCase):
    def test_new_required_query_parameter_is_breaking(self):
        base = _spec({"/search": {"get": {"responses": {}}}})
        candidate = _spec({"/search": {"get": {"parameters": [{"name": "q", "in": "query", "required": True}], "responses": {}}}})
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [("parameter_now_required", True)])
        self.assertEqual(report.changes[0].location, "parameter:query:q")

    def test_optional_parameter_becoming_required_is_breaking(self):
        base = _spec({"/search": {"get": {"parameters": [{"name": "q", "in": "query"}], "responses": {}}}})
        candidate = _spec({"/search": {"get": {"parameters": [{"name": "q", "in": "query", "required": True}], "responses": {}}}})
        self.assertEqual(_kinds(compare_openapi(base, candidate)), [("parameter_now_required", True)])

    def test_required_parameter_becoming_optional_is_not_breaking(self):
        base = _spec({"/search": {"get": {"parameters": [{"name": "q", "in": "query", "required": True}], "responses": {}}}})
        candidate = _spec({"/search": {"get": {"parameters": [{"name": "q", "in": "query"}], "responses": {}}}})
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [("parameter_now_optional", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_new_path_parameter_is_always_required(self):
        base = _spec({"/users/{id}": {"get": {"responses": {}}}})
        candidate = _spec({"/users/{id}": {"get": {"parameters": [{"name": "id", "in": "path"}], "responses": {}}}})
        self.assertEqual(_kinds(compare_openapi(base, candidate)), [("parameter_now_required", True)])

    def test_parameter_enum_added_where_none_is_breaking(self):
        base = _spec({"/s": {"get": {"parameters": [{"name": "sort", "in": "query", "schema": {"type": "string"}}], "responses": {}}}})
        candidate = _spec({"/s": {"get": {"parameters": [{"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc"]}}], "responses": {}}}})
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [("enum_narrowed", True)])


class TestAdditiveNonBreaking(unittest.TestCase):
    def test_added_path_is_not_breaking(self):
        base = _spec({"/a": {"get": {"responses": {}}}})
        candidate = _spec({"/a": {"get": {"responses": {}}}, "/b": {"get": {"responses": {}}}})
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [("path_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_added_operation_is_not_breaking(self):
        base = _spec({"/a": {"get": {"responses": {}}}})
        candidate = _spec({"/a": {"get": {"responses": {}}, "put": {"responses": {}}}})
        self.assertEqual(_kinds(compare_openapi(base, candidate)), [("operation_added", False)])

    def test_added_optional_parameter_is_not_breaking(self):
        base = _spec({"/a": {"get": {"responses": {}}}})
        candidate = _spec({"/a": {"get": {"parameters": [{"name": "page", "in": "query"}], "responses": {}}}})
        self.assertEqual(_kinds(compare_openapi(base, candidate)), [("parameter_added", False)])

    def test_added_response_status_is_not_breaking(self):
        base = _spec({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        candidate = _spec({"/a": {"get": {"responses": {"200": {"description": "ok"}, "503": {"description": "busy"}}}}})
        self.assertEqual(_kinds(compare_openapi(base, candidate)), [("status_added", False)])

    def test_added_response_property_is_not_breaking(self):
        base = _response_spec({"type": "object", "properties": {"id": {"type": "integer"}}})
        candidate = _response_spec({"type": "object", "properties": {"id": {"type": "integer"}, "extra": {"type": "string"}}})
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [("field_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_added_optional_request_field_is_not_breaking(self):
        base = _body_spec({"type": "object", "properties": {"id": {"type": "integer"}}})
        candidate = _body_spec({"type": "object", "properties": {"id": {"type": "integer"}, "nickname": {"type": "string"}}})
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [("field_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_parameter_removed_is_not_breaking(self):
        base = _spec({"/a": {"get": {"parameters": [{"name": "page", "in": "query"}], "responses": {}}}})
        candidate = _spec({"/a": {"get": {"responses": {}}}})
        self.assertEqual(_kinds(compare_openapi(base, candidate)), [("parameter_removed", False)])

    def test_request_body_added_optional_is_not_breaking(self):
        base = _spec({"/a": {"post": {"responses": {}}}})
        candidate = _spec({"/a": {"post": {"requestBody": _json({"type": "object"}), "responses": {}}}})
        self.assertEqual(_kinds(compare_openapi(base, candidate)), [("request_body_added", False)])

    def test_request_body_added_required_is_breaking(self):
        base = _spec({"/a": {"post": {"responses": {}}}})
        candidate = _spec({"/a": {"post": {"requestBody": {"required": True, **_json({"type": "object"})}, "responses": {}}}})
        self.assertEqual(_kinds(compare_openapi(base, candidate)), [("request_body_added", True)])

    def test_request_body_becoming_required_is_breaking(self):
        base = _body_spec({"type": "object"}, required=False)
        candidate = _body_spec({"type": "object"}, required=True)
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [("request_body_now_required", True)])

    def test_request_body_becoming_optional_is_not_breaking(self):
        base = _body_spec({"type": "object"}, required=True)
        candidate = _body_spec({"type": "object"}, required=False)
        self.assertEqual(_kinds(compare_openapi(base, candidate)), [("request_body_now_optional", False)])


class TestRequestFieldRules(unittest.TestCase):
    def test_newly_required_request_field_is_breaking(self):
        base = _body_spec({"type": "object", "properties": {"id": {"type": "integer"}}})
        candidate = _body_spec({"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]})
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [("field_now_required", True)])
        self.assertEqual(report.changes[0].field, "$.id")

    def test_new_required_request_field_is_breaking(self):
        base = _body_spec({"type": "object", "properties": {}})
        candidate = _body_spec({"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]})
        self.assertEqual(_kinds(compare_openapi(base, candidate)), [("field_now_required", True)])

    def test_request_field_becoming_optional_is_not_breaking(self):
        base = _body_spec({"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]})
        candidate = _body_spec({"type": "object", "properties": {"id": {"type": "integer"}}})
        report = compare_openapi(base, candidate)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_identical_documents_have_no_changes(self):
        spec = _body_spec({"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]})
        report = compare_openapi(spec, copy.deepcopy(spec))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)


class TestTypeAndEnumRules(unittest.TestCase):
    def test_request_field_type_change_is_breaking(self):
        base = _body_spec({"type": "object", "properties": {"count": {"type": "integer"}}})
        candidate = _body_spec({"type": "object", "properties": {"count": {"type": "string"}}})
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [("type_changed", True)])

    def test_response_property_type_change_is_breaking(self):
        base = _response_spec({"type": "object", "properties": {"count": {"type": "integer"}}})
        candidate = _response_spec({"type": "object", "properties": {"count": {"type": "string"}}})
        self.assertEqual(_kinds(compare_openapi(base, candidate)), [("type_changed", True)])

    def test_parameter_type_change_is_breaking(self):
        base = _spec({"/a": {"get": {"parameters": [{"name": "n", "in": "query", "schema": {"type": "integer"}}], "responses": {}}}})
        candidate = _spec({"/a": {"get": {"parameters": [{"name": "n", "in": "query", "schema": {"type": "string"}}], "responses": {}}}})
        self.assertEqual(_kinds(compare_openapi(base, candidate)), [("type_changed", True)])

    def test_request_enum_gained_value_is_not_breaking(self):
        base = _body_spec({"type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}}})
        candidate = _body_spec({"type": "object", "properties": {"color": {"type": "string", "enum": ["red", "blue"]}}})
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [("enum_widened", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_request_enum_removed_altogether_is_not_breaking(self):
        base = _body_spec({"type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}}})
        candidate = _body_spec({"type": "object", "properties": {"color": {"type": "string"}}})
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [("enum_widened", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_request_enum_added_where_none_is_breaking(self):
        base = _body_spec({"type": "object", "properties": {"color": {"type": "string"}}})
        candidate = _body_spec({"type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}}})
        self.assertEqual(_kinds(compare_openapi(base, candidate)), [("enum_narrowed", True)])

    def test_request_enum_narrowed_is_breaking(self):
        base = _body_spec({"type": "object", "properties": {"color": {"type": "string", "enum": ["red", "blue"]}}})
        candidate = _body_spec({"type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}}})
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [("enum_narrowed", True)])
        self.assertIn("blue", report.changes[0].message)

    def test_response_enum_narrowed_is_breaking(self):
        base = _response_spec({"type": "string", "enum": ["open", "closed"]})
        candidate = _response_spec({"type": "string", "enum": ["open"]})
        self.assertEqual(_kinds(compare_openapi(base, candidate)), [("enum_narrowed", True)])

    def test_response_enum_added_where_none_is_breaking(self):
        base = _response_spec({"type": "string"})
        candidate = _response_spec({"type": "string", "enum": ["open"]})
        self.assertEqual(_kinds(compare_openapi(base, candidate)), [("enum_narrowed", True)])

    def test_response_enum_gained_value_is_not_breaking(self):
        base = _response_spec({"type": "string", "enum": ["open"]})
        candidate = _response_spec({"type": "string", "enum": ["open", "closed"]})
        self.assertEqual(_kinds(compare_openapi(base, candidate)), [("enum_widened", False)])


class TestNestedSchemaDiffs(unittest.TestCase):
    def test_nested_object_field_becomes_required(self):
        base = _body_spec({"type": "object", "properties": {"address": {
            "type": "object", "properties": {"zip": {"type": "string"}}}}})
        candidate = _body_spec({"type": "object", "properties": {"address": {
            "type": "object", "properties": {"zip": {"type": "string"}}, "required": ["zip"]}}})
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [("field_now_required", True)])
        self.assertEqual(report.changes[0].field, "$.address.zip")

    def test_nested_type_change_is_reported_at_depth(self):
        base = _body_spec({"type": "object", "properties": {"a": {"type": "object", "properties": {
            "b": {"type": "object", "properties": {"c": {"type": "integer"}}}}}}})
        candidate = _body_spec({"type": "object", "properties": {"a": {"type": "object", "properties": {
            "b": {"type": "object", "properties": {"c": {"type": "boolean"}}}}}}})
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [("type_changed", True)])
        self.assertEqual(report.changes[0].field, "$.a.b.c")

    def test_array_items_enum_narrowed(self):
        base = _response_spec({"type": "array", "items": {"type": "string", "enum": ["a", "b"]}})
        candidate = _response_spec({"type": "array", "items": {"type": "string", "enum": ["a"]}})
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [("enum_narrowed", True)])
        self.assertEqual(report.changes[0].field, "$[]")

    def test_nested_response_property_removed(self):
        base = _response_spec({"type": "object", "properties": {"user": {
            "type": "object", "properties": {"id": {"type": "integer"}, "email": {"type": "string"}}}}})
        candidate = _response_spec({"type": "object", "properties": {"user": {
            "type": "object", "properties": {"id": {"type": "integer"}}}}})
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [("field_removed", True)])
        self.assertEqual(report.changes[0].field, "$.user.email")

    def test_ref_schema_is_resolved_and_compared(self):
        def spec(props, required=()):
            return {
                "openapi": "3.0.3",
                "info": {"title": "t", "version": "1"},
                "paths": {"/u": {"post": {"requestBody": {"required": True, **_json({"$ref": "#/components/schemas/User"})}, "responses": {}}}},
                "components": {"schemas": {"User": {"type": "object", "properties": props, "required": list(required)}}},
            }
        base = spec({"id": {"type": "integer"}})
        candidate = spec({"id": {"type": "integer"}, "name": {"type": "string"}}, required=["name"])
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [("field_now_required", True)])
        self.assertEqual(report.changes[0].field, "$.name")

    def test_self_referencing_schema_terminates(self):
        node = {"type": "object", "properties": {}}
        node["properties"]["child"] = node
        base = _body_spec(copy.deepcopy(node))
        candidate = _body_spec(copy.deepcopy(node))
        candidate["paths"]["/items"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["child"]["properties"]["x"] = {"type": "string"}
        self.assertEqual(compare_openapi(base, base).changes, ())
        report = compare_openapi(base, candidate)
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertEqual(_kinds(report), [("field_added", False)])
        self.assertEqual(report.changes[0].field, "$.x")


class TestOutputContract(unittest.TestCase):
    def test_changes_are_sorted_and_deterministic(self):
        base = _spec({
            "/b": {"get": {"responses": {"200": {"description": "ok"}}}},
            "/a": {"get": {"responses": {"200": {"description": "ok"}, "404": {"description": "no"}}}, "put": {"responses": {}}},
        })
        candidate = _spec({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        first = compare_openapi(base, candidate)
        second = compare_openapi(copy.deepcopy(base), copy.deepcopy(candidate))
        self.assertEqual(first, second)
        keys = [(c.path, c.method or "") for c in first.changes]
        self.assertEqual(keys, sorted(keys, key=lambda k: (k[0], ["get", "put", "post", "delete", "options", "head", "patch", "trace"].index(k[1]) if k[1] else -1)))
        self.assertEqual(first.changes[0].path, "/a")
        self.assertIsInstance(first.changes[0], ChangeRecord)

    def test_gate_verdict_true_only_with_breaking_change(self):
        base = _spec({"/a": {"get": {"responses": {}}}})
        self.assertTrue(compare_openapi(base, _spec({})).has_breaking_changes)
        self.assertFalse(compare_openapi(base, _spec({"/a": {"get": {"responses": {}}}, "/b": {"get": {"responses": {}}}})).has_breaking_changes)

    def test_to_dict_reports_verdict(self):
        report = compare_openapi(_spec({"/a": {"get": {"responses": {}}}}), _spec({}))
        data = report.to_dict()
        self.assertTrue(data["has_breaking_changes"])
        self.assertEqual(data["changes"][0]["kind"], "path_removed")

    def test_non_mapping_document_is_rejected(self):
        with self.assertRaises(TypeError):
            compare_openapi("{}", _spec({}))

    def test_external_ref_is_rejected(self):
        base = _spec({"/a": {"get": {"parameters": [{"$ref": "other.yaml#/p"}], "responses": {}}}})
        with self.assertRaises(ValueError):
            compare_openapi(base, base)


if __name__ == "__main__":
    unittest.main()
