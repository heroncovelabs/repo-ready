import copy
import json
import unittest

from repo_ready.openapi_diff_d27o9a_150 import (
    BREAKING,
    NON_BREAKING,
    ChangeRecord,
    OpenApiDiffResult,
    compare_openapi,
)


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _body(schema, required=None):
    body = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        body["required"] = required
    return body


def _response(schema):
    return {"description": "ok", "content": {"application/json": {"schema": schema}}}


def _op_with_body(schema, required=None):
    return {"requestBody": _body(schema, required), "responses": {"200": {"description": "ok"}}}


def _kinds(result):
    return [(c.kind, c.severity) for c in result.changes]


def _only(result):
    """Assert exactly one change and return it."""
    assert len(result.changes) == 1, result.changes
    return result.changes[0]


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        base = _spec({"/users": {"get": {}}, "/health": {"get": {}}})
        cand = _spec({"/users": {"get": {}}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "path_removed")
        self.assertEqual(change.severity, BREAKING)
        self.assertEqual(change.path, "/health")
        self.assertIsNone(change.method)

    def test_removed_operation_is_breaking(self):
        base = _spec({"/users": {"get": {}, "post": {}}})
        cand = _spec({"/users": {"get": {}}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "operation_removed")
        self.assertEqual(change.severity, BREAKING)
        self.assertEqual(change.method, "post")

    def test_removed_response_status_is_breaking(self):
        base = _spec({"/a": {"get": {"responses": {"200": {"description": "ok"}, "404": {"description": "nf"}}}}})
        cand = _spec({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("response_removed", BREAKING))
        self.assertEqual(change.target, "responses[404]")

    def test_removed_media_type_is_breaking(self):
        base = _spec({"/a": {"post": {"requestBody": {"content": {
            "application/json": {"schema": {"type": "object"}},
            "application/xml": {"schema": {"type": "object"}},
        }}, "responses": {}}}})
        cand = copy.deepcopy(base)
        del cand["paths"]["/a"]["post"]["requestBody"]["content"]["application/xml"]
        change = _only(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("media_type_removed", BREAKING))

    def test_removed_parameter_is_breaking(self):
        base = _spec({"/a": {"get": {"parameters": [{"name": "q", "in": "query"}]}}})
        cand = _spec({"/a": {"get": {}}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("parameter_removed", BREAKING))
        self.assertEqual(change.target, "parameters.query.q")

    def test_removed_request_body_is_breaking(self):
        base = _spec({"/a": {"post": _op_with_body({"type": "object"})}})
        cand = _spec({"/a": {"post": {"responses": {"200": {"description": "ok"}}}}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("request_body_removed", BREAKING))


class TestAdditions(unittest.TestCase):
    def test_added_path_is_non_breaking(self):
        base = _spec({"/a": {"get": {}}})
        cand = _spec({"/a": {"get": {}}, "/b": {"get": {}}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity, change.path), ("path_added", NON_BREAKING, "/b"))

    def test_added_method_is_non_breaking(self):
        base = _spec({"/a": {"get": {}}})
        cand = _spec({"/a": {"get": {}, "delete": {}}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity, change.method), ("operation_added", NON_BREAKING, "delete"))

    def test_added_status_code_is_non_breaking(self):
        base = _spec({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        cand = _spec({"/a": {"get": {"responses": {"200": {"description": "ok"}, "503": {"description": "busy"}}}}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("response_added", NON_BREAKING))
        self.assertEqual(change.target, "responses[503]")

    def test_added_response_property_is_non_breaking(self):
        base = _spec({"/a": {"get": {"responses": {"200": _response({"type": "object", "properties": {"id": {"type": "string"}}})}}}})
        cand = copy.deepcopy(base)
        cand["paths"]["/a"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["properties"]["extra"] = {"type": "string"}
        change = _only(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("property_added", NON_BREAKING))
        self.assertEqual(change.target, "responses[200][application/json].properties.extra")

    def test_added_media_type_is_non_breaking(self):
        base = _spec({"/a": {"get": {"responses": {"200": {"description": "ok", "content": {"application/json": {"schema": {}}}}}}}})
        cand = copy.deepcopy(base)
        cand["paths"]["/a"]["get"]["responses"]["200"]["content"]["text/plain"] = {"schema": {}}
        change = _only(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("media_type_added", NON_BREAKING))

    def test_added_optional_parameter_is_non_breaking(self):
        base = _spec({"/a": {"get": {}}})
        cand = _spec({"/a": {"get": {"parameters": [{"name": "page", "in": "query"}]}}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("parameter_added", NON_BREAKING))

    def test_added_optional_request_body_is_non_breaking(self):
        base = _spec({"/a": {"post": {"responses": {"200": {"description": "ok"}}}}})
        cand = _spec({"/a": {"post": _op_with_body({"type": "object"}, required=False)}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("request_body_added", NON_BREAKING))


class TestRequiredness(unittest.TestCase):
    def test_newly_required_query_parameter_is_breaking(self):
        base = _spec({"/a": {"get": {"parameters": [{"name": "q", "in": "query"}]}}})
        cand = _spec({"/a": {"get": {"parameters": [{"name": "q", "in": "query", "required": True}]}}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("parameter_required", BREAKING))

    def test_new_required_parameter_is_breaking(self):
        base = _spec({"/a": {"get": {}}})
        cand = _spec({"/a": {"get": {"parameters": [{"name": "key", "in": "header", "required": True}]}}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("parameter_added", BREAKING))

    def test_path_parameter_is_always_required(self):
        base = _spec({"/a/{id}": {"get": {"parameters": [{"name": "id", "in": "path"}]}}})
        cand = _spec({"/a/{id}": {"get": {"parameters": [{"name": "id", "in": "path", "required": True}]}}})
        self.assertEqual(compare_openapi(base, cand).changes, ())

    def test_parameter_that_became_optional_is_non_breaking(self):
        base = _spec({"/a": {"get": {"parameters": [{"name": "q", "in": "query", "required": True}]}}})
        cand = _spec({"/a": {"get": {"parameters": [{"name": "q", "in": "query"}]}}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("parameter_optional", NON_BREAKING))

    def test_request_body_became_required_is_breaking(self):
        base = _spec({"/a": {"post": _op_with_body({"type": "object"}, required=False)}})
        cand = _spec({"/a": {"post": _op_with_body({"type": "object"}, required=True)}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("request_body_required", BREAKING))

    def test_request_body_became_optional_is_non_breaking(self):
        base = _spec({"/a": {"post": _op_with_body({"type": "object"}, required=True)}})
        cand = _spec({"/a": {"post": _op_with_body({"type": "object"}, required=False)}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("request_body_optional", NON_BREAKING))

    def test_request_field_that_became_optional_is_non_breaking(self):
        schema_base = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}
        schema_cand = {"type": "object", "properties": {"name": {"type": "string"}}}
        base = _spec({"/a": {"post": _op_with_body(schema_base)}})
        cand = _spec({"/a": {"post": _op_with_body(schema_cand)}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("property_optional", NON_BREAKING))

    def test_newly_required_request_field_is_breaking(self):
        schema_base = {"type": "object", "properties": {"name": {"type": "string"}}}
        schema_cand = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}
        base = _spec({"/a": {"post": _op_with_body(schema_base)}})
        cand = _spec({"/a": {"post": _op_with_body(schema_cand)}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("property_required", BREAKING))

    def test_added_required_request_field_is_breaking(self):
        base = _spec({"/a": {"post": _op_with_body({"type": "object", "properties": {}})}})
        cand = _spec({"/a": {"post": _op_with_body({"type": "object", "properties": {"sku": {"type": "string"}}, "required": ["sku"]})}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("property_added", BREAKING))

    def test_added_optional_request_field_is_non_breaking(self):
        base = _spec({"/a": {"post": _op_with_body({"type": "object", "properties": {}})}})
        cand = _spec({"/a": {"post": _op_with_body({"type": "object", "properties": {"note": {"type": "string"}}})}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("property_added", NON_BREAKING))

    def test_response_field_that_became_optional_is_breaking(self):
        schema_base = {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}
        schema_cand = {"type": "object", "properties": {"id": {"type": "string"}}}
        base = _spec({"/a": {"get": {"responses": {"200": _response(schema_base)}}}})
        cand = _spec({"/a": {"get": {"responses": {"200": _response(schema_cand)}}}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("property_optional", BREAKING))

    def test_response_field_that_became_required_is_non_breaking(self):
        schema_base = {"type": "object", "properties": {"id": {"type": "string"}}}
        schema_cand = {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}
        base = _spec({"/a": {"get": {"responses": {"200": _response(schema_base)}}}})
        cand = _spec({"/a": {"get": {"responses": {"200": _response(schema_cand)}}}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("property_required", NON_BREAKING))


class TestSchemaKinds(unittest.TestCase):
    def test_changed_type_is_breaking_in_request(self):
        base = _spec({"/a": {"post": _op_with_body({"type": "object", "properties": {"n": {"type": "integer"}}})}})
        cand = _spec({"/a": {"post": _op_with_body({"type": "object", "properties": {"n": {"type": "string"}}})}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("type_changed", BREAKING))
        self.assertEqual(change.target, "requestBody[application/json].properties.n")

    def test_changed_type_is_breaking_in_response(self):
        base = _spec({"/a": {"get": {"responses": {"200": _response({"type": "integer"})}}}})
        cand = _spec({"/a": {"get": {"responses": {"200": _response({"type": "string"})}}}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("type_changed", BREAKING))

    def test_request_enum_gained_value_is_non_breaking(self):
        base = _spec({"/a": {"get": {"parameters": [{"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc"]}}]}}})
        cand = _spec({"/a": {"get": {"parameters": [{"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc", "desc"]}}]}}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("enum_widened", NON_BREAKING))

    def test_request_enum_removed_altogether_is_non_breaking(self):
        base = _spec({"/a": {"post": _op_with_body({"type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}}})}})
        cand = _spec({"/a": {"post": _op_with_body({"type": "object", "properties": {"color": {"type": "string"}}})}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("enum_removed", NON_BREAKING))

    def test_enum_added_to_parameter_that_had_none_is_breaking(self):
        base = _spec({"/a": {"get": {"parameters": [{"name": "sort", "in": "query", "schema": {"type": "string"}}]}}})
        cand = _spec({"/a": {"get": {"parameters": [{"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc"]}}]}}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("enum_added", BREAKING))

    def test_enum_added_to_request_field_that_had_none_is_breaking(self):
        base = _spec({"/a": {"post": _op_with_body({"type": "object", "properties": {"color": {"type": "string"}}})}})
        cand = _spec({"/a": {"post": _op_with_body({"type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}}})}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("enum_added", BREAKING))

    def test_narrowed_request_enum_is_breaking(self):
        base = _spec({"/a": {"get": {"parameters": [{"name": "sort", "in": "query", "schema": {"enum": ["asc", "desc"]}}]}}})
        cand = _spec({"/a": {"get": {"parameters": [{"name": "sort", "in": "query", "schema": {"enum": ["asc"]}}]}}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("enum_narrowed", BREAKING))
        self.assertIn('"desc"', change.detail)

    def test_narrowed_response_enum_is_breaking(self):
        base = _spec({"/a": {"get": {"responses": {"200": _response({"enum": ["a", "b"]})}}}})
        cand = _spec({"/a": {"get": {"responses": {"200": _response({"enum": ["a"]})}}}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("enum_narrowed", BREAKING))

    def test_removed_response_property_is_breaking(self):
        base = _spec({"/a": {"get": {"responses": {"200": _response({"type": "object", "properties": {"id": {"type": "string"}, "name": {"type": "string"}}})}}}})
        cand = _spec({"/a": {"get": {"responses": {"200": _response({"type": "object", "properties": {"id": {"type": "string"}}})}}}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("property_removed", BREAKING))
        self.assertEqual(change.target, "responses[200][application/json].properties.name")

    def test_removed_request_field_is_breaking(self):
        base = _spec({"/a": {"post": _op_with_body({"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}}})}})
        cand = _spec({"/a": {"post": _op_with_body({"type": "object", "properties": {"a": {"type": "string"}}})}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("property_removed", BREAKING))

    def test_combinator_length_change_is_breaking_shape_change(self):
        base = _spec({"/a": {"post": _op_with_body({"oneOf": [{"type": "string"}, {"type": "integer"}]})}})
        cand = _spec({"/a": {"post": _op_with_body({"oneOf": [{"type": "string"}]})}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("schema_shape_changed", BREAKING))


class TestNestedSchemas(unittest.TestCase):
    def test_nested_object_field_removed_is_breaking_with_deep_target(self):
        def schema(zip_required):
            address = {"type": "object", "properties": {"street": {"type": "string"}, "zip": {"type": "string"}}}
            return {"type": "object", "properties": {"address": address}}

        base = _spec({"/a": {"post": _op_with_body(schema(True))}})
        cand = copy.deepcopy(base)
        del cand["paths"]["/a"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["address"]["properties"]["zip"]
        change = _only(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("property_removed", BREAKING))
        self.assertEqual(change.target, "requestBody[application/json].properties.address.properties.zip")

    def test_nested_array_item_type_change_is_breaking(self):
        base = _spec({"/a": {"get": {"responses": {"200": _response({"type": "array", "items": {"type": "object", "properties": {"id": {"type": "integer"}}}})}}}})
        cand = copy.deepcopy(base)
        cand["paths"]["/a"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["items"]["properties"]["id"]["type"] = "string"
        change = _only(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("type_changed", BREAKING))
        self.assertEqual(change.target, "responses[200][application/json].items.properties.id")

    def test_nested_newly_required_field_is_breaking(self):
        inner_base = {"type": "object", "properties": {"zip": {"type": "string"}}}
        inner_cand = {"type": "object", "properties": {"zip": {"type": "string"}}, "required": ["zip"]}
        base = _spec({"/a": {"post": _op_with_body({"type": "object", "properties": {"address": inner_base}})}})
        cand = _spec({"/a": {"post": _op_with_body({"type": "object", "properties": {"address": inner_cand}})}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("property_required", BREAKING))
        self.assertEqual(change.target, "requestBody[application/json].properties.address.properties.zip")

    def test_nested_additive_optional_field_is_non_breaking(self):
        inner_base = {"type": "object", "properties": {"zip": {"type": "string"}}}
        inner_cand = {"type": "object", "properties": {"zip": {"type": "string"}, "country": {"type": "string"}}}
        base = _spec({"/a": {"get": {"responses": {"200": _response({"type": "object", "properties": {"address": inner_base}})}}}})
        cand = _spec({"/a": {"get": {"responses": {"200": _response({"type": "object", "properties": {"address": inner_cand}})}}}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("property_added", NON_BREAKING))

    def test_recursive_schema_terminates(self):
        spec = {
            "openapi": "3.0.3",
            "paths": {"/n": {"post": {"requestBody": {"content": {"application/json": {"schema": {"$ref": "#/components/schemas/Node"}}}}, "responses": {}}}},
            "components": {"schemas": {"Node": {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}}},
        }
        cand = copy.deepcopy(spec)
        cand["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        change = _only(compare_openapi(spec, cand))
        self.assertEqual((change.kind, change.severity), ("property_added", NON_BREAKING))

    def test_refs_are_resolved_in_both_documents(self):
        base = {
            "openapi": "3.0.3",
            "paths": {"/a": {"get": {"parameters": [{"$ref": "#/components/parameters/Limit"}], "responses": {}}}},
            "components": {"parameters": {"Limit": {"name": "limit", "in": "query"}}},
        }
        cand = copy.deepcopy(base)
        cand["components"]["parameters"]["Limit"]["required"] = True
        change = _only(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("parameter_required", BREAKING))


class TestGateAndDeterminism(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        spec = _spec({"/a": {"get": {"parameters": [{"name": "q", "in": "query"}], "responses": {"200": _response({"type": "object"})}}}})
        result = compare_openapi(spec, copy.deepcopy(spec))
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_only_non_breaking_changes_pass_the_gate(self):
        base = _spec({"/a": {"get": {}}})
        cand = _spec({"/a": {"get": {}, "post": {}}, "/b": {"get": {}}})
        result = compare_openapi(base, cand)
        self.assertIsInstance(result, OpenApiDiffResult)
        self.assertEqual(len(result.changes), 2)
        self.assertFalse(result.has_breaking_changes)

    def test_any_breaking_change_fails_the_gate(self):
        base = _spec({"/a": {"get": {}}, "/b": {"get": {}}})
        cand = _spec({"/a": {"get": {}}})
        self.assertTrue(compare_openapi(base, cand).has_breaking_changes)

    def test_changes_are_sorted_and_independent_of_key_order(self):
        base = _spec({"/z": {"post": {}, "get": {}}, "/a": {"get": {}, "delete": {}}})
        cand = _spec({"/z": {}, "/a": {}})
        reverse_base = _spec({"/a": {"delete": {}, "get": {}}, "/z": {"get": {}, "post": {}}})
        forward = compare_openapi(base, cand)
        reverse = compare_openapi(reverse_base, cand)
        self.assertEqual(forward.changes, reverse.changes)
        self.assertEqual(
            [(c.path, c.method) for c in forward.changes],
            [("/a", "get"), ("/a", "delete"), ("/z", "get"), ("/z", "post")],
        )

    def test_records_are_frozen_change_records(self):
        base = _spec({"/a": {"get": {}}})
        cand = _spec({})
        change = _only(compare_openapi(base, cand))
        self.assertIsInstance(change, ChangeRecord)
        with self.assertRaises(Exception):
            change.severity = NON_BREAKING  # type: ignore[misc]

    def test_json_text_input_is_accepted(self):
        base = _spec({"/a": {"get": {}}})
        cand = _spec({})
        result = compare_openapi(json.dumps(base), json.dumps(cand))
        self.assertTrue(result.has_breaking_changes)

    def test_non_mapping_input_raises_type_error(self):
        with self.assertRaises(TypeError):
            compare_openapi([], _spec({}))


if __name__ == "__main__":
    unittest.main()
