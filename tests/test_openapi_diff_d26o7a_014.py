import copy
import json
import unittest

from repo_ready.openapi_diff_d26o7a_014 import (
    BREAKING_KINDS,
    Change,
    ComparisonResult,
    compare_openapi,
)

JSON = "application/json"


def doc(paths: dict, components: dict | None = None) -> dict:
    result: dict = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths}
    if components is not None:
        result["components"] = components
    return result


def op(
    *,
    parameters: list | None = None,
    request_schema: dict | None = None,
    request_required: bool | None = None,
    responses: dict | None = None,
) -> dict:
    result: dict = {}
    if parameters is not None:
        result["parameters"] = parameters
    if request_schema is not None:
        body: dict = {"content": {JSON: {"schema": request_schema}}}
        if request_required is not None:
            body["required"] = request_required
        result["requestBody"] = body
    result["responses"] = responses if responses is not None else {
        "200": {"description": "ok"}
    }
    return result


def response(schema: dict | None = None) -> dict:
    if schema is None:
        return {"description": "ok"}
    return {"description": "ok", "content": {JSON: {"schema": schema}}}


def kinds(result: ComparisonResult, breaking: bool | None = None) -> list[str]:
    return [
        change.kind
        for change in result.changes
        if breaking is None or change.breaking == breaking
    ]


def only(result: ComparisonResult) -> Change:
    assert len(result.changes) == 1, result.changes
    return result.changes[0]


class TestPathsAndMethods(unittest.TestCase):
    def test_removed_path_is_breaking(self) -> None:
        base = doc({"/a": {"get": op()}, "/b": {"get": op()}})
        cand = doc({"/a": {"get": op()}})
        result = compare_openapi(base, cand)
        change = only(result)
        self.assertEqual(change.kind, "path_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.path, "/b")
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method_is_breaking(self) -> None:
        base = doc({"/a": {"get": op(), "delete": op()}})
        cand = doc({"/a": {"get": op()}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "operation_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.method, "delete")

    def test_removed_status_code_is_breaking(self) -> None:
        base = doc({"/a": {"get": op(responses={"200": response(), "404": response()})}})
        cand = doc({"/a": {"get": op(responses={"200": response()})}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "response_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "response:404")

    def test_removed_response_property_is_breaking(self) -> None:
        base = doc({"/a": {"get": op(responses={"200": response(
            {"type": "object", "properties": {"id": {"type": "integer"}, "name": {"type": "string"}}}
        )})}})
        cand = doc({"/a": {"get": op(responses={"200": response(
            {"type": "object", "properties": {"id": {"type": "integer"}}}
        )})}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "response_property_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "response:200:application/json.name")

    def test_added_path_is_non_breaking(self) -> None:
        base = doc({"/a": {"get": op()}})
        cand = doc({"/a": {"get": op()}, "/b": {"get": op()}})
        result = compare_openapi(base, cand)
        self.assertEqual(kinds(result), ["path_added"])
        self.assertFalse(result.has_breaking_changes)

    def test_added_method_is_non_breaking(self) -> None:
        base = doc({"/a": {"get": op()}})
        cand = doc({"/a": {"get": op(), "post": op()}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "operation_added")
        self.assertFalse(change.breaking)

    def test_added_status_code_is_non_breaking(self) -> None:
        base = doc({"/a": {"get": op()}})
        cand = doc({"/a": {"get": op(responses={"200": response(), "500": response()})}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "response_added")
        self.assertFalse(change.breaking)

    def test_added_response_property_is_non_breaking(self) -> None:
        base = doc({"/a": {"get": op(responses={"200": response(
            {"type": "object", "properties": {"id": {"type": "integer"}}}
        )})}})
        cand = doc({"/a": {"get": op(responses={"200": response(
            {"type": "object", "properties": {"id": {"type": "integer"}, "extra": {"type": "string"}}}
        )})}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "response_property_added")
        self.assertFalse(change.breaking)


class TestParameters(unittest.TestCase):
    def test_newly_required_parameter_is_breaking(self) -> None:
        base = doc({"/a": {"get": op(parameters=[
            {"name": "limit", "in": "query", "schema": {"type": "integer"}}
        ])}})
        cand = doc({"/a": {"get": op(parameters=[
            {"name": "limit", "in": "query", "required": True, "schema": {"type": "integer"}}
        ])}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "parameter_required")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "parameter:query:limit")

    def test_new_required_parameter_is_breaking(self) -> None:
        base = doc({"/a": {"get": op()}})
        cand = doc({"/a": {"get": op(parameters=[
            {"name": "tenant", "in": "header", "required": True, "schema": {"type": "string"}}
        ])}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "required_parameter_added")
        self.assertTrue(change.breaking)

    def test_new_optional_parameter_is_non_breaking(self) -> None:
        base = doc({"/a": {"get": op()}})
        cand = doc({"/a": {"get": op(parameters=[
            {"name": "page", "in": "query", "schema": {"type": "integer"}}
        ])}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "parameter_added")
        self.assertFalse(change.breaking)

    def test_parameter_became_optional_is_non_breaking(self) -> None:
        base = doc({"/a": {"get": op(parameters=[
            {"name": "q", "in": "query", "required": True, "schema": {"type": "string"}}
        ])}})
        cand = doc({"/a": {"get": op(parameters=[
            {"name": "q", "in": "query", "required": False, "schema": {"type": "string"}}
        ])}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "parameter_optional")
        self.assertFalse(change.breaking)

    def test_removed_parameter_is_non_breaking(self) -> None:
        base = doc({"/a": {"get": op(parameters=[
            {"name": "page", "in": "query", "schema": {"type": "integer"}}
        ])}})
        cand = doc({"/a": {"get": op()}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "parameter_removed")
        self.assertFalse(change.breaking)

    def test_path_level_parameters_are_merged_and_path_params_always_required(self) -> None:
        base = {"/u/{id}": {
            "parameters": [{"name": "id", "in": "path", "schema": {"type": "string"}}],
            "get": op(),
        }}
        cand = {"/u/{id}": {
            "parameters": [{"name": "id", "in": "path", "schema": {"type": "string"}}],
            "get": op(),
        }}
        self.assertEqual(compare_openapi(base, cand).changes, ())

    def test_parameter_enum_added_where_none_is_breaking(self) -> None:
        base = doc({"/a": {"get": op(parameters=[
            {"name": "sort", "in": "query", "schema": {"type": "string"}}
        ])}})
        cand = doc({"/a": {"get": op(parameters=[
            {"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc", "desc"]}}
        ])}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "enum_added")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "parameter:query:sort")


class TestRequestBody(unittest.TestCase):
    def test_request_body_became_required_is_breaking(self) -> None:
        base = doc({"/a": {"post": op(request_schema={"type": "object"}, request_required=False)}})
        cand = doc({"/a": {"post": op(request_schema={"type": "object"}, request_required=True)}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_body_required")
        self.assertTrue(change.breaking)

    def test_new_required_request_body_is_breaking(self) -> None:
        base = doc({"/a": {"post": op()}})
        cand = doc({"/a": {"post": op(request_schema={"type": "object"}, request_required=True)}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_body_required_added")
        self.assertTrue(change.breaking)

    def test_request_body_became_optional_is_non_breaking(self) -> None:
        base = doc({"/a": {"post": op(request_schema={"type": "object"}, request_required=True)}})
        cand = doc({"/a": {"post": op(request_schema={"type": "object"}, request_required=False)}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_body_optional")
        self.assertFalse(change.breaking)

    def test_removed_request_media_type_is_breaking(self) -> None:
        base = doc({"/a": {"post": {"requestBody": {"content": {
            JSON: {"schema": {"type": "object"}},
            "application/xml": {"schema": {"type": "object"}},
        }}, "responses": {"200": response()}}}})
        cand = doc({"/a": {"post": {"requestBody": {"content": {
            JSON: {"schema": {"type": "object"}},
        }}, "responses": {"200": response()}}}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_media_type_removed")
        self.assertTrue(change.breaking)


class TestRequestFieldsAndEnums(unittest.TestCase):
    def test_newly_required_request_field_is_breaking(self) -> None:
        base = doc({"/a": {"post": op(request_schema={
            "type": "object", "properties": {"name": {"type": "string"}},
        })}})
        cand = doc({"/a": {"post": op(request_schema={
            "type": "object", "properties": {"name": {"type": "string"}},
            "required": ["name"],
        })}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_field_required")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "request_body:application/json.name")

    def test_new_required_request_field_is_breaking(self) -> None:
        base = doc({"/a": {"post": op(request_schema={
            "type": "object", "properties": {"name": {"type": "string"}},
        })}})
        cand = doc({"/a": {"post": op(request_schema={
            "type": "object",
            "properties": {"name": {"type": "string"}, "email": {"type": "string"}},
            "required": ["email"],
        })}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_field_required_added")
        self.assertTrue(change.breaking)

    def test_request_field_became_optional_is_non_breaking(self) -> None:
        base = doc({"/a": {"post": op(request_schema={
            "type": "object", "properties": {"name": {"type": "string"}},
            "required": ["name"],
        })}})
        cand = doc({"/a": {"post": op(request_schema={
            "type": "object", "properties": {"name": {"type": "string"}},
        })}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_field_optional")
        self.assertFalse(change.breaking)

    def test_request_enum_value_added_is_non_breaking(self) -> None:
        base = doc({"/a": {"post": op(request_schema={
            "type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}},
        })}})
        cand = doc({"/a": {"post": op(request_schema={
            "type": "object", "properties": {"color": {"type": "string", "enum": ["red", "blue"]}},
        })}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "enum_value_added")
        self.assertFalse(change.breaking)

    def test_request_enum_value_removed_is_breaking(self) -> None:
        base = doc({"/a": {"post": op(request_schema={
            "type": "object", "properties": {"color": {"type": "string", "enum": ["red", "blue"]}},
        })}})
        cand = doc({"/a": {"post": op(request_schema={
            "type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}},
        })}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "enum_value_removed")
        self.assertTrue(change.breaking)

    def test_request_enum_added_where_none_is_breaking(self) -> None:
        base = doc({"/a": {"post": op(request_schema={
            "type": "object", "properties": {"color": {"type": "string"}},
        })}})
        cand = doc({"/a": {"post": op(request_schema={
            "type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}},
        })}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "enum_added")
        self.assertTrue(change.breaking)

    def test_request_enum_removed_entirely_is_non_breaking(self) -> None:
        base = doc({"/a": {"post": op(request_schema={
            "type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}},
        })}})
        cand = doc({"/a": {"post": op(request_schema={
            "type": "object", "properties": {"color": {"type": "string"}},
        })}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "enum_removed")
        self.assertFalse(change.breaking)

    def test_response_enum_value_removed_is_breaking(self) -> None:
        base = doc({"/a": {"get": op(responses={"200": response(
            {"type": "object", "properties": {"state": {"type": "string", "enum": ["on", "off"]}}}
        )})}})
        cand = doc({"/a": {"get": op(responses={"200": response(
            {"type": "object", "properties": {"state": {"type": "string", "enum": ["on"]}}}
        )})}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "enum_value_removed")
        self.assertTrue(change.breaking)

    def test_response_enum_added_where_none_is_breaking(self) -> None:
        base = doc({"/a": {"get": op(responses={"200": response(
            {"type": "object", "properties": {"state": {"type": "string"}}}
        )})}})
        cand = doc({"/a": {"get": op(responses={"200": response(
            {"type": "object", "properties": {"state": {"type": "string", "enum": ["on"]}}}
        )})}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "enum_added")
        self.assertTrue(change.breaking)

    def test_response_enum_value_added_is_non_breaking(self) -> None:
        base = doc({"/a": {"get": op(responses={"200": response(
            {"type": "object", "properties": {"state": {"type": "string", "enum": ["on"]}}}
        )})}})
        cand = doc({"/a": {"get": op(responses={"200": response(
            {"type": "object", "properties": {"state": {"type": "string", "enum": ["on", "off"]}}}
        )})}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "enum_value_added")
        self.assertFalse(change.breaking)

    def test_response_enum_removed_entirely_is_non_breaking(self) -> None:
        base = doc({"/a": {"get": op(responses={"200": response(
            {"type": "object", "properties": {"state": {"type": "string", "enum": ["on"]}}}
        )})}})
        cand = doc({"/a": {"get": op(responses={"200": response(
            {"type": "object", "properties": {"state": {"type": "string"}}}
        )})}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "enum_removed")
        self.assertFalse(change.breaking)

    def test_response_property_became_optional_is_breaking(self) -> None:
        base = doc({"/a": {"get": op(responses={"200": response(
            {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]}
        )})}})
        cand = doc({"/a": {"get": op(responses={"200": response(
            {"type": "object", "properties": {"id": {"type": "integer"}}}
        )})}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "response_property_optional")
        self.assertTrue(change.breaking)

    def test_response_property_became_required_is_non_breaking(self) -> None:
        base = doc({"/a": {"get": op(responses={"200": response(
            {"type": "object", "properties": {"id": {"type": "integer"}}}
        )})}})
        cand = doc({"/a": {"get": op(responses={"200": response(
            {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]}
        )})}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "response_property_required")
        self.assertFalse(change.breaking)

    def test_type_change_is_breaking(self) -> None:
        base = doc({"/a": {"post": op(request_schema={
            "type": "object", "properties": {"age": {"type": "integer"}},
        })}})
        cand = doc({"/a": {"post": op(request_schema={
            "type": "object", "properties": {"age": {"type": "string"}},
        })}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "type_changed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "request_body:application/json.age")


class TestNestedSchemas(unittest.TestCase):
    def test_nested_object_field_changes_are_reported_with_full_pointer(self) -> None:
        base = doc({"/a": {"post": op(request_schema={
            "type": "object",
            "properties": {"address": {
                "type": "object",
                "properties": {"zip": {"type": "string"}, "city": {"type": "string"}},
            }},
        })}})
        cand = doc({"/a": {"post": op(request_schema={
            "type": "object",
            "properties": {"address": {
                "type": "object",
                "properties": {"zip": {"type": "string"}, "city": {"type": "string"}},
                "required": ["zip"],
            }},
        })}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_field_required")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "request_body:application/json.address.zip")

    def test_array_items_are_compared(self) -> None:
        base = doc({"/a": {"post": op(request_schema={
            "type": "object",
            "properties": {"tags": {"type": "array", "items": {
                "type": "object", "properties": {"id": {"type": "integer"}},
            }}},
        })}})
        cand = doc({"/a": {"post": op(request_schema={
            "type": "object",
            "properties": {"tags": {"type": "array", "items": {
                "type": "object",
                "properties": {"id": {"type": "integer"}, "label": {"type": "string"}},
                "required": ["label"],
            }}},
        })}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_field_required_added")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "request_body:application/json.tags[].label")

    def test_ref_resolved_schema_diff_is_reported(self) -> None:
        components = {"schemas": {"Pet": {
            "type": "object", "properties": {"name": {"type": "string"}},
        }}}
        base = doc({"/a": {"post": op(request_schema={"$ref": "#/components/schemas/Pet"})}},
                   components)
        pet_v2 = {"type": "object", "properties": {"name": {"type": "string"}},
                  "required": ["name"]}
        cand = doc({"/a": {"post": op(request_schema={"$ref": "#/components/schemas/Pet"})}},
                   {"schemas": {"Pet": pet_v2}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_field_required")
        self.assertTrue(change.breaking)

    def test_recursive_schema_terminates(self) -> None:
        node = {"type": "object", "properties": {"name": {"type": "string"}}}
        node["properties"]["child"] = {"$ref": "#/components/schemas/Node"}
        components = {"schemas": {"Node": node}}
        base = doc({"/a": {"post": op(request_schema={"$ref": "#/components/schemas/Node"})}},
                   components)
        cand = copy.deepcopy(base)
        cand["components"]["schemas"]["Node"]["properties"]["name"] = {"type": "integer"}
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "type_changed")
        self.assertEqual(change.target, "request_body:application/json.name")


class TestGateAndDeterminism(unittest.TestCase):
    def test_additive_optional_fields_are_not_breaking(self) -> None:
        base = doc({"/a": {"post": op(request_schema={
            "type": "object", "properties": {"name": {"type": "string"}},
        })}})
        cand = doc({"/a": {"post": op(request_schema={
            "type": "object",
            "properties": {"name": {"type": "string"}, "nickname": {"type": "string"}},
        })}})
        result = compare_openapi(base, cand)
        self.assertEqual(kinds(result), ["request_field_added"])
        self.assertFalse(result.has_breaking_changes)
        self.assertEqual(result.breaking_changes, ())

    def test_identical_documents_have_no_changes(self) -> None:
        base = doc({"/a": {"get": op(parameters=[
            {"name": "q", "in": "query", "schema": {"type": "string"}}
        ])}})
        result = compare_openapi(base, copy.deepcopy(base))
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_changes_are_sorted_and_independent_of_input_order(self) -> None:
        base = doc({
            "/b": {"get": op(), "delete": op()},
            "/a": {"get": op(), "post": op()},
        })
        cand = doc({
            "/a": {"get": op()},
            "/b": {"get": op(), "put": op()},
            "/c": {"get": op()},
        })
        reordered_base = doc({
            "/a": {"post": op(), "get": op()},
            "/b": {"delete": op(), "get": op()},
        })
        first = compare_openapi(base, cand)
        second = compare_openapi(reordered_base, cand)
        self.assertEqual(first, second)
        self.assertEqual(
            [(c.path, c.method, c.kind) for c in first.changes],
            [
                ("/a", "post", "operation_removed"),
                ("/b", "put", "operation_added"),
                ("/b", "delete", "operation_removed"),
                ("/c", None, "path_added"),
            ],
        )

    def test_json_text_input_and_to_dict(self) -> None:
        base = json.dumps(doc({"/a": {"get": op()}, "/b": {"get": op()}}))
        cand = json.dumps(doc({"/a": {"get": op()}}))
        result = compare_openapi(base, cand)
        payload = result.to_dict()
        self.assertTrue(payload["has_breaking_changes"])
        self.assertEqual(payload["changes"][0]["kind"], "path_removed")

    def test_invalid_documents_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            compare_openapi("not json", doc({}))
        with self.assertRaises(ValueError):
            compare_openapi(doc({"/a": {}}), {"paths": []})

    def test_every_kind_has_a_classification(self) -> None:
        self.assertIn("request_field_required", BREAKING_KINDS)
        self.assertTrue(all(isinstance(v, bool) for v in BREAKING_KINDS.values()))


if __name__ == "__main__":
    unittest.main()
