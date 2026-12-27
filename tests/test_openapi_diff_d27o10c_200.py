import copy
import unittest

from repo_ready.openapi_diff_d27o10c_200 import (
    HTTP_METHODS,
    OpenApiChange,
    OpenApiComparison,
    compare_openapi,
)


def _spec(operation=None, path="/items", method="get", schemas=None):
    op = {"responses": {"200": {"description": "ok"}}}
    op.update(operation or {})
    doc = {"openapi": "3.0.3", "paths": {path: {method: op}}}
    if schemas is not None:
        doc["components"] = {"schemas": schemas}
    return doc


def _json_body(schema, required=None):
    body = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        body["required"] = required
    return body


def _response(schema):
    return {"200": {"description": "ok", "content": {"application/json": {"schema": schema}}}}


def _kinds(base, candidate):
    return [(c.kind, c.breaking) for c in compare_openapi(base, candidate).changes]


def _one(base, candidate):
    changes = compare_openapi(base, candidate).changes
    assert len(changes) == 1, changes
    return changes[0]


class ComparisonShapeTests(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        doc = _spec({"parameters": [{"name": "q", "in": "query", "schema": {"type": "string"}}]})
        result = compare_openapi(doc, copy.deepcopy(doc))
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_changes_are_sorted_and_independent_of_insertion_order(self):
        base = {"paths": {}}
        candidate = {"paths": {}}
        for path in ("/b", "/a", "/c"):
            base["paths"][path] = {"get": {"responses": {"200": {"description": "x"}}}}
        base["paths"]["/z"] = {"get": {"responses": {"200": {"description": "x"}}}}
        candidate["paths"]["/z"] = {
            "get": {"responses": {"200": {"description": "x"}, "404": {"description": "n"}}}
        }
        first = compare_openapi(base, candidate)
        reordered_base = {"paths": dict(reversed(list(base["paths"].items())))}
        second = compare_openapi(reordered_base, candidate)
        self.assertEqual(first, second)
        paths = [c.path for c in first.changes]
        self.assertEqual(paths, sorted(paths))
        self.assertEqual(
            [c.kind for c in first.changes],
            ["path_removed", "path_removed", "path_removed", "status_code_added"],
        )

    def test_changes_are_frozen_dataclasses_with_dict_form(self):
        change = _one(_spec(), {"paths": {}})
        self.assertIsInstance(change, OpenApiChange)
        self.assertEqual(change.to_dict()["kind"], "path_removed")
        result = compare_openapi(_spec(), {"paths": {}})
        self.assertIsInstance(result, OpenApiComparison)
        self.assertEqual(result.to_dict()["has_breaking_changes"], True)

    def test_gate_is_false_for_additive_only_changes(self):
        base = _spec()
        candidate = _spec()
        candidate["paths"]["/new"] = {"get": {"responses": {"200": {"description": "x"}}}}
        result = compare_openapi(base, candidate)
        self.assertEqual([c.kind for c in result.changes], ["path_added"])
        self.assertFalse(result.has_breaking_changes)
        self.assertEqual(result.breaking_changes, ())

    def test_gate_is_true_when_any_change_is_breaking(self):
        result = compare_openapi(_spec(), {"paths": {}})
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(len(result.breaking_changes), 1)

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(TypeError):
            compare_openapi("{}", {})
        with self.assertRaises(ValueError):
            compare_openapi({"paths": []}, {})
        with self.assertRaises(ValueError):
            compare_openapi(_spec(), _spec({"parameters": "bad"}))
        with self.assertRaises(ValueError):
            compare_openapi(
                _spec({"parameters": [{"name": "q", "in": "query", "schema": {"type": "string"}}]}),
                _spec({"parameters": [{"name": "q", "in": "query", "schema": {"$ref": "http://x"}}]}),
            )


class PathAndMethodTests(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        change = _one(_spec(path="/a"), {"paths": {}})
        self.assertEqual((change.kind, change.breaking, change.path), ("path_removed", True, "/a"))

    def test_added_path_is_non_breaking(self):
        base = {"paths": {}}
        change = _one(base, _spec(path="/a"))
        self.assertEqual((change.kind, change.breaking), ("path_added", False))

    def test_removed_method_is_breaking(self):
        base = _spec(method="get")
        base["paths"]["/items"]["delete"] = {"responses": {"204": {"description": "x"}}}
        candidate = _spec(method="get")
        change = _one(base, candidate)
        self.assertEqual((change.kind, change.breaking, change.method), ("operation_removed", True, "delete"))

    def test_added_method_is_non_breaking(self):
        base = _spec(method="get")
        candidate = copy.deepcopy(base)
        candidate["paths"]["/items"]["post"] = {"responses": {"201": {"description": "x"}}}
        change = _one(base, candidate)
        self.assertEqual((change.kind, change.breaking, change.method), ("operation_added", False, "post"))
        self.assertIn("post", HTTP_METHODS)

    def test_removed_status_code_is_breaking(self):
        base = _spec()
        base["paths"]["/items"]["get"]["responses"]["404"] = {"description": "missing"}
        change = _one(base, _spec())
        self.assertEqual((change.kind, change.breaking, change.location), ("status_code_removed", True, "response:404"))

    def test_added_status_code_is_non_breaking(self):
        candidate = _spec()
        candidate["paths"]["/items"]["get"]["responses"]["404"] = {"description": "missing"}
        change = _one(_spec(), candidate)
        self.assertEqual((change.kind, change.breaking), ("status_code_added", False))


class ParameterTests(unittest.TestCase):
    def test_newly_required_param_is_breaking(self):
        candidate = _spec({"parameters": [{"name": "page", "in": "query", "required": True, "schema": {"type": "integer"}}]})
        change = _one(_spec(), candidate)
        self.assertEqual((change.kind, change.breaking), ("required_parameter_added", True))

    def test_optional_param_made_required_is_breaking(self):
        p = {"name": "page", "in": "query", "schema": {"type": "integer"}}
        base = _spec({"parameters": [dict(p)]})
        candidate = _spec({"parameters": [dict(p, required=True)]})
        change = _one(base, candidate)
        self.assertEqual((change.kind, change.breaking), ("parameter_became_required", True))

    def test_added_optional_param_is_non_breaking(self):
        candidate = _spec({"parameters": [{"name": "page", "in": "query", "schema": {"type": "integer"}}]})
        change = _one(_spec(), candidate)
        self.assertEqual((change.kind, change.breaking), ("parameter_added", False))

    def test_param_made_optional_is_non_breaking(self):
        p = {"name": "page", "in": "query", "schema": {"type": "integer"}}
        base = _spec({"parameters": [dict(p, required=True)]})
        change = _one(base, _spec({"parameters": [dict(p)]}))
        self.assertEqual((change.kind, change.breaking), ("parameter_became_optional", False))

    def test_removed_param_is_non_breaking(self):
        base = _spec({"parameters": [{"name": "page", "in": "query", "schema": {"type": "integer"}}]})
        change = _one(base, _spec())
        self.assertEqual((change.kind, change.breaking), ("parameter_removed", False))

    def test_path_level_parameters_apply_to_operations(self):
        base = _spec()
        base["paths"]["/items"]["parameters"] = [{"name": "tenant", "in": "header", "required": False, "schema": {"type": "string"}}]
        candidate = copy.deepcopy(base)
        candidate["paths"]["/items"]["parameters"][0]["required"] = True
        change = _one(base, candidate)
        self.assertEqual((change.kind, change.breaking), ("parameter_became_required", True))

    def test_parameter_ref_is_resolved(self):
        base = _spec({"parameters": [{"$ref": "#/components/parameters/Page"}]})
        base["components"] = {"parameters": {"Page": {"name": "page", "in": "query", "schema": {"type": "integer"}}}}
        candidate = copy.deepcopy(base)
        candidate["components"]["parameters"]["Page"]["required"] = True
        change = _one(base, candidate)
        self.assertEqual((change.kind, change.breaking), ("parameter_became_required", True))

    def test_type_changed_param_is_breaking(self):
        base = _spec({"parameters": [{"name": "page", "in": "query", "schema": {"type": "integer"}}]})
        candidate = _spec({"parameters": [{"name": "page", "in": "query", "schema": {"type": "string"}}]})
        change = _one(base, candidate)
        self.assertEqual((change.kind, change.breaking, change.location), ("type_changed", True, "parameter:query:page"))

    def test_enum_added_to_param_is_breaking(self):
        base = _spec({"parameters": [{"name": "sort", "in": "query", "schema": {"type": "string"}}]})
        candidate = _spec({"parameters": [{"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc"]}}]})
        change = _one(base, candidate)
        self.assertEqual((change.kind, change.breaking), ("enum_added", True))

    def test_request_enum_gained_value_is_non_breaking(self):
        base = _spec({"parameters": [{"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc"]}}]})
        candidate = _spec({"parameters": [{"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc", "desc"]}}]})
        change = _one(base, candidate)
        self.assertEqual((change.kind, change.breaking), ("enum_widened", False))

    def test_request_enum_removed_altogether_is_non_breaking(self):
        base = _spec({"parameters": [{"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc"]}}]})
        candidate = _spec({"parameters": [{"name": "sort", "in": "query", "schema": {"type": "string"}}]})
        change = _one(base, candidate)
        self.assertEqual((change.kind, change.breaking), ("enum_removed", False))

    def test_request_enum_narrowed_is_breaking(self):
        base = _spec({"parameters": [{"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc", "desc"]}}]})
        candidate = _spec({"parameters": [{"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc"]}}]})
        change = _one(base, candidate)
        self.assertEqual((change.kind, change.breaking), ("enum_narrowed", True))
        self.assertIn("'desc'", change.message)


class RequestBodyTests(unittest.TestCase):
    def _post(self, body=None):
        op = {"responses": {"201": {"description": "x"}}}
        if body is not None:
            op["requestBody"] = body
        return _spec(op, method="post")

    def test_request_body_became_required_is_breaking(self):
        base = self._post(_json_body({"type": "object"}, required=False))
        candidate = self._post(_json_body({"type": "object"}, required=True))
        change = _one(base, candidate)
        self.assertEqual((change.kind, change.breaking), ("request_body_became_required", True))

    def test_request_body_became_optional_is_non_breaking(self):
        base = self._post(_json_body({"type": "object"}, required=True))
        candidate = self._post(_json_body({"type": "object"}, required=False))
        change = _one(base, candidate)
        self.assertEqual((change.kind, change.breaking), ("request_body_became_optional", False))

    def test_request_body_added_optional_is_non_breaking(self):
        change = _one(self._post(), self._post(_json_body({"type": "object"})))
        self.assertEqual((change.kind, change.breaking), ("request_body_added", False))

    def test_request_body_added_required_is_breaking(self):
        change = _one(self._post(), self._post(_json_body({"type": "object"}, required=True)))
        self.assertEqual((change.kind, change.breaking), ("request_body_added_required", True))

    def test_request_body_removed_is_non_breaking(self):
        change = _one(self._post(_json_body({"type": "object"})), self._post())
        self.assertEqual((change.kind, change.breaking), ("request_body_removed", False))

    def test_request_media_type_added_is_non_breaking(self):
        base = self._post(_json_body({"type": "object"}))
        candidate = copy.deepcopy(base)
        candidate["paths"]["/items"]["post"]["requestBody"]["content"]["text/plain"] = {"schema": {"type": "string"}}
        change = _one(base, candidate)
        self.assertEqual((change.kind, change.breaking), ("request_media_type_added", False))

    def test_request_media_type_removed_is_non_breaking(self):
        base = self._post(_json_body({"type": "object"}))
        candidate = copy.deepcopy(base)
        del candidate["paths"]["/items"]["post"]["requestBody"]["content"]["application/json"]
        change = _one(base, candidate)
        self.assertEqual((change.kind, change.breaking), ("request_media_type_removed", False))


class RequestSchemaTests(unittest.TestCase):
    def _body(self, schema):
        return _spec({"requestBody": _json_body(schema)}, method="post")

    def test_newly_required_request_field_is_breaking(self):
        base = self._body({"type": "object", "properties": {"name": {"type": "string"}}})
        candidate = self._body({"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}}, "required": ["age"]})
        change = _one(base, candidate)
        self.assertEqual((change.kind, change.breaking, change.field), ("required_field_added", True, "age"))

    def test_existing_field_made_required_is_breaking(self):
        base = self._body({"type": "object", "properties": {"name": {"type": "string"}}})
        candidate = self._body({"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]})
        change = _one(base, candidate)
        self.assertEqual((change.kind, change.breaking), ("field_became_required", True))

    def test_added_optional_request_field_is_non_breaking(self):
        base = self._body({"type": "object", "properties": {"name": {"type": "string"}}})
        candidate = self._body({"type": "object", "properties": {"name": {"type": "string"}, "nick": {"type": "string"}}})
        change = _one(base, candidate)
        self.assertEqual((change.kind, change.breaking, change.field), ("field_added", False, "nick"))

    def test_request_field_made_optional_is_non_breaking(self):
        base = self._body({"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]})
        candidate = self._body({"type": "object", "properties": {"name": {"type": "string"}}})
        change = _one(base, candidate)
        self.assertEqual((change.kind, change.breaking), ("field_became_optional", False))

    def test_removed_request_field_is_non_breaking(self):
        base = self._body({"type": "object", "properties": {"name": {"type": "string"}, "nick": {"type": "string"}}})
        candidate = self._body({"type": "object", "properties": {"name": {"type": "string"}}})
        change = _one(base, candidate)
        self.assertEqual((change.kind, change.breaking, change.field), ("field_removed", False, "nick"))

    def test_type_changed_request_field_is_breaking(self):
        base = self._body({"type": "object", "properties": {"age": {"type": "integer"}}})
        candidate = self._body({"type": "object", "properties": {"age": {"type": "string"}}})
        change = _one(base, candidate)
        self.assertEqual((change.kind, change.breaking, change.field), ("type_changed", True, "age"))

    def test_enum_added_to_request_field_is_breaking(self):
        base = self._body({"type": "object", "properties": {"role": {"type": "string"}}})
        candidate = self._body({"type": "object", "properties": {"role": {"type": "string", "enum": ["admin"]}}})
        change = _one(base, candidate)
        self.assertEqual((change.kind, change.breaking, change.field), ("enum_added", True, "role"))

    def test_request_field_enum_gained_value_is_non_breaking(self):
        base = self._body({"type": "object", "properties": {"role": {"type": "string", "enum": ["admin"]}}})
        candidate = self._body({"type": "object", "properties": {"role": {"type": "string", "enum": ["admin", "user"]}}})
        change = _one(base, candidate)
        self.assertEqual((change.kind, change.breaking), ("enum_widened", False))

    def test_request_field_enum_removed_altogether_is_non_breaking(self):
        base = self._body({"type": "object", "properties": {"role": {"type": "string", "enum": ["admin"]}}})
        candidate = self._body({"type": "object", "properties": {"role": {"type": "string"}}})
        change = _one(base, candidate)
        self.assertEqual((change.kind, change.breaking), ("enum_removed", False))

    def test_request_field_enum_narrowed_is_breaking(self):
        base = self._body({"type": "object", "properties": {"role": {"type": "string", "enum": ["admin", "user"]}}})
        candidate = self._body({"type": "object", "properties": {"role": {"type": "string", "enum": ["admin"]}}})
        change = _one(base, candidate)
        self.assertEqual((change.kind, change.breaking), ("enum_narrowed", True))


class ResponseTests(unittest.TestCase):
    def _get(self, schema):
        return _spec({"responses": _response(schema)})

    def test_removed_response_property_is_breaking(self):
        base = self._get({"type": "object", "properties": {"id": {"type": "string"}, "name": {"type": "string"}}})
        candidate = self._get({"type": "object", "properties": {"id": {"type": "string"}}})
        change = _one(base, candidate)
        self.assertEqual((change.kind, change.breaking, change.field), ("response_property_removed", True, "name"))

    def test_added_response_property_is_non_breaking(self):
        base = self._get({"type": "object", "properties": {"id": {"type": "string"}}})
        candidate = self._get({"type": "object", "properties": {"id": {"type": "string"}, "name": {"type": "string"}}})
        change = _one(base, candidate)
        self.assertEqual((change.kind, change.breaking), ("response_property_added", False))

    def test_response_property_became_optional_is_breaking(self):
        base = self._get({"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]})
        candidate = self._get({"type": "object", "properties": {"id": {"type": "string"}}})
        change = _one(base, candidate)
        self.assertEqual((change.kind, change.breaking), ("response_property_became_optional", True))

    def test_response_property_became_required_is_non_breaking(self):
        base = self._get({"type": "object", "properties": {"id": {"type": "string"}}})
        candidate = self._get({"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]})
        change = _one(base, candidate)
        self.assertEqual((change.kind, change.breaking), ("response_property_became_required", False))

    def test_type_changed_response_property_is_breaking(self):
        base = self._get({"type": "object", "properties": {"count": {"type": "integer"}}})
        candidate = self._get({"type": "object", "properties": {"count": {"type": "string"}}})
        change = _one(base, candidate)
        self.assertEqual((change.kind, change.breaking, change.field), ("type_changed", True, "count"))

    def test_response_enum_narrowed_is_breaking(self):
        base = self._get({"type": "string", "enum": ["a", "b"]})
        candidate = self._get({"type": "string", "enum": ["a"]})
        change = _one(base, candidate)
        self.assertEqual((change.kind, change.breaking), ("enum_narrowed", True))

    def test_response_enum_added_to_field_without_one_is_breaking(self):
        base = self._get({"type": "string"})
        candidate = self._get({"type": "string", "enum": ["a"]})
        change = _one(base, candidate)
        self.assertEqual((change.kind, change.breaking), ("enum_added", True))

    def test_response_enum_gained_value_is_non_breaking(self):
        base = self._get({"type": "string", "enum": ["a"]})
        candidate = self._get({"type": "string", "enum": ["a", "b"]})
        change = _one(base, candidate)
        self.assertEqual((change.kind, change.breaking), ("enum_widened", False))

    def test_response_enum_removed_altogether_is_non_breaking(self):
        base = self._get({"type": "string", "enum": ["a"]})
        candidate = self._get({"type": "string"})
        change = _one(base, candidate)
        self.assertEqual((change.kind, change.breaking), ("enum_removed", False))

    def test_removed_response_media_type_is_breaking(self):
        base = self._get({"type": "string"})
        candidate = _spec()
        candidate["paths"]["/items"]["get"]["responses"]["200"] = {"description": "ok", "content": {"text/plain": {"schema": {"type": "string"}}}}
        kinds = _kinds(base, candidate)
        self.assertIn(("response_media_type_removed", True), kinds)

    def test_response_media_type_added_is_non_breaking(self):
        base = self._get({"type": "string"})
        candidate = copy.deepcopy(base)
        candidate["paths"]["/items"]["get"]["responses"]["200"]["content"]["text/plain"] = {"schema": {"type": "string"}}
        change = _one(base, candidate)
        self.assertEqual((change.kind, change.breaking), ("response_media_type_added", False))


class NestedSchemaTests(unittest.TestCase):
    def _body(self, schema):
        return _spec({"requestBody": _json_body(schema)}, method="post")

    def test_nested_required_field_in_object_is_breaking(self):
        base = self._body({"type": "object", "properties": {"address": {"type": "object", "properties": {"zip": {"type": "string"}}}}})
        candidate = self._body({"type": "object", "properties": {"address": {"type": "object", "properties": {"zip": {"type": "string"}}, "required": ["zip"]}}})
        change = _one(base, candidate)
        self.assertEqual((change.kind, change.breaking, change.field), ("field_became_required", True, "address.zip"))

    def test_nested_enum_narrowed_in_array_items_is_breaking(self):
        base = self._body({"type": "object", "properties": {"tags": {"type": "array", "items": {"type": "string", "enum": ["a", "b"]}}}})
        candidate = self._body({"type": "object", "properties": {"tags": {"type": "array", "items": {"type": "string", "enum": ["a"]}}}})
        change = _one(base, candidate)
        self.assertEqual((change.kind, change.breaking, change.field), ("enum_narrowed", True, "tags[]"))

    def test_nested_added_optional_field_in_array_items_is_non_breaking(self):
        base = self._body({"type": "object", "properties": {"items": {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "string"}}}}}})
        candidate = self._body({"type": "object", "properties": {"items": {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "string"}, "note": {"type": "string"}}}}}})
        change = _one(base, candidate)
        self.assertEqual((change.kind, change.breaking, change.field), ("field_added", False, "items[].note"))

    def test_nested_response_property_removed_is_breaking(self):
        base = _spec({"responses": _response({"type": "object", "properties": {"user": {"type": "object", "properties": {"id": {"type": "string"}, "email": {"type": "string"}}}}})})
        candidate = _spec({"responses": _response({"type": "object", "properties": {"user": {"type": "object", "properties": {"id": {"type": "string"}}}}})})
        change = _one(base, candidate)
        self.assertEqual((change.kind, change.breaking, change.field), ("response_property_removed", True, "user.email"))

    def test_nested_type_changed_is_breaking(self):
        base = self._body({"type": "object", "properties": {"a": {"type": "object", "properties": {"b": {"type": "integer"}}}}})
        candidate = self._body({"type": "object", "properties": {"a": {"type": "object", "properties": {"b": {"type": "boolean"}}}}})
        change = _one(base, candidate)
        self.assertEqual((change.kind, change.breaking, change.field), ("type_changed", True, "a.b"))

    def test_ref_schemas_are_resolved(self):
        schemas = {"Address": {"type": "object", "properties": {"zip": {"type": "string"}}}}
        base = self._body({"type": "object", "properties": {"address": {"$ref": "#/components/schemas/Address"}}})
        base["components"] = {"schemas": schemas}
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Address"]["required"] = ["zip"]
        change = _one(base, candidate)
        self.assertEqual((change.kind, change.breaking, change.field), ("field_became_required", True, "address.zip"))

    def test_recursive_ref_schema_terminates(self):
        schema = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}, "name": {"type": "string"}}}
        base = self._body({"$ref": "#/components/schemas/Node"})
        base["components"] = {"schemas": {"Node": schema}}
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["name"]["enum"] = ["x"]
        change = _one(base, candidate)
        self.assertEqual((change.kind, change.breaking, change.field), ("enum_added", True, "name"))

    def test_unresolvable_ref_is_rejected(self):
        base = self._body({"$ref": "#/components/schemas/Missing"})
        with self.assertRaises(ValueError):
            compare_openapi(base, copy.deepcopy(base))


if __name__ == "__main__":
    unittest.main()
