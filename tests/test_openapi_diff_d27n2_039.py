import copy
import unittest

from repo_ready.openapi_diff_d27n2_039 import (
    OpenApiChange,
    OpenApiDiffResult,
    compare_openapi_specs,
)


def _doc(paths, **components):
    doc = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths}
    if components:
        doc["components"] = components
    return doc


def _json_body(schema, required=False):
    body = {"content": {"application/json": {"schema": schema}}}
    if required:
        body["required"] = True
    return body


def _json_response(schema):
    return {"description": "ok", "content": {"application/json": {"schema": schema}}}


def _post_users(request_schema=None, responses=None, request_required=False, params=None):
    op = {"responses": responses or {"200": _json_response({"type": "object"})}}
    if request_schema is not None:
        op["requestBody"] = _json_body(request_schema, required=request_required)
    if params is not None:
        op["parameters"] = params
    return _doc({"/users": {"post": op}})


def _changes(base, candidate, kind=None):
    result = compare_openapi_specs(base, candidate)
    return [c for c in result.changes if kind is None or c.kind == kind]


def _kinds(base, candidate):
    return [c.kind for c in compare_openapi_specs(base, candidate).changes]


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        base = _doc({"/a": {"get": {}}, "/b": {"get": {}}})
        candidate = _doc({"/a": {"get": {}}})
        result = compare_openapi_specs(base, candidate)
        self.assertEqual([c.kind for c in result.changes], ["path_removed"])
        self.assertTrue(result.changes[0].breaking)
        self.assertEqual(result.changes[0].path, "/b")
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method_is_breaking(self):
        base = _doc({"/a": {"get": {}, "delete": {}}})
        candidate = _doc({"/a": {"get": {}}})
        result = compare_openapi_specs(base, candidate)
        self.assertEqual([(c.kind, c.method, c.breaking) for c in result.changes],
                         [("operation_removed", "delete", True)])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_response_status_is_breaking(self):
        base = _doc({"/a": {"get": {"responses": {"200": {"description": "ok"}, "404": {"description": "no"}}}}})
        candidate = _doc({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        self.assertEqual(_kinds(base, candidate), ["response_removed"])
        self.assertTrue(compare_openapi_specs(base, candidate).has_breaking_changes)

    def test_removed_response_property_is_breaking(self):
        base = _post_users(responses={"200": _json_response({
            "type": "object", "properties": {"id": {"type": "string"}, "name": {"type": "string"}},
        })})
        candidate = _post_users(responses={"200": _json_response({
            "type": "object", "properties": {"id": {"type": "string"}},
        })})
        changes = _changes(base, candidate, "response_property_removed")
        self.assertEqual(len(changes), 1)
        self.assertTrue(changes[0].breaking)
        self.assertEqual(changes[0].status, "200")
        self.assertEqual(changes[0].target, "body[application/json].name")

    def test_removed_request_media_type_is_breaking(self):
        base = _post_users(request_schema={"type": "object"})
        candidate = copy.deepcopy(base)
        candidate["paths"]["/users"]["post"]["requestBody"]["content"] = {
            "application/xml": {"schema": {"type": "object"}}
        }
        kinds = _kinds(base, candidate)
        self.assertIn("request_media_type_removed", kinds)
        self.assertIn("request_media_type_added", kinds)
        self.assertTrue(_changes(base, candidate, "request_media_type_removed")[0].breaking)
        self.assertFalse(_changes(base, candidate, "request_media_type_added")[0].breaking)

    def test_removed_request_field_is_not_breaking(self):
        base = _post_users(request_schema={"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}}})
        candidate = _post_users(request_schema={"type": "object", "properties": {"a": {"type": "string"}}})
        changes = _changes(base, candidate, "request_field_removed")
        self.assertEqual(len(changes), 1)
        self.assertFalse(changes[0].breaking)
        self.assertFalse(compare_openapi_specs(base, candidate).has_breaking_changes)

    def test_removed_parameter_is_not_breaking(self):
        params = [{"name": "limit", "in": "query", "schema": {"type": "integer"}}]
        base = _doc({"/a": {"get": {"parameters": params}}})
        candidate = _doc({"/a": {"get": {}}})
        changes = compare_openapi_specs(base, candidate).changes
        self.assertEqual([(c.kind, c.breaking) for c in changes], [("parameter_removed", False)])


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_query_parameter_is_breaking(self):
        base = _doc({"/a": {"get": {}}})
        candidate = _doc({"/a": {"get": {"parameters": [
            {"name": "q", "in": "query", "required": True, "schema": {"type": "string"}}
        ]}}})
        result = compare_openapi_specs(base, candidate)
        self.assertEqual([(c.kind, c.target, c.breaking) for c in result.changes],
                         [("parameter_required_added", "query:q", True)])
        self.assertTrue(result.has_breaking_changes)

    def test_optional_parameter_that_became_required_is_breaking(self):
        base = _doc({"/a": {"get": {"parameters": [{"name": "q", "in": "query"}]}}})
        candidate = _doc({"/a": {"get": {"parameters": [{"name": "q", "in": "query", "required": True}]}}})
        self.assertEqual(_kinds(base, candidate), ["parameter_became_required"])
        self.assertTrue(compare_openapi_specs(base, candidate).has_breaking_changes)

    def test_required_parameter_that_became_optional_is_not_breaking(self):
        base = _doc({"/a": {"get": {"parameters": [{"name": "q", "in": "query", "required": True}]}}})
        candidate = _doc({"/a": {"get": {"parameters": [{"name": "q", "in": "query"}]}}})
        result = compare_openapi_specs(base, candidate)
        self.assertEqual([(c.kind, c.breaking) for c in result.changes],
                         [("parameter_became_optional", False)])
        self.assertFalse(result.has_breaking_changes)

    def test_path_level_parameter_is_inherited_by_operations(self):
        base = _doc({"/a/{id}": {"parameters": [{"name": "id", "in": "path"}], "get": {}}})
        candidate = _doc({"/a/{id}": {
            "parameters": [{"name": "id", "in": "path"}, {"name": "v", "in": "header", "required": True}],
            "get": {},
        }})
        self.assertEqual(_kinds(base, candidate), ["parameter_required_added"])

    def test_path_parameter_is_always_required(self):
        base = _doc({"/a/{id}": {"get": {}}})
        candidate = _doc({"/a/{id}": {"get": {"parameters": [{"name": "id", "in": "path"}]}}})
        changes = compare_openapi_specs(base, candidate).changes
        self.assertEqual([(c.kind, c.target, c.breaking) for c in changes],
                         [("parameter_required_added", "path:id", True)])

    def test_optional_parameter_added_is_not_breaking(self):
        base = _doc({"/a": {"get": {}}})
        candidate = _doc({"/a": {"get": {"parameters": [{"name": "q", "in": "query"}]}}})
        result = compare_openapi_specs(base, candidate)
        self.assertEqual([(c.kind, c.breaking) for c in result.changes], [("parameter_added", False)])
        self.assertFalse(result.has_breaking_changes)

    def test_parameter_ref_is_resolved(self):
        components = {"parameters": {"Limit": {"name": "limit", "in": "query", "required": True}}}
        base = _doc({"/a": {"get": {}}}, **components)
        candidate = _doc({"/a": {"get": {"parameters": [{"$ref": "#/components/parameters/Limit"}]}}}, **components)
        self.assertEqual(_kinds(base, candidate), ["parameter_required_added"])


class TestRequestSchemaFields(unittest.TestCase):
    def test_additive_optional_request_field_is_not_breaking(self):
        base = _post_users(request_schema={"type": "object", "properties": {"name": {"type": "string"}}})
        candidate = _post_users(request_schema={"type": "object", "properties": {
            "name": {"type": "string"}, "nickname": {"type": "string"},
        }})
        result = compare_openapi_specs(base, candidate)
        self.assertEqual([(c.kind, c.target, c.breaking) for c in result.changes],
                         [("request_field_added", "body[application/json].nickname", False)])
        self.assertFalse(result.has_breaking_changes)

    def test_new_required_request_field_is_breaking(self):
        base = _post_users(request_schema={"type": "object", "properties": {"name": {"type": "string"}}})
        candidate = _post_users(request_schema={
            "type": "object", "properties": {"name": {"type": "string"}, "email": {"type": "string"}},
            "required": ["email"],
        })
        self.assertEqual(_kinds(base, candidate), ["request_field_required_added"])
        self.assertTrue(compare_openapi_specs(base, candidate).has_breaking_changes)

    def test_existing_request_field_that_became_required_is_breaking(self):
        base = _post_users(request_schema={"type": "object", "properties": {"name": {"type": "string"}}})
        candidate = _post_users(request_schema={
            "type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"],
        })
        self.assertEqual(_kinds(base, candidate), ["request_field_became_required"])

    def test_request_field_that_became_optional_is_not_breaking(self):
        base = _post_users(request_schema={
            "type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"],
        })
        candidate = _post_users(request_schema={"type": "object", "properties": {"name": {"type": "string"}}})
        result = compare_openapi_specs(base, candidate)
        self.assertEqual([(c.kind, c.breaking) for c in result.changes],
                         [("request_field_became_optional", False)])
        self.assertFalse(result.has_breaking_changes)

    def test_nested_request_field_newly_required_is_breaking(self):
        base = _post_users(request_schema={"type": "object", "properties": {
            "address": {"type": "object", "properties": {"city": {"type": "string"}}},
        }})
        candidate = _post_users(request_schema={"type": "object", "properties": {
            "address": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        }})
        changes = compare_openapi_specs(base, candidate).changes
        self.assertEqual([(c.kind, c.target) for c in changes],
                         [("request_field_became_required", "body[application/json].address.city")])
        self.assertTrue(changes[0].breaking)

    def test_nested_array_item_enum_narrowed_is_breaking(self):
        base = _post_users(request_schema={"type": "object", "properties": {"tags": {
            "type": "array", "items": {"type": "string", "enum": ["a", "b", "c"]},
        }}})
        candidate = _post_users(request_schema={"type": "object", "properties": {"tags": {
            "type": "array", "items": {"type": "string", "enum": ["a", "b"]},
        }}})
        changes = compare_openapi_specs(base, candidate).changes
        self.assertEqual([(c.kind, c.target, c.breaking) for c in changes],
                         [("enum_narrowed", "body[application/json].tags[]", True)])

    def test_recursive_schema_terminates(self):
        components = {"schemas": {"Node": {"type": "object", "properties": {
            "child": {"$ref": "#/components/schemas/Node"},
            "label": {"type": "string"},
        }}}}
        base = _post_users(request_schema={"$ref": "#/components/schemas/Node"})
        base["components"] = components
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["label"]["enum"] = ["x"]
        changes = compare_openapi_specs(base, candidate).changes
        self.assertEqual([(c.kind, c.target) for c in changes], [("enum_added", "body[application/json].label")])


class TestRequestBodyAndEnums(unittest.TestCase):
    def test_request_body_became_required_is_breaking(self):
        base = _post_users(request_schema={"type": "object"})
        candidate = _post_users(request_schema={"type": "object"}, request_required=True)
        self.assertEqual(_kinds(base, candidate), ["request_body_became_required"])
        self.assertTrue(compare_openapi_specs(base, candidate).has_breaking_changes)

    def test_request_body_became_optional_is_not_breaking(self):
        base = _post_users(request_schema={"type": "object"}, request_required=True)
        candidate = _post_users(request_schema={"type": "object"})
        result = compare_openapi_specs(base, candidate)
        self.assertEqual([(c.kind, c.breaking) for c in result.changes],
                         [("request_body_became_optional", False)])

    def test_required_request_body_added_is_breaking(self):
        base = _post_users()
        candidate = _post_users(request_schema={"type": "object"}, request_required=True)
        result = compare_openapi_specs(base, candidate)
        self.assertEqual([(c.kind, c.breaking) for c in result.changes],
                         [("request_body_required_added", True)])
        self.assertTrue(result.has_breaking_changes)

    def test_optional_request_body_added_is_not_breaking(self):
        base = _post_users()
        candidate = _post_users(request_schema={"type": "object"})
        result = compare_openapi_specs(base, candidate)
        self.assertEqual([(c.kind, c.breaking) for c in result.changes],
                         [("request_body_added", False)])

    def test_request_enum_gained_value_is_not_breaking(self):
        base = _post_users(request_schema={"type": "object", "properties": {"role": {"type": "string", "enum": ["admin", "user"]}}})
        candidate = _post_users(request_schema={"type": "object", "properties": {"role": {"type": "string", "enum": ["admin", "user", "guest"]}}})
        result = compare_openapi_specs(base, candidate)
        self.assertEqual([(c.kind, c.breaking) for c in result.changes], [("enum_value_added", False)])
        self.assertFalse(result.has_breaking_changes)

    def test_request_enum_removed_altogether_is_not_breaking(self):
        base = _post_users(request_schema={"type": "object", "properties": {"role": {"type": "string", "enum": ["admin"]}}})
        candidate = _post_users(request_schema={"type": "object", "properties": {"role": {"type": "string"}}})
        result = compare_openapi_specs(base, candidate)
        self.assertEqual([(c.kind, c.breaking) for c in result.changes], [("enum_removed", False)])
        self.assertFalse(result.has_breaking_changes)

    def test_request_enum_narrowed_is_breaking(self):
        base = _post_users(request_schema={"type": "object", "properties": {"role": {"type": "string", "enum": ["admin", "user"]}}})
        candidate = _post_users(request_schema={"type": "object", "properties": {"role": {"type": "string", "enum": ["admin"]}}})
        result = compare_openapi_specs(base, candidate)
        self.assertEqual([(c.kind, c.breaking) for c in result.changes], [("enum_narrowed", True)])
        self.assertTrue(result.has_breaking_changes)

    def test_enum_added_to_request_field_with_none_is_breaking(self):
        base = _post_users(request_schema={"type": "object", "properties": {"role": {"type": "string"}}})
        candidate = _post_users(request_schema={"type": "object", "properties": {"role": {"type": "string", "enum": ["admin"]}}})
        result = compare_openapi_specs(base, candidate)
        self.assertEqual([(c.kind, c.breaking) for c in result.changes], [("enum_added", True)])

    def test_enum_added_to_parameter_with_none_is_breaking(self):
        base = _doc({"/a": {"get": {"parameters": [{"name": "sort", "in": "query", "schema": {"type": "string"}}]}}})
        candidate = _doc({"/a": {"get": {"parameters": [
            {"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc", "desc"]}}
        ]}}})
        result = compare_openapi_specs(base, candidate)
        self.assertEqual([(c.kind, c.target, c.breaking) for c in result.changes],
                         [("enum_added", "query:sort", True)])

    def test_response_enum_narrowed_is_breaking(self):
        base = _post_users(responses={"200": _json_response({"type": "object", "properties": {
            "state": {"type": "string", "enum": ["open", "closed"]}}})})
        candidate = _post_users(responses={"200": _json_response({"type": "object", "properties": {
            "state": {"type": "string", "enum": ["open"]}}})})
        result = compare_openapi_specs(base, candidate)
        self.assertEqual([(c.kind, c.breaking) for c in result.changes], [("enum_narrowed", True)])

    def test_response_enum_gained_value_is_not_breaking(self):
        base = _post_users(responses={"200": _json_response({"type": "object", "properties": {
            "state": {"type": "string", "enum": ["open"]}}})})
        candidate = _post_users(responses={"200": _json_response({"type": "object", "properties": {
            "state": {"type": "string", "enum": ["open", "closed"]}}})})
        result = compare_openapi_specs(base, candidate)
        self.assertEqual([(c.kind, c.breaking) for c in result.changes], [("enum_value_added", False)])

    def test_response_enum_removed_altogether_is_not_breaking(self):
        base = _post_users(responses={"200": _json_response({"type": "object", "properties": {
            "state": {"type": "string", "enum": ["open"]}}})})
        candidate = _post_users(responses={"200": _json_response({"type": "object", "properties": {
            "state": {"type": "string"}}})})
        result = compare_openapi_specs(base, candidate)
        self.assertEqual([(c.kind, c.breaking) for c in result.changes], [("enum_removed", False)])

    def test_response_enum_added_to_field_with_none_is_breaking(self):
        base = _post_users(responses={"200": _json_response({"type": "object", "properties": {
            "state": {"type": "string"}}})})
        candidate = _post_users(responses={"200": _json_response({"type": "object", "properties": {
            "state": {"type": "string", "enum": ["open"]}}})})
        result = compare_openapi_specs(base, candidate)
        self.assertEqual([(c.kind, c.breaking) for c in result.changes], [("enum_added", True)])


class TestResponseChanges(unittest.TestCase):
    def test_additive_response_property_is_not_breaking(self):
        base = _post_users(responses={"200": _json_response({"type": "object", "properties": {"id": {"type": "string"}}})})
        candidate = _post_users(responses={"200": _json_response({"type": "object", "properties": {
            "id": {"type": "string"}, "createdAt": {"type": "string"},
        }})})
        result = compare_openapi_specs(base, candidate)
        self.assertEqual([(c.kind, c.target, c.breaking) for c in result.changes],
                         [("response_property_added", "body[application/json].createdAt", False)])
        self.assertFalse(result.has_breaking_changes)

    def test_response_property_that_became_optional_is_breaking(self):
        base = _post_users(responses={"200": _json_response({"type": "object", "properties": {
            "id": {"type": "string"}}, "required": ["id"]})})
        candidate = _post_users(responses={"200": _json_response({"type": "object", "properties": {
            "id": {"type": "string"}}})})
        result = compare_openapi_specs(base, candidate)
        self.assertEqual([(c.kind, c.breaking) for c in result.changes], [("response_property_became_optional", True)])

    def test_response_property_that_became_required_is_not_breaking(self):
        base = _post_users(responses={"200": _json_response({"type": "object", "properties": {
            "id": {"type": "string"}}})})
        candidate = _post_users(responses={"200": _json_response({"type": "object", "properties": {
            "id": {"type": "string"}}, "required": ["id"]})})
        result = compare_openapi_specs(base, candidate)
        self.assertEqual([(c.kind, c.breaking) for c in result.changes], [("response_property_became_required", False)])

    def test_added_status_code_is_not_breaking(self):
        base = _doc({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        candidate = _doc({"/a": {"get": {"responses": {"200": {"description": "ok"}, "404": {"description": "no"}}}}})
        result = compare_openapi_specs(base, candidate)
        self.assertEqual([(c.kind, c.status, c.breaking) for c in result.changes], [("response_added", "404", False)])
        self.assertFalse(result.has_breaking_changes)

    def test_response_media_type_removed_is_breaking(self):
        base = _post_users(responses={"200": _json_response({"type": "object"})})
        candidate = copy.deepcopy(base)
        candidate["paths"]["/users"]["post"]["responses"]["200"]["content"] = {
            "application/xml": {"schema": {"type": "object"}}
        }
        kinds = _kinds(base, candidate)
        self.assertIn("response_media_type_removed", kinds)
        self.assertIn("response_media_type_added", kinds)
        self.assertTrue(_changes(base, candidate, "response_media_type_removed")[0].breaking)
        self.assertFalse(_changes(base, candidate, "response_media_type_added")[0].breaking)

    def test_type_changed_is_breaking(self):
        base = _post_users(responses={"200": _json_response({"type": "object", "properties": {"count": {"type": "integer"}}})})
        candidate = _post_users(responses={"200": _json_response({"type": "object", "properties": {"count": {"type": "string"}}})})
        result = compare_openapi_specs(base, candidate)
        self.assertEqual([(c.kind, c.target, c.breaking) for c in result.changes],
                         [("type_changed", "body[application/json].count", True)])

    def test_type_added_is_breaking_and_type_removed_is_not(self):
        untyped = _post_users(request_schema={"type": "object", "properties": {"x": {}}})
        typed = _post_users(request_schema={"type": "object", "properties": {"x": {"type": "string"}}})
        self.assertEqual([(c.kind, c.breaking) for c in compare_openapi_specs(untyped, typed).changes],
                         [("type_added", True)])
        self.assertEqual([(c.kind, c.breaking) for c in compare_openapi_specs(typed, untyped).changes],
                         [("type_removed", False)])


class TestOperationsAndPaths(unittest.TestCase):
    def test_added_path_is_not_breaking(self):
        base = _doc({"/a": {"get": {}}})
        candidate = _doc({"/a": {"get": {}}, "/b": {"get": {}}})
        result = compare_openapi_specs(base, candidate)
        self.assertEqual([(c.kind, c.path, c.breaking) for c in result.changes], [("path_added", "/b", False)])
        self.assertFalse(result.has_breaking_changes)

    def test_added_method_is_not_breaking(self):
        base = _doc({"/a": {"get": {}}})
        candidate = _doc({"/a": {"get": {}, "post": {}}})
        result = compare_openapi_specs(base, candidate)
        self.assertEqual([(c.kind, c.method, c.breaking) for c in result.changes], [("operation_added", "post", False)])
        self.assertFalse(result.has_breaking_changes)

    def test_identical_documents_have_no_changes(self):
        doc = _post_users(request_schema={"type": "object", "properties": {"a": {"type": "string"}}})
        result = compare_openapi_specs(doc, copy.deepcopy(doc))
        self.assertEqual(result, OpenApiDiffResult(changes=(), has_breaking_changes=False))


class TestResultContract(unittest.TestCase):
    def _mixed(self):
        base = _doc({
            "/z": {"get": {}},
            "/a": {"post": {"responses": {"200": {"description": "ok"}, "500": {"description": "x"}}}},
        })
        candidate = _doc({
            "/a": {"post": {"responses": {"200": {"description": "ok"}, "201": {"description": "y"}}}, "get": {}},
            "/m": {"get": {}},
        })
        return base, candidate

    def test_changes_are_sorted_by_path_then_method_then_status(self):
        base, candidate = self._mixed()
        changes = compare_openapi_specs(base, candidate).changes
        keys = [(c.path, c.method or "", c.status or "") for c in changes]
        self.assertEqual(keys, sorted(keys, key=lambda k: (k[0], k[1], k[2])))
        self.assertEqual([c.path for c in changes], ["/a", "/a", "/a", "/m", "/z"])

    def test_methods_are_reported_in_http_method_order(self):
        base = _doc({"/a": {"delete": {}, "get": {}}})
        candidate = _doc({"/a": {}})
        methods = [c.method for c in compare_openapi_specs(base, candidate).changes]
        self.assertEqual(methods, ["get", "delete"])

    def test_output_is_independent_of_input_order(self):
        base, candidate = self._mixed()
        reordered = {"paths": dict(reversed(list(base["paths"].items()))), "openapi": "3.0.3"}
        first = compare_openapi_specs(base, candidate)
        second = compare_openapi_specs(reordered, candidate)
        self.assertEqual(first, second)

    def test_gate_is_false_for_additive_only_and_true_with_any_breaking(self):
        base, candidate = self._mixed()
        self.assertTrue(compare_openapi_specs(base, candidate).has_breaking_changes)
        additive = _doc({"/a": {"get": {}}})
        self.assertFalse(compare_openapi_specs(additive, _doc({"/a": {"get": {}}, "/b": {"get": {}}})).has_breaking_changes)

    def test_change_records_are_frozen_and_serialisable(self):
        change = compare_openapi_specs(_doc({"/a": {"get": {}}}), _doc({})).changes[0]
        self.assertIsInstance(change, OpenApiChange)
        self.assertEqual(change.to_dict()["kind"], "path_removed")
        with self.assertRaises(Exception):
            change.kind = "x"

    def test_rejects_non_mapping_documents(self):
        with self.assertRaises(TypeError):
            compare_openapi_specs("{}", {})
        with self.assertRaises(TypeError):
            compare_openapi_specs({}, None)

    def test_rejects_non_local_ref(self):
        base = _post_users(request_schema={"$ref": "other.yaml#/Pet"})
        with self.assertRaises(ValueError):
            compare_openapi_specs(base, base)

    def test_rejects_malformed_paths(self):
        with self.assertRaises(ValueError):
            compare_openapi_specs({"paths": []}, {})
        with self.assertRaises(ValueError):
            compare_openapi_specs({"paths": {"/a": "x"}}, {})


if __name__ == "__main__":
    unittest.main()
