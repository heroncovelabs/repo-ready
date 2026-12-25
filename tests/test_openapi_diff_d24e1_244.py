import copy
import json
import unittest

from repo_ready.openapi_diff_d24e1_244 import (
    BREAKING_KINDS,
    CHANGE_KINDS,
    OpenApiChange,
    OpenApiDiffReport,
    compareOpenApi,
)


def _doc(paths=None, components=None):
    doc = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths or {}}
    if components is not None:
        doc["components"] = components
    return doc


def _op(parameters=None, request_schema=None, responses=None, required_body=False):
    op = {"responses": responses if responses is not None else {"200": {"description": "ok"}}}
    if parameters is not None:
        op["parameters"] = parameters
    if request_schema is not None:
        op["requestBody"] = {
            "required": required_body,
            "content": {"application/json": {"schema": request_schema}},
        }
    return op


def _resp(schema):
    return {"description": "ok", "content": {"application/json": {"schema": schema}}}


BASE = _doc(
    {
        "/users": {
            "get": _op(parameters=[{"name": "limit", "in": "query", "schema": {"type": "integer"}}]),
            "post": _op(
                request_schema={
                    "type": "object",
                    "required": ["name"],
                    "properties": {"name": {"type": "string"}},
                },
                responses={"201": _resp({"type": "object", "properties": {"id": {"type": "string"}}})},
            ),
        },
        "/users/{id}": {
            "delete": _op(responses={"204": {"description": "gone"}}),
        },
    }
)


def _kinds(report):
    return [(c.kind, c.path, c.method, c.subject) for c in report.changes]


class RemovalTests(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        after = copy.deepcopy(BASE)
        del after["paths"]["/users/{id}"]
        report = compareOpenApi(BASE, after)
        self.assertEqual(_kinds(report), [("path_removed", "/users/{id}", None, None)])
        self.assertTrue(report.changes[0].breaking)
        self.assertTrue(report.has_breaking_changes)

    def test_removed_operation_is_breaking(self):
        after = copy.deepcopy(BASE)
        del after["paths"]["/users"]["get"]
        report = compareOpenApi(BASE, after)
        self.assertEqual(_kinds(report), [("operation_removed", "/users", "get", None)])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_response_status_is_breaking(self):
        after = copy.deepcopy(BASE)
        del after["paths"]["/users"]["post"]["responses"]["201"]
        report = compareOpenApi(BASE, after)
        self.assertEqual(_kinds(report), [("response_removed", "/users", "post", "response 201")])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_response_property_is_breaking(self):
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["post"]["responses"]["201"]["content"]["application/json"]["schema"] = {
            "type": "object",
            "properties": {},
        }
        report = compareOpenApi(BASE, after)
        self.assertEqual(
            _kinds(report),
            [("response_field_removed", "/users", "post", "response 201 [application/json].id")],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_optional_request_field_is_not_breaking(self):
        base = copy.deepcopy(BASE)
        base["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"][
            "nick"] = {"type": "string"}
        after = copy.deepcopy(BASE)
        report = compareOpenApi(base, after)
        self.assertEqual(
            _kinds(report),
            [("request_field_removed", "/users", "post", "requestBody [application/json].nick")],
        )
        self.assertFalse(report.has_breaking_changes)


class ParameterTests(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True, "schema": {"type": "string"}}
        )
        report = compareOpenApi(BASE, after)
        self.assertEqual(
            _kinds(report),
            [("parameter_required_added", "/users", "get", "header:tenant")],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_optional_parameter_made_required_is_breaking(self):
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        report = compareOpenApi(BASE, after)
        self.assertEqual(_kinds(report), [("parameter_required_added", "/users", "get", "query:limit")])
        self.assertTrue(report.has_breaking_changes)

    def test_additive_optional_parameter_is_not_breaking(self):
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["get"]["parameters"].append(
            {"name": "cursor", "in": "query", "schema": {"type": "string"}}
        )
        report = compareOpenApi(BASE, after)
        self.assertEqual(_kinds(report), [("parameter_added", "/users", "get", "query:cursor")])
        self.assertFalse(report.has_breaking_changes)

    def test_required_parameter_made_optional_is_not_breaking(self):
        base = copy.deepcopy(BASE)
        base["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        report = compareOpenApi(base, BASE)
        self.assertEqual(_kinds(report), [("parameter_made_optional", "/users", "get", "query:limit")])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_parameter_is_not_breaking(self):
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["get"]["parameters"] = []
        report = compareOpenApi(BASE, after)
        self.assertEqual(_kinds(report), [("parameter_removed", "/users", "get", "query:limit")])
        self.assertFalse(report.has_breaking_changes)

    def test_path_level_parameters_are_inherited(self):
        base = _doc({"/a/{id}": {"parameters": [{"name": "id", "in": "path", "schema": {"type": "string"}}],
                                  "get": _op()}})
        report = compareOpenApi(base, base)
        self.assertEqual(report.changes, ())

    def test_parameter_enum_narrowed_is_breaking(self):
        base = copy.deepcopy(BASE)
        base["paths"]["/users"]["get"]["parameters"][0]["schema"] = {"enum": [1, 2, 3]}
        after = copy.deepcopy(base)
        after["paths"]["/users"]["get"]["parameters"][0]["schema"] = {"enum": [1, 2]}
        report = compareOpenApi(base, after)
        self.assertEqual(_kinds(report), [("enum_narrowed", "/users", "get", "query:limit")])
        self.assertTrue(report.has_breaking_changes)


class RequestBodyTests(unittest.TestCase):
    def _with_body(self, schema, required=False):
        doc = copy.deepcopy(BASE)
        doc["paths"]["/users"]["post"] = _op(
            request_schema=schema, required_body=required,
            responses={"201": _resp({"type": "object", "properties": {"id": {"type": "string"}}})})
        return doc

    def test_newly_required_request_field_is_breaking(self):
        base = self._with_body({"type": "object", "properties": {"name": {"type": "string"}}})
        after = self._with_body({"type": "object", "required": ["name"],
                                 "properties": {"name": {"type": "string"}}})
        report = compareOpenApi(base, after)
        self.assertEqual(_kinds(report), [("request_field_required_added", "/users", "post", "requestBody [application/json].name")])
        self.assertTrue(report.has_breaking_changes)

    def test_new_required_request_field_is_breaking(self):
        base = self._with_body({"type": "object", "properties": {}})
        after = self._with_body({"type": "object", "required": ["email"],
                                 "properties": {"email": {"type": "string"}}})
        report = compareOpenApi(base, after)
        self.assertEqual(_kinds(report), [("request_field_required_added", "/users", "post", "requestBody [application/json].email")])
        self.assertTrue(report.has_breaking_changes)

    def test_additive_optional_request_field_is_not_breaking(self):
        base = self._with_body({"type": "object", "properties": {"name": {"type": "string"}}})
        after = self._with_body({"type": "object", "properties": {
            "name": {"type": "string"}, "nickname": {"type": "string"}}})
        report = compareOpenApi(base, after)
        self.assertEqual(_kinds(report), [("request_field_added", "/users", "post", "requestBody [application/json].nickname")])
        self.assertFalse(report.has_breaking_changes)

    def test_request_enum_narrowed_is_breaking(self):
        base = self._with_body({"type": "object", "properties": {
            "role": {"type": "string", "enum": ["admin", "user", "guest"]}}})
        after = self._with_body({"type": "object", "properties": {
            "role": {"type": "string", "enum": ["admin", "user"]}}})
        report = compareOpenApi(base, after)
        self.assertEqual(_kinds(report), [("enum_narrowed", "/users", "post", "requestBody [application/json].role")])
        self.assertTrue(report.has_breaking_changes)

    def test_enum_widened_and_dropped_are_not_breaking(self):
        base = self._with_body({"type": "object", "properties": {
            "role": {"type": "string", "enum": ["admin"]}}})
        widened = self._with_body({"type": "object", "properties": {
            "role": {"type": "string", "enum": ["admin", "user"]}}})
        dropped = self._with_body({"type": "object", "properties": {"role": {"type": "string"}}})
        self.assertEqual(_kinds(compareOpenApi(base, widened)),
                         [("enum_widened", "/users", "post", "requestBody [application/json].role")])
        self.assertFalse(compareOpenApi(base, widened).has_breaking_changes)
        self.assertEqual(_kinds(compareOpenApi(base, dropped)),
                         [("enum_widened", "/users", "post", "requestBody [application/json].role")])
        self.assertFalse(compareOpenApi(base, dropped).has_breaking_changes)

    def test_enum_introduced_is_breaking(self):
        base = self._with_body({"type": "object", "properties": {"role": {"type": "string"}}})
        after = self._with_body({"type": "object", "properties": {
            "role": {"type": "string", "enum": ["admin"]}}})
        report = compareOpenApi(base, after)
        self.assertEqual(_kinds(report), [("enum_narrowed", "/users", "post", "requestBody [application/json].role")])

    def test_request_body_added_optional_and_required(self):
        base = copy.deepcopy(BASE)
        del base["paths"]["/users"]["post"]["requestBody"]
        after_optional = self._with_body({"type": "object"}, required=False)
        after_required = self._with_body({"type": "object"}, required=True)
        self.assertEqual(_kinds(compareOpenApi(base, after_optional)),
                         [("request_body_added", "/users", "post", "requestBody")])
        self.assertFalse(compareOpenApi(base, after_optional).has_breaking_changes)
        self.assertEqual(_kinds(compareOpenApi(base, after_required)),
                         [("request_body_required_added", "/users", "post", "requestBody")])
        self.assertTrue(compareOpenApi(base, after_required).has_breaking_changes)

    def test_request_body_became_required_is_breaking(self):
        base = self._with_body({"type": "object"}, required=False)
        after = self._with_body({"type": "object"}, required=True)
        report = compareOpenApi(base, after)
        self.assertEqual(_kinds(report), [("request_body_required_added", "/users", "post", "requestBody")])

    def test_request_body_removed_is_not_breaking(self):
        base = self._with_body({"type": "object"})
        after = copy.deepcopy(base)
        del after["paths"]["/users"]["post"]["requestBody"]
        report = compareOpenApi(base, after)
        self.assertEqual(_kinds(report), [("request_body_removed", "/users", "post", "requestBody")])
        self.assertFalse(report.has_breaking_changes)


class NestedSchemaTests(unittest.TestCase):
    def test_nested_request_field_required_is_breaking(self):
        base = _doc({"/o": {"post": _op(request_schema={
            "type": "object",
            "properties": {"address": {"type": "object", "properties": {"zip": {"type": "string"}}}},
        }, responses={"200": {"description": "ok"}})}})
        after = copy.deepcopy(base)
        after["paths"]["/o"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"][
            "address"]["required"] = ["zip"]
        report = compareOpenApi(base, after)
        self.assertEqual(_kinds(report), [("request_field_required_added", "/o", "post", "requestBody [application/json].address.zip")])
        self.assertTrue(report.has_breaking_changes)

    def test_nested_response_field_removed_through_ref_and_items(self):
        components = {"schemas": {
            "Item": {"type": "object", "properties": {"sku": {"type": "string"}, "qty": {"type": "integer"}}}
        }}
        base = _doc(
            {"/items": {"get": _op(responses={"200": _resp({
                "type": "array", "items": {"$ref": "#/components/schemas/Item"}})})}},
            components,
        )
        after = copy.deepcopy(base)
        after["components"]["schemas"]["Item"]["properties"].pop("qty")
        report = compareOpenApi(base, after)
        self.assertEqual(
            _kinds(report),
            [("response_field_removed", "/items", "get", "response 200 [application/json][].qty")],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_nested_response_field_added_is_not_breaking(self):
        base = _doc({"/o": {"get": _op(responses={"200": _resp({
            "type": "object", "properties": {"inner": {"type": "object", "properties": {}}}})})}})
        after = copy.deepcopy(base)
        after["paths"]["/o"]["get"]["responses"]["200"]["content"]["application/json"]["schema"][
            "properties"]["inner"]["properties"]["extra"] = {"type": "string"}
        report = compareOpenApi(base, after)
        self.assertEqual(_kinds(report), [("response_field_added", "/o", "get",
                                            "response 200 [application/json].inner.extra")])
        self.assertFalse(report.has_breaking_changes)

    def test_recursive_schema_terminates(self):
        components = {"schemas": {"Node": {"type": "object", "properties": {
            "child": {"$ref": "#/components/schemas/Node"}, "value": {"type": "string"}}}}}
        base = _doc({"/n": {"get": _op(responses={"200": _resp({"$ref": "#/components/schemas/Node"})})}},
                    components)
        after = copy.deepcopy(base)
        after["components"]["schemas"]["Node"]["properties"].pop("value")
        report = compareOpenApi(base, after)
        self.assertEqual(len(report.changes), 1)
        self.assertEqual(report.changes[0].kind, "response_field_removed")


class OperationAndResponseAdditionTests(unittest.TestCase):
    def test_added_path_method_and_status_are_not_breaking(self):
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["put"] = _op()
        after["paths"]["/users"]["post"]["responses"]["202"] = {"description": "queued"}
        after["paths"]["/new"] = {"get": _op()}
        report = compareOpenApi(BASE, after)
        self.assertEqual(
            _kinds(report),
            [
                ("path_added", "/new", None, None),
                ("operation_added", "/users", "put", None),
                ("response_added", "/users", "post", "response 202"),
            ],
        )
        self.assertFalse(report.has_breaking_changes)


class ReportTests(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        report = compareOpenApi(BASE, copy.deepcopy(BASE))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)
        self.assertIsInstance(report, OpenApiDiffReport)

    def test_changes_are_sorted_and_deterministic(self):
        after = copy.deepcopy(BASE)
        del after["paths"]["/users/{id}"]
        del after["paths"]["/users"]["get"]
        after["paths"]["/users"]["post"]["responses"].pop("201")
        first = compareOpenApi(BASE, after)
        second = compareOpenApi(json.dumps(BASE), json.dumps(after))
        self.assertEqual(first, second)
        self.assertEqual(first.changes, tuple(sorted(first.changes, key=lambda c: (
            c.path, ["get", "put", "post", "delete", "options", "head", "patch", "trace"].index(c.method)
            if c.method else -1, c.subject or "", CHANGE_KINDS.index(c.kind), c.message))))
        self.assertEqual([c.path for c in first.changes], ["/users", "/users", "/users/{id}"])

    def test_to_dict_is_serialisable(self):
        after = copy.deepcopy(BASE)
        del after["paths"]["/users/{id}"]
        data = compareOpenApi(BASE, after).to_dict()
        self.assertTrue(data["has_breaking_changes"])
        self.assertEqual(data["changes"][0]["kind"], "path_removed")
        json.dumps(data)

    def test_breaking_kinds_are_known(self):
        self.assertTrue(BREAKING_KINDS <= set(CHANGE_KINDS))
        self.assertIsInstance(OpenApiChange("path_added", "/x", None, None, False, "m"), OpenApiChange)

    def test_accepts_json_text(self):
        after = copy.deepcopy(BASE)
        del after["paths"]["/users/{id}"]
        report = compareOpenApi(json.dumps(BASE), json.dumps(after))
        self.assertTrue(report.has_breaking_changes)


class ErrorTests(unittest.TestCase):
    def test_non_object_document_raises_type_error(self):
        with self.assertRaises(TypeError):
            compareOpenApi([], BASE)
        with self.assertRaises(TypeError):
            compareOpenApi(BASE, 3)

    def test_invalid_json_raises_value_error(self):
        with self.assertRaises(ValueError):
            compareOpenApi("{not json", BASE)

    def test_malformed_paths_raise_value_error(self):
        paths_not_object = _doc()
        paths_not_object["paths"] = []
        with self.assertRaises(ValueError):
            compareOpenApi(paths_not_object, BASE)
        with self.assertRaises(ValueError):
            compareOpenApi(_doc({"/x": "nope"}), BASE)

    def test_malformed_parameter_raises_value_error(self):
        bad = _doc({"/x": {"get": _op(parameters=[{"in": "query"}])}})
        with self.assertRaises(ValueError):
            compareOpenApi(bad, BASE)

    def test_non_local_ref_raises_value_error(self):
        bad = _doc({"/x": {"get": _op(responses={"200": {"$ref": "http://example.com/r.json"}})}})
        with self.assertRaises(ValueError):
            compareOpenApi(bad, BASE)

    def test_unresolved_ref_raises_value_error(self):
        bad = _doc({"/x": {"get": _op(responses={"200": {"$ref": "#/components/responses/Missing"}})}},
                   components={})
        with self.assertRaises(ValueError):
            compareOpenApi(bad, BASE)

    def test_circular_ref_raises_value_error(self):
        bad = _doc({"/x": {"get": _op(responses={"200": {"$ref": "#/a"}})}},
                   components={})
        bad["a"] = {"$ref": "#/a"}
        with self.assertRaises(ValueError):
            compareOpenApi(bad, BASE)

    def test_non_array_enum_raises_value_error(self):
        base = _doc({"/x": {"get": _op(parameters=[
            {"name": "q", "in": "query", "schema": {"enum": "a"}}])}})
        with self.assertRaises(ValueError):
            compareOpenApi(base, base)


if __name__ == "__main__":
    unittest.main()
