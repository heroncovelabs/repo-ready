import copy
import json
import unittest

from repo_ready.openapi_diff_d27o10c_064 import (
    BREAKING_KINDS,
    NON_BREAKING_KINDS,
    ChangeRecord,
    OpenApiDiffReport,
    compare_openapi,
)

JSON_BODY = "application/json"


def _doc(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _get(parameters=None, responses=None, **op):
    operation = {"responses": responses if responses is not None else {"200": {"description": "ok"}}}
    if parameters is not None:
        operation["parameters"] = parameters
    operation.update(op)
    return {"get": operation}


def _body_op(schema, required=None, method="post"):
    body = {"content": {JSON_BODY: {"schema": schema}}}
    if required is not None:
        body["required"] = required
    return {method: {"requestBody": body, "responses": {"201": {"description": "created"}}}}


def _response_op(schema, status="200"):
    return {
        "get": {
            "responses": {
                status: {"description": "ok", "content": {JSON_BODY: {"schema": schema}}}
            }
        }
    }


def _kinds(report):
    return [(change.kind, change.breaking) for change in report.changes]


def _only(report, kind):
    matches = [change for change in report.changes if change.kind == kind]
    assert len(matches) == 1, [change.kind for change in report.changes]
    return matches[0]


class TestPathsAndOperations(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        base = _doc({"/a": _get(), "/b": _get()})
        cand = _doc({"/a": _get()})
        report = compare_openapi(base, cand)
        self.assertTrue(report.has_breaking_changes)
        change = _only(report, "path_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.path, "/b")

    def test_added_path_is_non_breaking(self):
        base = _doc({"/a": _get()})
        cand = _doc({"/a": _get(), "/b": _get()})
        report = compare_openapi(base, cand)
        self.assertFalse(report.has_breaking_changes)
        change = _only(report, "path_added")
        self.assertFalse(change.breaking)
        self.assertEqual(change.path, "/b")

    def test_removed_method_is_breaking(self):
        base = _doc({"/a": {**_get(), **_body_op({"type": "object"}, method="put")}})
        cand = _doc({"/a": _get()})
        report = compare_openapi(base, cand)
        change = _only(report, "operation_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.method, "put")

    def test_added_method_is_non_breaking(self):
        base = _doc({"/a": _get()})
        cand = _doc({"/a": {**_get(), **_body_op({"type": "object"}, method="put")}})
        report = compare_openapi(base, cand)
        self.assertFalse(report.has_breaking_changes)
        change = _only(report, "operation_added")
        self.assertFalse(change.breaking)
        self.assertEqual(change.method, "put")

    def test_added_response_status_is_non_breaking(self):
        base = _doc({"/a": _get(responses={"200": {"description": "ok"}})})
        cand = _doc({"/a": _get(responses={"200": {"description": "ok"}, "404": {"description": "no"}})})
        report = compare_openapi(base, cand)
        self.assertFalse(report.has_breaking_changes)
        change = _only(report, "response_added")
        self.assertFalse(change.breaking)
        self.assertEqual(change.subject, "response 404")

    def test_removed_response_status_is_breaking(self):
        base = _doc({"/a": _get(responses={"200": {"description": "ok"}, "404": {"description": "no"}})})
        cand = _doc({"/a": _get(responses={"200": {"description": "ok"}})})
        report = compare_openapi(base, cand)
        self.assertTrue(report.has_breaking_changes)
        change = _only(report, "response_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.subject, "response 404")

    def test_identical_documents_have_no_changes(self):
        doc = _doc({"/a": _get(parameters=[{"name": "q", "in": "query", "schema": {"type": "string"}}])})
        report = compare_openapi(doc, copy.deepcopy(doc))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)


class TestParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        base = _doc({"/a": _get(parameters=[])})
        cand = _doc({"/a": _get(parameters=[{"name": "key", "in": "query", "required": True, "schema": {"type": "string"}}])})
        report = compare_openapi(base, cand)
        self.assertTrue(report.has_breaking_changes)
        change = _only(report, "required_parameter_added")
        self.assertTrue(change.breaking)
        self.assertEqual(change.subject, "parameter query key")

    def test_optional_parameter_made_required_is_breaking(self):
        base = _doc({"/a": _get(parameters=[{"name": "q", "in": "query", "schema": {"type": "string"}}])})
        cand = _doc({"/a": _get(parameters=[{"name": "q", "in": "query", "required": True, "schema": {"type": "string"}}])})
        report = compare_openapi(base, cand)
        change = _only(report, "required_parameter_added")
        self.assertTrue(change.breaking)
        self.assertEqual(change.message, "parameter query q became required")

    def test_parameter_made_optional_is_non_breaking(self):
        base = _doc({"/a": _get(parameters=[{"name": "q", "in": "query", "required": True, "schema": {"type": "string"}}])})
        cand = _doc({"/a": _get(parameters=[{"name": "q", "in": "query", "schema": {"type": "string"}}])})
        report = compare_openapi(base, cand)
        self.assertFalse(report.has_breaking_changes)
        change = _only(report, "parameter_optional")
        self.assertFalse(change.breaking)

    def test_added_optional_parameter_is_non_breaking(self):
        base = _doc({"/a": _get(parameters=[])})
        cand = _doc({"/a": _get(parameters=[{"name": "q", "in": "query", "schema": {"type": "string"}}])})
        report = compare_openapi(base, cand)
        self.assertFalse(report.has_breaking_changes)
        self.assertFalse(_only(report, "parameter_added").breaking)

    def test_removed_parameter_is_non_breaking(self):
        base = _doc({"/a": _get(parameters=[{"name": "q", "in": "query", "schema": {"type": "string"}}])})
        cand = _doc({"/a": _get(parameters=[])})
        report = compare_openapi(base, cand)
        self.assertFalse(report.has_breaking_changes)
        self.assertFalse(_only(report, "parameter_removed").breaking)

    def test_path_parameter_is_always_required(self):
        base = _doc({"/a/{id}": _get(parameters=[{"name": "id", "in": "path", "schema": {"type": "string"}}])})
        cand = _doc({"/a/{id}": _get(parameters=[{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}])})
        self.assertEqual(compare_openapi(base, cand).changes, ())

    def test_path_level_parameter_applies_to_operations(self):
        shared = {"name": "tenant", "in": "header", "schema": {"type": "string"}}
        base = _doc({"/a": {"parameters": [shared], **_get()}})
        cand = _doc({"/a": {"parameters": [{**shared, "required": True}], **_get()}})
        report = compare_openapi(base, cand)
        self.assertEqual(_only(report, "required_parameter_added").subject, "parameter header tenant")

    def test_operation_parameter_overrides_path_level(self):
        path_level = {"name": "q", "in": "query", "required": True, "schema": {"type": "string"}}
        override = {"name": "q", "in": "query", "schema": {"type": "string"}}
        base = _doc({"/a": {"parameters": [path_level], **_get(parameters=[override])}})
        cand = _doc({"/a": {"parameters": [path_level], **_get(parameters=[override])}})
        self.assertEqual(compare_openapi(base, cand).changes, ())

    def test_parameter_enum_added_where_none_is_breaking(self):
        base = _doc({"/a": _get(parameters=[{"name": "sort", "in": "query", "schema": {"type": "string"}}])})
        cand = _doc({"/a": _get(parameters=[{"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc", "desc"]}}])})
        report = compare_openapi(base, cand)
        self.assertTrue(report.has_breaking_changes)
        change = _only(report, "enum_narrowed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.subject, "parameter query sort")

    def test_parameter_enum_value_removed_is_breaking(self):
        base = _doc({"/a": _get(parameters=[{"name": "sort", "in": "query", "schema": {"enum": ["asc", "desc"]}}])})
        cand = _doc({"/a": _get(parameters=[{"name": "sort", "in": "query", "schema": {"enum": ["asc"]}}])})
        report = compare_openapi(base, cand)
        self.assertTrue(_only(report, "enum_narrowed").breaking)

    def test_parameter_type_change_is_breaking(self):
        base = _doc({"/a": _get(parameters=[{"name": "n", "in": "query", "schema": {"type": "integer"}}])})
        cand = _doc({"/a": _get(parameters=[{"name": "n", "in": "query", "schema": {"type": "string"}}])})
        change = _only(compare_openapi(base, cand), "type_changed")
        self.assertTrue(change.breaking)


class TestRequestBody(unittest.TestCase):
    def test_request_body_made_required_is_breaking(self):
        schema = {"type": "object", "properties": {"name": {"type": "string"}}}
        base = _doc({"/a": _body_op(schema, required=False)})
        cand = _doc({"/a": _body_op(schema, required=True)})
        report = compare_openapi(base, cand)
        self.assertTrue(report.has_breaking_changes)
        change = _only(report, "request_body_required")
        self.assertTrue(change.breaking)
        self.assertEqual(change.subject, "request body")

    def test_new_required_request_body_is_breaking(self):
        base = _doc({"/a": {"post": {"responses": {"201": {"description": "ok"}}}}})
        cand = _doc({"/a": _body_op({"type": "object"}, required=True)})
        report = compare_openapi(base, cand)
        self.assertTrue(_only(report, "request_body_required").breaking)

    def test_request_body_made_optional_is_non_breaking(self):
        schema = {"type": "object"}
        base = _doc({"/a": _body_op(schema, required=True)})
        cand = _doc({"/a": _body_op(schema, required=False)})
        report = compare_openapi(base, cand)
        self.assertFalse(report.has_breaking_changes)
        self.assertFalse(_only(report, "request_body_optional").breaking)

    def test_added_optional_request_body_is_non_breaking(self):
        base = _doc({"/a": {"post": {"responses": {"201": {"description": "ok"}}}}})
        cand = _doc({"/a": _body_op({"type": "object"})})
        report = compare_openapi(base, cand)
        self.assertFalse(report.has_breaking_changes)
        self.assertFalse(_only(report, "request_body_added").breaking)

    def test_removed_request_body_is_non_breaking(self):
        base = _doc({"/a": _body_op({"type": "object"})})
        cand = _doc({"/a": {"post": {"responses": {"201": {"description": "ok"}}}}})
        report = compare_openapi(base, cand)
        self.assertFalse(report.has_breaking_changes)
        self.assertFalse(_only(report, "request_body_removed").breaking)


class TestRequestSchemaFields(unittest.TestCase):
    def test_new_required_request_field_is_breaking(self):
        base = _doc({"/a": _body_op({"type": "object", "properties": {"name": {"type": "string"}}})})
        cand = _doc({"/a": _body_op({
            "type": "object",
            "properties": {"name": {"type": "string"}, "email": {"type": "string"}},
            "required": ["email"],
        })})
        report = compare_openapi(base, cand)
        self.assertTrue(report.has_breaking_changes)
        change = _only(report, "required_field_added")
        self.assertTrue(change.breaking)
        self.assertEqual(change.subject, "request body field email")

    def test_optional_request_field_made_required_is_breaking(self):
        base = _doc({"/a": _body_op({"type": "object", "properties": {"name": {"type": "string"}}})})
        cand = _doc({"/a": _body_op({
            "type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"],
        })})
        change = _only(compare_openapi(base, cand), "required_field_added")
        self.assertTrue(change.breaking)
        self.assertEqual(change.message, "request body field name became required")

    def test_additive_optional_request_field_is_non_breaking(self):
        base = _doc({"/a": _body_op({"type": "object", "properties": {"name": {"type": "string"}}})})
        cand = _doc({"/a": _body_op({
            "type": "object",
            "properties": {"name": {"type": "string"}, "nickname": {"type": "string"}},
        })})
        report = compare_openapi(base, cand)
        self.assertFalse(report.has_breaking_changes)
        change = _only(report, "field_added")
        self.assertFalse(change.breaking)
        self.assertEqual(change.subject, "request body field nickname")

    def test_request_field_made_optional_is_non_breaking(self):
        base = _doc({"/a": _body_op({
            "type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"],
        })})
        cand = _doc({"/a": _body_op({"type": "object", "properties": {"name": {"type": "string"}}})})
        report = compare_openapi(base, cand)
        self.assertFalse(report.has_breaking_changes)
        self.assertFalse(_only(report, "field_optional").breaking)

    def test_removed_request_field_is_non_breaking(self):
        base = _doc({"/a": _body_op({
            "type": "object", "properties": {"name": {"type": "string"}, "old": {"type": "string"}},
        })})
        cand = _doc({"/a": _body_op({"type": "object", "properties": {"name": {"type": "string"}}})})
        report = compare_openapi(base, cand)
        self.assertFalse(report.has_breaking_changes)
        self.assertFalse(_only(report, "field_removed").breaking)

    def test_request_field_enum_added_where_none_is_breaking(self):
        base = _doc({"/a": _body_op({"type": "object", "properties": {"color": {"type": "string"}}})})
        cand = _doc({"/a": _body_op({
            "type": "object", "properties": {"color": {"type": "string", "enum": ["red", "blue"]}},
        })})
        report = compare_openapi(base, cand)
        self.assertTrue(report.has_breaking_changes)
        change = _only(report, "enum_narrowed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.subject, "request body field color")

    def test_request_field_enum_value_removed_is_breaking(self):
        base = _doc({"/a": _body_op({
            "type": "object", "properties": {"color": {"type": "string", "enum": ["red", "blue"]}},
        })})
        cand = _doc({"/a": _body_op({
            "type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}},
        })})
        change = _only(compare_openapi(base, cand), "enum_narrowed")
        self.assertTrue(change.breaking)
        self.assertIn('"blue"', change.message)

    def test_request_field_enum_value_gained_is_non_breaking(self):
        base = _doc({"/a": _body_op({
            "type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}},
        })})
        cand = _doc({"/a": _body_op({
            "type": "object", "properties": {"color": {"type": "string", "enum": ["red", "blue"]}},
        })})
        report = compare_openapi(base, cand)
        self.assertFalse(report.has_breaking_changes)
        self.assertFalse(_only(report, "enum_widened").breaking)

    def test_request_field_enum_removed_altogether_is_non_breaking(self):
        base = _doc({"/a": _body_op({
            "type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}},
        })})
        cand = _doc({"/a": _body_op({"type": "object", "properties": {"color": {"type": "string"}}})})
        report = compare_openapi(base, cand)
        self.assertFalse(report.has_breaking_changes)
        self.assertFalse(_only(report, "enum_widened").breaking)

    def test_request_field_type_change_is_breaking(self):
        base = _doc({"/a": _body_op({"type": "object", "properties": {"age": {"type": "integer"}}})})
        cand = _doc({"/a": _body_op({"type": "object", "properties": {"age": {"type": "string"}}})})
        change = _only(compare_openapi(base, cand), "type_changed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.subject, "request body field age")


class TestResponses(unittest.TestCase):
    def test_removed_response_property_is_breaking(self):
        base = _doc({"/a": _response_op({"type": "object", "properties": {"id": {"type": "string"}, "name": {"type": "string"}}})})
        cand = _doc({"/a": _response_op({"type": "object", "properties": {"id": {"type": "string"}}})})
        report = compare_openapi(base, cand)
        self.assertTrue(report.has_breaking_changes)
        change = _only(report, "response_property_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.subject, "response 200 field name")

    def test_added_response_property_is_non_breaking(self):
        base = _doc({"/a": _response_op({"type": "object", "properties": {"id": {"type": "string"}}})})
        cand = _doc({"/a": _response_op({"type": "object", "properties": {"id": {"type": "string"}, "name": {"type": "string"}}})})
        report = compare_openapi(base, cand)
        self.assertFalse(report.has_breaking_changes)
        self.assertFalse(_only(report, "response_property_added").breaking)

    def test_response_property_made_optional_is_breaking(self):
        base = _doc({"/a": _response_op({
            "type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"],
        })})
        cand = _doc({"/a": _response_op({"type": "object", "properties": {"id": {"type": "string"}}})})
        change = _only(compare_openapi(base, cand), "response_property_optional")
        self.assertTrue(change.breaking)

    def test_response_property_made_required_is_non_breaking(self):
        base = _doc({"/a": _response_op({"type": "object", "properties": {"id": {"type": "string"}}})})
        cand = _doc({"/a": _response_op({
            "type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"],
        })})
        report = compare_openapi(base, cand)
        self.assertFalse(report.has_breaking_changes)
        self.assertFalse(_only(report, "response_property_required").breaking)

    def test_response_enum_value_removed_is_breaking(self):
        base = _doc({"/a": _response_op({"type": "string", "enum": ["open", "closed", "archived"]})})
        cand = _doc({"/a": _response_op({"type": "string", "enum": ["open", "closed"]})})
        change = _only(compare_openapi(base, cand), "enum_narrowed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.subject, "response 200")

    def test_response_enum_added_where_none_is_breaking(self):
        base = _doc({"/a": _response_op({"type": "object", "properties": {"state": {"type": "string"}}})})
        cand = _doc({"/a": _response_op({
            "type": "object", "properties": {"state": {"type": "string", "enum": ["open"]}},
        })})
        change = _only(compare_openapi(base, cand), "enum_narrowed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.subject, "response 200 field state")

    def test_response_enum_value_gained_is_non_breaking(self):
        base = _doc({"/a": _response_op({"type": "string", "enum": ["open"]})})
        cand = _doc({"/a": _response_op({"type": "string", "enum": ["open", "closed"]})})
        report = compare_openapi(base, cand)
        self.assertFalse(report.has_breaking_changes)
        self.assertFalse(_only(report, "enum_widened").breaking)

    def test_response_type_change_is_breaking(self):
        base = _doc({"/a": _response_op({"type": "object", "properties": {"n": {"type": "integer"}}})})
        cand = _doc({"/a": _response_op({"type": "object", "properties": {"n": {"type": "number"}}})})
        self.assertTrue(_only(compare_openapi(base, cand), "type_changed").breaking)


class TestNestedSchemas(unittest.TestCase):
    def test_new_required_field_in_nested_object_is_breaking(self):
        base = _doc({"/a": _body_op({
            "type": "object",
            "properties": {"address": {"type": "object", "properties": {"city": {"type": "string"}}}},
        })})
        cand = _doc({"/a": _body_op({
            "type": "object",
            "properties": {"address": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
                "required": ["zip"],
            }},
        })})
        change = _only(compare_openapi(base, cand), "required_field_added")
        self.assertTrue(change.breaking)
        self.assertEqual(change.subject, "request body field address.zip")

    def test_removed_property_in_nested_response_is_breaking(self):
        base = _doc({"/a": _response_op({
            "type": "object",
            "properties": {"user": {"type": "object", "properties": {"id": {"type": "string"}, "email": {"type": "string"}}}},
        })})
        cand = _doc({"/a": _response_op({
            "type": "object",
            "properties": {"user": {"type": "object", "properties": {"id": {"type": "string"}}}},
        })})
        change = _only(compare_openapi(base, cand), "response_property_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.subject, "response 200 field user.email")

    def test_nested_enum_change_in_array_items_is_breaking(self):
        base = _doc({"/a": _body_op({
            "type": "object",
            "properties": {"tags": {"type": "array", "items": {"type": "string", "enum": ["a", "b"]}}},
        })})
        cand = _doc({"/a": _body_op({
            "type": "object",
            "properties": {"tags": {"type": "array", "items": {"type": "string", "enum": ["a"]}}},
        })})
        change = _only(compare_openapi(base, cand), "enum_narrowed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.subject, "request body field tags[]")

    def test_ref_to_component_schema_is_resolved(self):
        def doc(required):
            schema = {"type": "object", "properties": {"name": {"type": "string"}}}
            if required:
                schema["required"] = ["name"]
            components = {"schemas": {"Pet": schema}}
            body = {"$ref": "#/components/schemas/Pet"}
            return _doc({"/a": _body_op(body)}, components=components)

        report = compare_openapi(doc(False), doc(True))
        self.assertTrue(_only(report, "required_field_added").breaking)

    def test_recursive_schema_terminates(self):
        def doc(extra):
            node = {"type": "object", "properties": {"value": {"type": "string"}}}
            node["properties"]["child"] = {"$ref": "#/components/schemas/Node"}
            if extra:
                node["properties"]["extra"] = {"type": "string"}
            return _doc({"/a": _response_op({"$ref": "#/components/schemas/Node"})},
                        components={"schemas": {"Node": node}})

        report = compare_openapi(doc(False), doc(True))
        self.assertEqual(_kinds(report), [("response_property_added", False)])


class TestReportContract(unittest.TestCase):
    def test_changes_are_sorted_deterministically(self):
        base = _doc({
            "/z": _get(),
            "/a": {**_get(), **_body_op({"type": "object", "properties": {"x": {"type": "string"}}}, method="put")},
        })
        cand = _doc({
            "/b": _get(),
            "/a": {**_get(), **_body_op({"type": "object", "properties": {"y": {"type": "string"}}}, method="put")},
        })
        report = compare_openapi(base, cand)
        keys = [(change.path, change.method or "", change.subject, change.kind) for change in report.changes]
        self.assertEqual(keys, sorted(keys, key=lambda item: (item[0], item[1], item[2], item[3])))
        self.assertEqual([change.path for change in report.changes], ["/a", "/a", "/b", "/z"])
        again = compare_openapi(base, cand)
        self.assertEqual(report.changes, again.changes)

    def test_has_breaking_changes_is_false_for_additive_only(self):
        base = _doc({"/a": _get()})
        cand = _doc({"/a": _get(parameters=[{"name": "q", "in": "query", "schema": {"type": "string"}}]), "/b": _get()})
        report = compare_openapi(base, cand)
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertIs(report.has_breaking_changes, False)
        self.assertEqual(len(report.non_breaking_changes), len(report.changes))

    def test_has_breaking_changes_is_true_when_any_breaking(self):
        base = _doc({"/a": _get(), "/b": _get()})
        cand = _doc({"/a": _get()})
        report = compare_openapi(base, cand)
        self.assertIs(report.has_breaking_changes, True)
        self.assertEqual(report.breaking_changes, report.changes)

    def test_accepts_json_text(self):
        base = json.dumps(_doc({"/a": _get(), "/b": _get()}))
        cand = json.dumps(_doc({"/a": _get()}))
        report = compare_openapi(base, cand)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(report.changes[0].path, "/b")

    def test_rejects_non_object_documents(self):
        with self.assertRaises(ValueError):
            compare_openapi([], _doc({}))
        with self.assertRaises(ValueError):
            compare_openapi("not json", _doc({}))
        with self.assertRaises(ValueError):
            compare_openapi(_doc({}), {"paths": []})

    def test_to_dict_is_json_serialisable(self):
        base = _doc({"/a": _get(), "/b": _get()})
        cand = _doc({"/a": _get()})
        payload = compare_openapi(base, cand).to_dict()
        json.dumps(payload)
        self.assertTrue(payload["has_breaking_changes"])
        self.assertIsInstance(payload["changes"][0], dict)
        self.assertIsInstance(compare_openapi(base, cand).changes[0], ChangeRecord)

    def test_every_kind_is_classified_once(self):
        self.assertEqual(BREAKING_KINDS & NON_BREAKING_KINDS, frozenset())


if __name__ == "__main__":
    unittest.main()
