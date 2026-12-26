import copy
import unittest

from repo_ready.openapi_diff_d26o7a_126 import (
    ChangeRecord,
    OpenApiDiffReport,
    compare_openapi,
)


def _doc(paths, **components):
    doc = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths}
    if components:
        doc["components"] = components
    return doc


def _op(parameters=None, body=None, responses=None):
    operation = {"responses": responses if responses is not None else {"200": {"description": "ok"}}}
    if parameters is not None:
        operation["parameters"] = parameters
    if body is not None:
        operation["requestBody"] = body
    return operation


def _json_body(schema, required=None):
    body = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        body["required"] = required
    return body


def _json_response(schema):
    return {"description": "ok", "content": {"application/json": {"schema": schema}}}


def _kinds(report, breaking=None):
    return [
        change.kind
        for change in report.changes
        if breaking is None or change.breaking is breaking
    ]


def _only(report):
    """Return the single change; fail with the full list if there is not exactly one."""
    if len(report.changes) != 1:
        raise AssertionError(f"expected one change, got {report.changes}")
    return report.changes[0]


class PathsAndOperationsTests(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        base = _doc({"/users": {"get": _op()}, "/items": {"get": _op()}})
        cand = _doc({"/users": {"get": _op()}})
        report = compare_openapi(base, cand)
        change = _only(report)
        self.assertEqual(change.kind, "path_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.path, "/items")
        self.assertTrue(report.has_breaking_changes)

    def test_added_path_is_non_breaking(self):
        base = _doc({"/users": {"get": _op()}})
        cand = _doc({"/users": {"get": _op()}, "/items": {"get": _op()}})
        report = compare_openapi(base, cand)
        change = _only(report)
        self.assertEqual(change.kind, "path_added")
        self.assertFalse(change.breaking)
        self.assertFalse(report.has_breaking_changes)

    def test_removed_method_is_breaking(self):
        base = _doc({"/users": {"get": _op(), "delete": _op()}})
        cand = _doc({"/users": {"get": _op()}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "operation_removed")
        self.assertEqual(change.method, "delete")
        self.assertTrue(change.breaking)

    def test_added_method_is_non_breaking(self):
        base = _doc({"/users": {"get": _op()}})
        cand = _doc({"/users": {"get": _op(), "post": _op()}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "operation_added")
        self.assertEqual(change.method, "post")
        self.assertFalse(change.breaking)

    def test_removed_response_status_is_breaking(self):
        base = _doc({"/u": {"get": _op(responses={"200": {"description": "ok"},
                                                    "404": {"description": "no"}})}})
        cand = _doc({"/u": {"get": _op(responses={"200": {"description": "ok"}})}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "response_removed")
        self.assertEqual(change.status, "404")
        self.assertTrue(change.breaking)

    def test_added_response_status_is_non_breaking(self):
        base = _doc({"/u": {"get": _op(responses={"200": {"description": "ok"}})}})
        cand = _doc({"/u": {"get": _op(responses={"200": {"description": "ok"},
                                                    "404": {"description": "no"}})}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "response_added")
        self.assertEqual(change.status, "404")
        self.assertFalse(change.breaking)

    def test_identical_documents_have_no_changes(self):
        doc = _doc({"/u": {"get": _op(parameters=[{"name": "q", "in": "query"}])}})
        report = compare_openapi(doc, copy.deepcopy(doc))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)


class ParameterTests(unittest.TestCase):
    def _with_param(self, parameter):
        return _doc({"/u": {"get": _op(parameters=[parameter] if parameter else [])}})

    def test_new_required_parameter_is_breaking(self):
        base = self._with_param(None)
        cand = self._with_param({"name": "page", "in": "query", "required": True,
                                 "schema": {"type": "integer"}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "parameter_added_required")
        self.assertEqual(change.parameter, "query:page")
        self.assertTrue(change.breaking)

    def test_new_optional_parameter_is_non_breaking(self):
        base = self._with_param(None)
        cand = self._with_param({"name": "page", "in": "query", "schema": {"type": "integer"}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "parameter_added")
        self.assertFalse(change.breaking)

    def test_optional_parameter_made_required_is_breaking(self):
        base = self._with_param({"name": "q", "in": "query", "schema": {"type": "string"}})
        cand = self._with_param({"name": "q", "in": "query", "required": True,
                                 "schema": {"type": "string"}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "parameter_made_required")
        self.assertTrue(change.breaking)

    def test_required_parameter_made_optional_is_non_breaking(self):
        base = self._with_param({"name": "q", "in": "query", "required": True,
                                 "schema": {"type": "string"}})
        cand = self._with_param({"name": "q", "in": "query", "schema": {"type": "string"}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "parameter_made_optional")
        self.assertFalse(change.breaking)

    def test_removed_parameter_is_non_breaking(self):
        base = self._with_param({"name": "q", "in": "query", "schema": {"type": "string"}})
        cand = self._with_param(None)
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "parameter_removed")
        self.assertFalse(change.breaking)

    def test_path_parameter_is_always_required(self):
        base = _doc({"/u/{id}": {"get": _op(parameters=[
            {"name": "id", "in": "path", "schema": {"type": "string"}}])}})
        cand = _doc({"/u/{id}": {"get": _op(parameters=[
            {"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}])}})
        self.assertEqual(compare_openapi(base, cand).changes, ())

    def test_path_level_parameter_is_inherited_by_operations(self):
        shared = {"name": "tenant", "in": "header", "required": True, "schema": {"type": "string"}}
        base = _doc({"/u": {"parameters": [shared], "get": _op()}})
        cand = _doc({"/u": {"parameters": [shared], "get": _op(),
                            "post": _op()}})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), ["operation_added"])

    def test_operation_parameter_overrides_path_level_by_name_and_location(self):
        base = _doc({"/u": {"parameters": [{"name": "q", "in": "query", "schema": {}}],
                            "get": _op(parameters=[{"name": "q", "in": "query",
                                                    "required": True, "schema": {}}])}})
        cand = _doc({"/u": {"parameters": [{"name": "q", "in": "query", "schema": {}}],
                            "get": _op(parameters=[{"name": "q", "in": "query",
                                                    "required": True, "schema": {}}])}})
        self.assertEqual(compare_openapi(base, cand).changes, ())

    def test_parameter_enum_added_where_none_is_breaking(self):
        base = self._with_param({"name": "sort", "in": "query", "schema": {"type": "string"}})
        cand = self._with_param({"name": "sort", "in": "query",
                                 "schema": {"type": "string", "enum": ["asc", "desc"]}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "enum_added")
        self.assertTrue(change.breaking)

    def test_parameter_type_change_is_breaking(self):
        base = self._with_param({"name": "n", "in": "query", "schema": {"type": "integer"}})
        cand = self._with_param({"name": "n", "in": "query", "schema": {"type": "string"}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "type_changed")
        self.assertTrue(change.breaking)

    def test_parameter_with_ref_is_resolved_from_components(self):
        base = _doc({"/u": {"get": _op(parameters=[{"$ref": "#/components/parameters/Limit"}])}},
                    parameters={"Limit": {"name": "limit", "in": "query",
                                          "schema": {"type": "integer"}}})
        cand = _doc({"/u": {"get": _op(parameters=[{"$ref": "#/components/parameters/Limit"}])}},
                    parameters={"Limit": {"name": "limit", "in": "query", "required": True,
                                          "schema": {"type": "integer"}}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "parameter_made_required")


class RequestBodyTests(unittest.TestCase):
    def _body(self, body):
        return _doc({"/u": {"post": _op(body=body)}})

    def test_request_body_made_required_is_breaking(self):
        base = self._body(_json_body({"type": "object"}))
        cand = self._body(_json_body({"type": "object"}, required=True))
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_body_made_required")
        self.assertTrue(change.breaking)

    def test_request_body_made_optional_is_non_breaking(self):
        base = self._body(_json_body({"type": "object"}, required=True))
        cand = self._body(_json_body({"type": "object"}, required=False))
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_body_made_optional")
        self.assertFalse(change.breaking)

    def test_new_required_request_body_is_breaking(self):
        base = _doc({"/u": {"post": _op()}})
        cand = self._body(_json_body({"type": "object"}, required=True))
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_body_added_required")
        self.assertTrue(change.breaking)

    def test_new_optional_request_body_is_non_breaking(self):
        base = _doc({"/u": {"post": _op()}})
        cand = self._body(_json_body({"type": "object"}))
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_body_added")
        self.assertFalse(change.breaking)

    def test_removed_request_body_is_non_breaking(self):
        base = self._body(_json_body({"type": "object"}))
        cand = _doc({"/u": {"post": _op()}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_body_removed")
        self.assertFalse(change.breaking)

    def test_removed_media_type_is_breaking(self):
        base = _doc({"/u": {"post": _op(body={"content": {
            "application/json": {"schema": {"type": "object"}},
            "application/xml": {"schema": {"type": "object"}}}})}})
        cand = self._body({"content": {"application/json": {"schema": {"type": "object"}}}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "media_type_removed")
        self.assertEqual(change.media_type, "application/xml")
        self.assertTrue(change.breaking)

    def test_added_media_type_is_non_breaking(self):
        base = self._body({"content": {"application/json": {"schema": {"type": "object"}}}})
        cand = _doc({"/u": {"post": _op(body={"content": {
            "application/json": {"schema": {"type": "object"}},
            "application/xml": {"schema": {"type": "object"}}}})}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "media_type_added")
        self.assertFalse(change.breaking)


class RequestSchemaFieldTests(unittest.TestCase):
    def _body(self, schema):
        return _doc({"/u": {"post": _op(body=_json_body(schema))}})

    def test_newly_required_request_field_is_breaking(self):
        base = self._body({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = self._body({"type": "object",
                           "properties": {"name": {"type": "string"},
                                          "email": {"type": "string"}},
                           "required": ["email"]})
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "field_added_required")
        self.assertEqual(change.field, "email")
        self.assertTrue(change.breaking)

    def test_additive_optional_request_field_is_non_breaking(self):
        base = self._body({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = self._body({"type": "object",
                           "properties": {"name": {"type": "string"},
                                          "nickname": {"type": "string"}}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "field_added")
        self.assertEqual(change.field, "nickname")
        self.assertFalse(change.breaking)

    def test_existing_request_field_made_required_is_breaking(self):
        base = self._body({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = self._body({"type": "object", "properties": {"name": {"type": "string"}},
                           "required": ["name"]})
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "field_made_required")
        self.assertTrue(change.breaking)

    def test_request_field_made_optional_is_non_breaking(self):
        base = self._body({"type": "object", "properties": {"name": {"type": "string"}},
                           "required": ["name"]})
        cand = self._body({"type": "object", "properties": {"name": {"type": "string"}}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "field_made_optional")
        self.assertFalse(change.breaking)

    def test_removed_request_field_is_non_breaking(self):
        base = self._body({"type": "object", "properties": {"name": {"type": "string"},
                                                            "age": {"type": "integer"}}})
        cand = self._body({"type": "object", "properties": {"name": {"type": "string"}}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "field_removed")
        self.assertFalse(change.breaking)

    def test_request_field_type_change_is_breaking(self):
        base = self._body({"type": "object", "properties": {"age": {"type": "integer"}}})
        cand = self._body({"type": "object", "properties": {"age": {"type": "string"}}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "type_changed")
        self.assertEqual(change.field, "age")
        self.assertTrue(change.breaking)

    def test_request_field_enum_added_where_none_is_breaking(self):
        base = self._body({"type": "object", "properties": {"role": {"type": "string"}}})
        cand = self._body({"type": "object", "properties": {
            "role": {"type": "string", "enum": ["admin", "user"]}}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "enum_added")
        self.assertEqual(change.field, "role")
        self.assertTrue(change.breaking)

    def test_request_field_enum_narrowed_is_breaking(self):
        base = self._body({"type": "object", "properties": {
            "role": {"type": "string", "enum": ["admin", "user", "guest"]}}})
        cand = self._body({"type": "object", "properties": {
            "role": {"type": "string", "enum": ["admin", "user"]}}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "enum_narrowed")
        self.assertTrue(change.breaking)
        self.assertIn('"guest"', change.message)

    def test_request_field_enum_gained_value_is_non_breaking(self):
        base = self._body({"type": "object", "properties": {
            "role": {"type": "string", "enum": ["admin", "user"]}}})
        cand = self._body({"type": "object", "properties": {
            "role": {"type": "string", "enum": ["admin", "user", "guest"]}}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "enum_widened")
        self.assertFalse(change.breaking)

    def test_request_field_enum_removed_altogether_is_non_breaking(self):
        base = self._body({"type": "object", "properties": {
            "role": {"type": "string", "enum": ["admin", "user"]}}})
        cand = self._body({"type": "object", "properties": {"role": {"type": "string"}}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "enum_removed")
        self.assertFalse(change.breaking)


class ResponseSchemaTests(unittest.TestCase):
    def _resp(self, schema):
        return _doc({"/u": {"get": _op(responses={"200": _json_response(schema)})}})

    def test_removed_response_property_is_breaking(self):
        base = self._resp({"type": "object", "properties": {"id": {"type": "string"},
                                                            "name": {"type": "string"}}})
        cand = self._resp({"type": "object", "properties": {"id": {"type": "string"}}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "field_removed")
        self.assertEqual(change.field, "name")
        self.assertEqual(change.status, "200")
        self.assertTrue(change.breaking)

    def test_added_response_property_is_non_breaking(self):
        base = self._resp({"type": "object", "properties": {"id": {"type": "string"}}})
        cand = self._resp({"type": "object", "properties": {"id": {"type": "string"},
                                                            "created": {"type": "string"}}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "field_added")
        self.assertFalse(change.breaking)

    def test_added_required_response_property_is_non_breaking(self):
        base = self._resp({"type": "object", "properties": {"id": {"type": "string"}}})
        cand = self._resp({"type": "object", "properties": {"id": {"type": "string"},
                                                            "created": {"type": "string"}},
                           "required": ["id", "created"]})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), ["field_added", "field_made_required"])
        self.assertEqual(_kinds(report, breaking=True), [])
        self.assertFalse(report.has_breaking_changes)

    def test_response_property_no_longer_required_is_breaking(self):
        base = self._resp({"type": "object", "properties": {"id": {"type": "string"}},
                           "required": ["id"]})
        cand = self._resp({"type": "object", "properties": {"id": {"type": "string"}}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "field_made_optional")
        self.assertTrue(change.breaking)

    def test_response_property_now_guaranteed_is_non_breaking(self):
        base = self._resp({"type": "object", "properties": {"id": {"type": "string"}}})
        cand = self._resp({"type": "object", "properties": {"id": {"type": "string"}},
                           "required": ["id"]})
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "field_made_required")
        self.assertFalse(change.breaking)

    def test_response_enum_narrowed_is_breaking(self):
        base = self._resp({"type": "string", "enum": ["a", "b"]})
        cand = self._resp({"type": "string", "enum": ["a"]})
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "enum_narrowed")
        self.assertTrue(change.breaking)

    def test_response_enum_widened_is_non_breaking(self):
        base = self._resp({"type": "string", "enum": ["a"]})
        cand = self._resp({"type": "string", "enum": ["a", "b"]})
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "enum_widened")
        self.assertFalse(change.breaking)

    def test_response_enum_added_where_none_is_breaking(self):
        base = self._resp({"type": "string"})
        cand = self._resp({"type": "string", "enum": ["a"]})
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "enum_added")
        self.assertTrue(change.breaking)

    def test_response_enum_removed_altogether_is_non_breaking(self):
        base = self._resp({"type": "string", "enum": ["a"]})
        cand = self._resp({"type": "string"})
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "enum_removed")
        self.assertFalse(change.breaking)

    def test_response_type_change_is_breaking(self):
        base = self._resp({"type": "integer"})
        cand = self._resp({"type": "string"})
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "type_changed")
        self.assertTrue(change.breaking)


class NestedSchemaTests(unittest.TestCase):
    def _resp(self, schema):
        return _doc({"/u": {"get": _op(responses={"200": _json_response(schema)})}})

    def test_nested_object_property_removed_is_breaking_with_dotted_field(self):
        base = self._resp({"type": "object", "properties": {"address": {
            "type": "object", "properties": {"street": {"type": "string"},
                                             "zip": {"type": "string"}}}}})
        cand = self._resp({"type": "object", "properties": {"address": {
            "type": "object", "properties": {"street": {"type": "string"}}}}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "field_removed")
        self.assertEqual(change.field, "address.zip")
        self.assertTrue(change.breaking)

    def test_nested_required_change_in_request_is_breaking(self):
        def body(required):
            schema = {"type": "object", "properties": {"address": {
                "type": "object", "properties": {"street": {"type": "string"}}}}}
            if required:
                schema["properties"]["address"]["required"] = ["street"]
            return _doc({"/u": {"post": _op(body=_json_body(schema))}})
        change = _only(compare_openapi(body(False), body(True)))
        self.assertEqual(change.kind, "field_made_required")
        self.assertEqual(change.field, "address.street")
        self.assertTrue(change.breaking)

    def test_array_items_are_compared_with_brackets_in_field(self):
        base = self._resp({"type": "array", "items": {"type": "object", "properties": {
            "tags": {"type": "string", "enum": ["x", "y"]}}}})
        cand = self._resp({"type": "array", "items": {"type": "object", "properties": {
            "tags": {"type": "string", "enum": ["x"]}}}})
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "enum_narrowed")
        self.assertEqual(change.field, "[].tags")
        self.assertTrue(change.breaking)

    def test_nested_schema_via_components_ref_is_compared(self):
        components = {"schemas": {"Address": {"type": "object", "properties": {
            "street": {"type": "string"}}}}}
        base = _doc({"/u": {"get": _op(responses={"200": _json_response(
            {"type": "object", "properties": {"home": {"$ref": "#/components/schemas/Address"}}})})}},
            **components)
        changed = copy.deepcopy(components)
        changed["schemas"]["Address"]["properties"]["zip"] = {"type": "string"}
        cand = _doc({"/u": {"get": _op(responses={"200": _json_response(
            {"type": "object", "properties": {"home": {"$ref": "#/components/schemas/Address"}}})})}},
            **changed)
        change = _only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "field_added")
        self.assertEqual(change.field, "home.zip")
        self.assertFalse(change.breaking)

    def test_recursive_schema_terminates(self):
        components = {"schemas": {"Node": {"type": "object", "properties": {
            "child": {"$ref": "#/components/schemas/Node"},
            "name": {"type": "string"}}}}}
        base = _doc({"/n": {"get": _op(responses={"200": _json_response(
            {"$ref": "#/components/schemas/Node"})})}}, **components)
        cand = copy.deepcopy(base)
        cand["components"]["schemas"]["Node"]["properties"]["name"] = {"type": "integer"}
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), ["type_changed"])
        self.assertEqual(_only(report).field, "name")


class ReportTests(unittest.TestCase):
    def test_changes_are_sorted_and_deterministic(self):
        base = _doc({
            "/b": {"get": _op(), "delete": _op()},
            "/a": {"get": _op(parameters=[{"name": "z", "in": "query"},
                                          {"name": "a", "in": "query"}])},
        })
        cand = _doc({
            "/c": {"get": _op()},
            "/a": {"get": _op(parameters=[
                {"name": "z", "in": "query", "required": True},
                {"name": "a", "in": "query", "required": True}])},
        })
        report = compare_openapi(base, cand)
        keys = [(c.path, c.method, c.parameter, c.kind) for c in report.changes]
        self.assertEqual(keys, sorted(keys, key=lambda k: (k[0], k[1] or "", k[2] or "", k[3])))
        self.assertEqual(
            [c.path for c in report.changes], ["/a", "/a", "/b", "/c"]
        )
        again = compare_openapi(copy.deepcopy(base), copy.deepcopy(cand))
        self.assertEqual(report.changes, again.changes)

    def test_has_breaking_changes_is_false_for_additive_only(self):
        base = _doc({"/u": {"get": _op()}})
        cand = _doc({"/u": {"get": _op(), "post": _op()}, "/v": {"get": _op()}})
        report = compare_openapi(base, cand)
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(report.breaking_changes, ())
        self.assertEqual(len(report.changes), 2)

    def test_has_breaking_changes_is_true_when_any_breaking(self):
        base = _doc({"/u": {"get": _op()}})
        cand = _doc({"/v": {"get": _op()}})
        report = compare_openapi(base, cand)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(_kinds(report, breaking=True), ["path_removed"])
        self.assertTrue(all(isinstance(c, ChangeRecord) for c in report.changes))

    def test_to_dict_has_all_fields(self):
        base = _doc({"/u": {"get": _op()}})
        cand = _doc({})
        data = compare_openapi(base, cand).changes[0].to_dict()
        self.assertEqual(data["kind"], "path_removed")
        self.assertIs(data["breaking"], True)
        self.assertEqual(data["path"], "/u")
        self.assertIsNone(data["method"])

    def test_non_mapping_document_is_rejected(self):
        with self.assertRaises(TypeError):
            compare_openapi("{}", _doc({}))
        with self.assertRaises(TypeError):
            compare_openapi(_doc({}), None)

    def test_external_ref_is_rejected(self):
        base = _doc({"/u": {"get": _op(responses={"200": {"$ref": "other.yaml#/x"}})}})
        cand = copy.deepcopy(base)
        with self.assertRaises(ValueError):
            compare_openapi(base, cand)


if __name__ == "__main__":
    unittest.main()
