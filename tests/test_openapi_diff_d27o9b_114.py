import copy
import unittest

from repo_ready.openapi_diff_d27o9b_114 import ChangeRecord, DiffReport, compare_openapi


def _doc(paths, **components):
    doc = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths}
    if components:
        doc["components"] = components
    return doc


def _op(**fields):
    return {"get": fields}


def _json_body(schema, required=None):
    body = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        body["required"] = required
    return body


def _ok(schema):
    return {"200": {"description": "ok", "content": {"application/json": {"schema": schema}}}}


def _find(report, kind, **where):
    found = [
        c for c in report.changes
        if c.kind == kind and all(getattr(c, key) == value for key, value in where.items())
    ]
    return found


class _Base(unittest.TestCase):
    def assertOneChange(self, report, kind, breaking, **where):
        found = _find(report, kind, **where)
        self.assertEqual(len(found), 1, report.changes)
        self.assertIs(found[0].breaking, breaking)
        return found[0]


class TestEndpoints(_Base):
    def test_removed_path_is_breaking(self):
        base = _doc({"/users": _op(), "/health": _op()})
        cand = _doc({"/users": _op()})
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "path_removed", True, path="/health")
        self.assertTrue(report.has_breaking_changes)

    def test_removed_operation_is_breaking(self):
        base = _doc({"/users": {"get": {}, "post": {}}})
        cand = _doc({"/users": {"get": {}}})
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "operation_removed", True, path="/users", method="post")
        self.assertTrue(report.has_breaking_changes)

    def test_added_path_is_non_breaking(self):
        base = _doc({"/users": _op()})
        cand = _doc({"/users": _op(), "/orders": _op()})
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "path_added", False, path="/orders")
        self.assertFalse(report.has_breaking_changes)

    def test_added_method_is_non_breaking(self):
        base = _doc({"/users": {"get": {}}})
        cand = _doc({"/users": {"get": {}, "delete": {}}})
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "operation_added", False, path="/users", method="delete")
        self.assertFalse(report.has_breaking_changes)

    def test_added_status_code_is_non_breaking(self):
        base = _doc({"/users": {"get": {"responses": _ok({"type": "object"})}}})
        responses = _ok({"type": "object"})
        responses["404"] = {"description": "missing"}
        cand = _doc({"/users": {"get": {"responses": responses}}})
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "response_added", False, location="responses/404")
        self.assertFalse(report.has_breaking_changes)

    def test_removed_status_code_is_breaking(self):
        responses = _ok({"type": "object"})
        responses["404"] = {"description": "missing"}
        base = _doc({"/users": {"get": {"responses": responses}}})
        cand = _doc({"/users": {"get": {"responses": _ok({"type": "object"})}}})
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "response_removed", True, location="responses/404")
        self.assertTrue(report.has_breaking_changes)

    def test_removed_media_type_is_breaking(self):
        base = _doc({"/u": {"get": {"responses": {"200": {"content": {
            "application/json": {"schema": {}}, "application/xml": {"schema": {}}}}}}}})
        cand = _doc({"/u": {"get": {"responses": {"200": {"content": {
            "application/json": {"schema": {}}}}}}}})
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "media_type_removed", True, location="responses/200/application/xml")


class TestParameters(_Base):
    def test_newly_required_param_is_breaking(self):
        base = _doc({"/users": _op(parameters=[{"name": "page", "in": "query"}])})
        cand = _doc({"/users": _op(parameters=[{"name": "page", "in": "query"},
                                              {"name": "tenant", "in": "header", "required": True}])})
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "parameter_added_required", True, location="parameters/header/tenant")
        self.assertTrue(report.has_breaking_changes)

    def test_optional_param_made_required_is_breaking(self):
        base = _doc({"/users": _op(parameters=[{"name": "q", "in": "query", "required": False}])})
        cand = _doc({"/users": _op(parameters=[{"name": "q", "in": "query", "required": True}])})
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "parameter_required", True, location="parameters/query/q")

    def test_required_param_made_optional_is_non_breaking(self):
        base = _doc({"/users": _op(parameters=[{"name": "q", "in": "query", "required": True}])})
        cand = _doc({"/users": _op(parameters=[{"name": "q", "in": "query"}])})
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "parameter_optional", False, location="parameters/query/q")
        self.assertFalse(report.has_breaking_changes)

    def test_new_optional_param_is_non_breaking(self):
        base = _doc({"/users": _op()})
        cand = _doc({"/users": _op(parameters=[{"name": "sort", "in": "query"}])})
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "parameter_added", False, location="parameters/query/sort")
        self.assertFalse(report.has_breaking_changes)

    def test_removed_param_is_non_breaking(self):
        base = _doc({"/users": _op(parameters=[{"name": "sort", "in": "query"}])})
        cand = _doc({"/users": _op()})
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "parameter_removed", False, location="parameters/query/sort")

    def test_path_parameter_is_always_required(self):
        base = _doc({"/u/{id}": {"parameters": [{"name": "id", "in": "path"}], "get": {}}})
        cand = _doc({"/u/{id}": {"parameters": [{"name": "id", "in": "path"}], "get": {}}})
        self.assertEqual(compare_openapi(base, cand).changes, ())

    def test_enum_added_to_parameter_that_had_none_is_breaking(self):
        base = _doc({"/u": _op(parameters=[{"name": "sort", "in": "query", "schema": {"type": "string"}}])})
        cand = _doc({"/u": _op(parameters=[{"name": "sort", "in": "query",
                                           "schema": {"type": "string", "enum": ["asc", "desc"]}}])})
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "enum_added", True, location="parameters/query/sort")

    def test_parameter_type_change_is_breaking(self):
        base = _doc({"/u": _op(parameters=[{"name": "n", "in": "query", "schema": {"type": "integer"}}])})
        cand = _doc({"/u": _op(parameters=[{"name": "n", "in": "query", "schema": {"type": "string"}}])})
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "type_changed", True, location="parameters/query/n")

    def test_operation_param_overrides_path_level_param(self):
        base = _doc({"/u": {"parameters": [{"name": "v", "in": "query"}],
                            "get": {"parameters": [{"name": "v", "in": "query", "required": True}]}}})
        cand = _doc({"/u": {"parameters": [{"name": "v", "in": "query"}], "get": {}}})
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "parameter_optional", False, method="get", location="parameters/query/v")


class TestRequestBodies(_Base):
    def test_request_body_became_required_is_breaking(self):
        schema = {"type": "object", "properties": {"name": {"type": "string"}}}
        base = _doc({"/u": {"post": {"requestBody": _json_body(schema, required=False)}}})
        cand = _doc({"/u": {"post": {"requestBody": _json_body(schema, required=True)}}})
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "request_body_required", True, location="requestBody")

    def test_request_body_became_optional_is_non_breaking(self):
        schema = {"type": "object"}
        base = _doc({"/u": {"post": {"requestBody": _json_body(schema, required=True)}}})
        cand = _doc({"/u": {"post": {"requestBody": _json_body(schema, required=False)}}})
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "request_body_optional", False, location="requestBody")
        self.assertFalse(report.has_breaking_changes)

    def test_new_required_request_body_is_breaking(self):
        base = _doc({"/u": {"post": {}}})
        cand = _doc({"/u": {"post": {"requestBody": _json_body({"type": "object"}, required=True)}}})
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "request_body_added", True, location="requestBody")

    def test_new_optional_request_body_is_non_breaking(self):
        base = _doc({"/u": {"post": {}}})
        cand = _doc({"/u": {"post": {"requestBody": _json_body({"type": "object"})}}})
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "request_body_added", False, location="requestBody")

    def test_request_body_media_type_added_is_non_breaking(self):
        base = _doc({"/u": {"post": {"requestBody": _json_body({"type": "object"})}}})
        cand = copy.deepcopy(base)
        cand["paths"]["/u"]["post"]["requestBody"]["content"]["application/xml"] = {"schema": {}}
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "media_type_added", False, location="requestBody/application/xml")
        self.assertFalse(report.has_breaking_changes)


class TestSchemas(_Base):
    def _post(self, schema):
        return _doc({"/u": {"post": {"requestBody": _json_body(schema)}}})

    def test_newly_required_request_field_is_breaking(self):
        base = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = self._post({"type": "object", "properties": {"name": {"type": "string"},
                                                           "email": {"type": "string"}},
                           "required": ["email"]})
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "field_required_added", True, field="email")
        self.assertTrue(report.has_breaking_changes)

    def test_existing_request_field_became_required_is_breaking(self):
        base = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = self._post({"type": "object", "properties": {"name": {"type": "string"}},
                           "required": ["name"]})
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "field_required", True, field="name")

    def test_request_field_became_optional_is_non_breaking(self):
        base = self._post({"type": "object", "properties": {"name": {"type": "string"}},
                           "required": ["name"]})
        cand = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "field_optional", False, field="name")
        self.assertFalse(report.has_breaking_changes)

    def test_additive_optional_request_field_is_non_breaking(self):
        base = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = self._post({"type": "object", "properties": {"name": {"type": "string"},
                                                           "nickname": {"type": "string"}}})
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "field_added", False, field="nickname")
        self.assertFalse(report.has_breaking_changes)

    def test_removed_request_field_is_non_breaking(self):
        base = self._post({"type": "object", "properties": {"name": {"type": "string"},
                                                           "nickname": {"type": "string"}}})
        cand = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "field_removed", False, field="nickname")

    def test_request_field_type_change_is_breaking(self):
        base = self._post({"type": "object", "properties": {"age": {"type": "integer"}}})
        cand = self._post({"type": "object", "properties": {"age": {"type": "string"}}})
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "type_changed", True, field="age")

    def test_enum_added_to_request_field_that_had_none_is_breaking(self):
        base = self._post({"type": "object", "properties": {"role": {"type": "string"}}})
        cand = self._post({"type": "object", "properties": {"role": {"type": "string",
                                                                    "enum": ["admin", "user"]}}})
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "enum_added", True, field="role")

    def test_request_enum_narrowed_is_breaking(self):
        base = self._post({"type": "object", "properties": {"role": {"enum": ["admin", "user", "guest"]}}})
        cand = self._post({"type": "object", "properties": {"role": {"enum": ["admin", "user"]}}})
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "enum_narrowed", True, field="role")
        self.assertIn('"guest"', _find(report, "enum_narrowed")[0].detail)

    def test_request_enum_gained_value_is_non_breaking(self):
        base = self._post({"type": "object", "properties": {"role": {"enum": ["admin", "user"]}}})
        cand = self._post({"type": "object", "properties": {"role": {"enum": ["admin", "user", "guest"]}}})
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "enum_widened", False, field="role")
        self.assertFalse(report.has_breaking_changes)

    def test_request_enum_removed_altogether_is_non_breaking(self):
        base = self._post({"type": "object", "properties": {"role": {"enum": ["admin", "user"]}}})
        cand = self._post({"type": "object", "properties": {"role": {"type": "string"}}})
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "enum_removed", False, field="role")
        self.assertFalse(report.has_breaking_changes)

    def test_nested_object_required_field_added_is_breaking(self):
        base = self._post({"type": "object", "properties": {"user": {
            "type": "object", "properties": {"name": {"type": "string"}}}}})
        cand = self._post({"type": "object", "properties": {"user": {
            "type": "object", "properties": {"name": {"type": "string"}, "zip": {"type": "string"}},
            "required": ["zip"]}}})
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "field_required_added", True, field="user.zip")

    def test_nested_array_items_field_required_is_breaking(self):
        base = self._post({"type": "object", "properties": {"tags": {
            "type": "array", "items": {"type": "object", "properties": {"id": {"type": "string"}}}}}})
        cand = self._post({"type": "object", "properties": {"tags": {
            "type": "array", "items": {"type": "object", "properties": {"id": {"type": "string"}},
                                       "required": ["id"]}}}})
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "field_required", True, field="tags[].id")

    def test_nested_optional_field_added_is_non_breaking(self):
        base = self._post({"type": "object", "properties": {"user": {
            "type": "object", "properties": {"name": {"type": "string"}}}}})
        cand = self._post({"type": "object", "properties": {"user": {
            "type": "object", "properties": {"name": {"type": "string"}, "nick": {"type": "string"}}}}})
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "field_added", False, field="user.nick")
        self.assertFalse(report.has_breaking_changes)

    def test_ref_schemas_are_resolved(self):
        components = {"schemas": {"User": {"type": "object", "properties": {"name": {"type": "string"}}}}}
        base = _doc({"/u": {"post": {"requestBody": _json_body({"$ref": "#/components/schemas/User"})}}},
                    **components)
        components2 = copy.deepcopy(components)
        components2["schemas"]["User"]["required"] = ["name"]
        cand = _doc({"/u": {"post": {"requestBody": _json_body({"$ref": "#/components/schemas/User"})}}},
                    **components2)
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "field_required", True, field="name")

    def test_recursive_refs_terminate(self):
        schema = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        components = {"schemas": {"Node": schema}}
        base = _doc({"/n": {"post": {"requestBody": _json_body({"$ref": "#/components/schemas/Node"})}}},
                    **components)
        cand = copy.deepcopy(base)
        cand["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "field_added", False, field="label")

    def test_unresolvable_ref_raises(self):
        base = self._post({"$ref": "#/components/schemas/Missing"})
        with self.assertRaises(ValueError):
            compare_openapi(base, base)


class TestResponses(_Base):
    def _get(self, schema):
        return _doc({"/u": {"get": {"responses": _ok(schema)}}})

    def test_removed_response_property_is_breaking(self):
        base = self._get({"type": "object", "properties": {"id": {"type": "string"},
                                                          "name": {"type": "string"}}})
        cand = self._get({"type": "object", "properties": {"id": {"type": "string"}}})
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "field_removed", True, field="name")
        self.assertTrue(report.has_breaking_changes)

    def test_added_response_property_is_non_breaking(self):
        base = self._get({"type": "object", "properties": {"id": {"type": "string"}}})
        cand = self._get({"type": "object", "properties": {"id": {"type": "string"},
                                                          "name": {"type": "string"}}})
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "field_added", False, field="name")
        self.assertFalse(report.has_breaking_changes)

    def test_response_property_type_change_is_breaking(self):
        base = self._get({"type": "object", "properties": {"id": {"type": "integer"}}})
        cand = self._get({"type": "object", "properties": {"id": {"type": "string"}}})
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "type_changed", True, field="id")

    def test_response_enum_narrowed_is_breaking(self):
        base = self._get({"type": "object", "properties": {"state": {"enum": ["open", "closed", "pending"]}}})
        cand = self._get({"type": "object", "properties": {"state": {"enum": ["open", "closed"]}}})
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "enum_narrowed", True, field="state")

    def test_response_enum_added_where_none_is_breaking(self):
        base = self._get({"type": "object", "properties": {"state": {"type": "string"}}})
        cand = self._get({"type": "object", "properties": {"state": {"type": "string", "enum": ["open"]}}})
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "enum_added", True, field="state")

    def test_response_enum_widened_is_non_breaking(self):
        base = self._get({"type": "object", "properties": {"state": {"enum": ["open"]}}})
        cand = self._get({"type": "object", "properties": {"state": {"enum": ["open", "closed"]}}})
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "enum_widened", False, field="state")
        self.assertFalse(report.has_breaking_changes)

    def test_response_field_no_longer_required_is_breaking(self):
        base = self._get({"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]})
        cand = self._get({"type": "object", "properties": {"id": {"type": "string"}}})
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "field_optional", True, field="id")

    def test_response_field_became_required_is_non_breaking(self):
        base = self._get({"type": "object", "properties": {"id": {"type": "string"}}})
        cand = self._get({"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]})
        report = compare_openapi(base, cand)
        self.assertOneChange(report, "field_required", False, field="id")
        self.assertFalse(report.has_breaking_changes)


class TestReport(_Base):
    BASE = _doc({
        "/users": {
            "parameters": [{"name": "v", "in": "query"}],
            "get": {"responses": _ok({"type": "object", "properties": {"id": {"type": "string"}}})},
            "post": {"requestBody": _json_body({"type": "object", "properties": {"a": {"type": "string"}}})},
        },
        "/health": {"get": {}},
    })

    CAND = _doc({
        "/users": {
            "parameters": [{"name": "v", "in": "query", "required": True}],
            "get": {"responses": _ok({"type": "object", "properties": {"id": {"type": "string"},
                                                                      "extra": {"type": "string"}}})},
            "post": {"requestBody": _json_body({"type": "object", "properties": {
                "a": {"type": "string"}, "b": {"type": "string"}}, "required": ["b"]})},
            "delete": {},
        },
    })

    def test_changes_are_sorted_and_deterministic(self):
        first = compare_openapi(self.BASE, self.CAND)
        second = compare_openapi(copy.deepcopy(self.BASE), copy.deepcopy(self.CAND))
        self.assertEqual(first, second)
        self.assertEqual(first.changes, tuple(sorted(first.changes, key=lambda c: (
            c.path, c.method, c.location, c.field, c.kind, c.detail))))
        self.assertEqual(first.to_dict(), second.to_dict())
        self.assertIsInstance(first.changes[0], ChangeRecord)
        self.assertIsInstance(first, DiffReport)

    def test_key_order_does_not_change_result(self):
        reordered = _doc(dict(reversed(list(self.CAND["paths"].items()))))
        self.assertEqual(compare_openapi(self.BASE, self.CAND).changes,
                         compare_openapi(self.BASE, reordered).changes)

    def test_gate_is_true_when_any_breaking_change(self):
        report = compare_openapi(self.BASE, self.CAND)
        self.assertTrue(report.has_breaking_changes)
        self.assertTrue(all(c.breaking for c in report.breaking_changes))
        self.assertTrue(report.to_dict()["has_breaking_changes"])

    def test_gate_is_false_for_identical_documents(self):
        report = compare_openapi(self.BASE, copy.deepcopy(self.BASE))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_invalid_document_raises_type_error(self):
        with self.assertRaises(TypeError):
            compare_openapi("{}", {})
        with self.assertRaises(TypeError):
            compare_openapi({"paths": []}, {"paths": {}})


if __name__ == "__main__":
    unittest.main()
