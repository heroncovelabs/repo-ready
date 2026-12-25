import copy
import json
import unittest

from repo_ready.openapi_diff_d24e1_256 import (
    OpenApiChange,
    OpenApiDiffReport,
    compare_openapi,
)


def _spec(paths):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths}


def _body(schema, required=False):
    return {"required": required, "content": {"application/json": {"schema": schema}}}


def _resp(schema):
    return {"200": {"description": "ok", "content": {"application/json": {"schema": schema}}}}


BASE = _spec(
    {
        "/users": {
            "get": {"parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                    "responses": {"200": {"description": "ok"}}},
            "post": {"responses": {"201": {"description": "ok"}, "400": {"description": "bad"}}},
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
        "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
    }
)


def _kinds(report):
    return [(c.kind, c.breaking) for c in report.changes]


def _find(report, kind):
    return [c for c in report.changes if c.kind == kind]


class IdenticalAndEndpointTests(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        report = compare_openapi(BASE, copy.deepcopy(BASE))
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_path_is_breaking(self):
        cand = copy.deepcopy(BASE)
        del cand["paths"]["/health"]
        report = compare_openapi(BASE, cand)
        self.assertTrue(report.has_breaking_changes)
        [change] = report.changes
        self.assertEqual(change.kind, "endpoint_removed")
        self.assertTrue(change.breaking)
        self.assertEqual((change.path, change.method), ("/health", "get"))

    def test_removed_method_is_breaking_and_added_method_is_not(self):
        cand = copy.deepcopy(BASE)
        del cand["paths"]["/users"]["post"]
        cand["paths"]["/users/{id}"]["put"] = {"responses": {"200": {"description": "ok"}}}
        report = compare_openapi(BASE, cand)
        self.assertEqual(
            _kinds(report),
            [("endpoint_removed", True), ("endpoint_added", False)],
        )
        removed = _find(report, "endpoint_removed")[0]
        self.assertEqual((removed.path, removed.method), ("/users", "post"))
        added = _find(report, "endpoint_added")[0]
        self.assertEqual((added.path, added.method), ("/users/{id}", "put"))

    def test_added_path_is_not_breaking(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/new"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        report = compare_openapi(BASE, cand)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(_kinds(report), [("endpoint_added", False)])


class ParameterTests(unittest.TestCase):
    def test_newly_required_param_is_breaking(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        report = compare_openapi(BASE, cand)
        self.assertTrue(report.has_breaking_changes)
        [change] = _find(report, "parameter_required_added")
        self.assertTrue(change.breaking)
        self.assertEqual(change.subject, "query:limit")

    def test_added_required_param_is_breaking(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/users"]["get"]["parameters"].append(
            {"name": "q", "in": "query", "required": True, "schema": {"type": "string"}}
        )
        report = compare_openapi(BASE, cand)
        self.assertEqual(_kinds(report), [("parameter_required_added", True)])

    def test_added_optional_param_is_not_breaking(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/users"]["get"]["parameters"].append(
            {"name": "q", "in": "query", "schema": {"type": "string"}}
        )
        report = compare_openapi(BASE, cand)
        self.assertEqual(_kinds(report), [("parameter_added", False)])

    def test_removed_and_relaxed_params_are_not_breaking(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/users"]["get"]["parameters"] = []
        report = compare_openapi(BASE, cand)
        self.assertEqual(_kinds(report), [("parameter_removed", False)])
        cand = copy.deepcopy(BASE)
        cand["paths"]["/users/{id}"]["parameters"][0]["required"] = False
        report = compare_openapi(BASE, cand)
        self.assertEqual(_kinds(report), [("parameter_required_removed", False)])

    def test_path_level_parameter_merged_with_operation_level(self):
        cand = copy.deepcopy(BASE)
        # Operation-level override of the path-level "id" parameter is not a change.
        cand["paths"]["/users/{id}"]["delete"]["parameters"] = [
            {"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}
        ]
        self.assertEqual(compare_openapi(BASE, cand).changes, ())

    def test_param_enum_narrowed_is_breaking(self):
        base = copy.deepcopy(BASE)
        base["paths"]["/users"]["get"]["parameters"][0]["schema"] = {
            "type": "string", "enum": ["a", "b"]}
        cand = copy.deepcopy(base)
        cand["paths"]["/users"]["get"]["parameters"][0]["schema"]["enum"] = ["a"]
        report = compare_openapi(base, cand)
        [change] = _find(report, "enum_narrowed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.location, "parameter")


class RequestBodyTests(unittest.TestCase):
    def _with_body(self, schema, required=False):
        spec = copy.deepcopy(BASE)
        spec["paths"]["/users"]["post"]["requestBody"] = _body(schema, required)
        return spec

    def test_newly_required_request_field_is_breaking(self):
        base = self._with_body({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = self._with_body({"type": "object", "properties": {"name": {"type": "string"}},
                                "required": ["name"]})
        report = compare_openapi(base, cand)
        [change] = report.changes
        self.assertEqual((change.kind, change.breaking), ("field_required_added", True))
        self.assertEqual(change.subject, "name")
        self.assertEqual(change.method, "post")

    def test_new_required_field_is_breaking(self):
        base = self._with_body({"type": "object", "properties": {}})
        cand = self._with_body({"type": "object", "properties": {"email": {"type": "string"}},
                                "required": ["email"]})
        self.assertEqual(_kinds(compare_openapi(base, cand)), [("field_required_added", True)])

    def test_additive_optional_field_is_not_breaking(self):
        base = self._with_body({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = self._with_body({"type": "object", "properties": {
            "name": {"type": "string"}, "nick": {"type": "string"}}})
        report = compare_openapi(base, cand)
        self.assertFalse(report.has_breaking_changes)
        [change] = report.changes
        self.assertEqual((change.kind, change.subject), ("field_added", "nick"))

    def test_removed_request_field_is_not_breaking(self):
        base = self._with_body({"type": "object", "properties": {"a": {"type": "string"},
                                                                  "b": {"type": "string"}}})
        cand = self._with_body({"type": "object", "properties": {"a": {"type": "string"}}})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("field_removed", False)])

    def test_request_body_required_added_is_breaking(self):
        base = self._with_body({"type": "object"}, required=False)
        cand = self._with_body({"type": "object"}, required=True)
        self.assertEqual(_kinds(compare_openapi(base, cand)), [("request_body_required_added", True)])

    def test_request_body_added_optional_is_not_breaking(self):
        base = copy.deepcopy(BASE)
        cand = self._with_body({"type": "object"})
        self.assertEqual(_kinds(compare_openapi(base, cand)), [("request_body_added", False)])
        self.assertEqual(_kinds(compare_openapi(cand, base)), [("request_body_removed", False)])

    def test_request_body_added_required_is_breaking(self):
        cand = self._with_body({"type": "object"}, required=True)
        self.assertEqual(_kinds(compare_openapi(copy.deepcopy(BASE), cand)),
                         [("request_body_added", True)])


class ResponseTests(unittest.TestCase):
    def _with_response(self, responses):
        spec = copy.deepcopy(BASE)
        spec["paths"]["/health"]["get"]["responses"] = responses
        return spec

    def test_removed_status_code_is_breaking(self):
        cand = copy.deepcopy(BASE)
        del cand["paths"]["/users"]["post"]["responses"]["400"]
        report = compare_openapi(BASE, cand)
        [change] = report.changes
        self.assertEqual((change.kind, change.breaking, change.subject),
                         ("response_removed", True, "400"))

    def test_added_status_code_is_not_breaking(self):
        cand = copy.deepcopy(BASE)
        cand["paths"]["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        self.assertEqual(_kinds(compare_openapi(BASE, cand)), [("response_added", False)])

    def test_removed_response_property_is_breaking(self):
        base = self._with_response(_resp({"type": "object", "properties": {
            "id": {"type": "string"}, "name": {"type": "string"}}}))
        cand = self._with_response(_resp({"type": "object", "properties": {
            "id": {"type": "string"}}}))
        report = compare_openapi(base, cand)
        [change] = report.changes
        self.assertEqual((change.kind, change.breaking, change.subject),
                         ("field_removed", True, "200.name"))

    def test_added_response_property_is_not_breaking(self):
        base = self._with_response(_resp({"type": "object", "properties": {
            "id": {"type": "string"}}}))
        cand = self._with_response(_resp({"type": "object", "properties": {
            "id": {"type": "string"}, "extra": {"type": "string"}}}))
        self.assertEqual(_kinds(compare_openapi(base, cand)), [("field_added", False)])

    def test_response_required_removed_is_breaking(self):
        base = self._with_response(_resp({"type": "object", "properties": {
            "id": {"type": "string"}}, "required": ["id"]}))
        cand = self._with_response(_resp({"type": "object", "properties": {
            "id": {"type": "string"}}}))
        self.assertEqual(_kinds(compare_openapi(base, cand)), [("field_required_removed", True)])


class NestedSchemaTests(unittest.TestCase):
    def _user_body(self, user_schema):
        spec = copy.deepcopy(BASE)
        spec["paths"]["/users"]["post"]["requestBody"] = _body(
            {"type": "object", "properties": {"user": user_schema}})
        return spec

    def test_nested_newly_required_field_reports_dotted_path(self):
        base = self._user_body({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = self._user_body({"type": "object", "properties": {"name": {"type": "string"}},
                                "required": ["name"]})
        [change] = compare_openapi(base, cand).changes
        self.assertEqual((change.kind, change.subject, change.breaking),
                         ("field_required_added", "user.name", True))

    def test_nested_enum_narrowed_is_breaking(self):
        base = self._user_body({"type": "object", "properties": {
            "role": {"type": "string", "enum": ["admin", "user", "guest"]}}})
        cand = self._user_body({"type": "object", "properties": {
            "role": {"type": "string", "enum": ["admin", "user"]}}})
        [change] = compare_openapi(base, cand).changes
        self.assertEqual((change.kind, change.subject, change.breaking),
                         ("enum_narrowed", "user.role", True))

    def test_enum_widened_and_introduced_and_removed(self):
        base = self._user_body({"type": "object", "properties": {
            "role": {"type": "string", "enum": ["a"]}}})
        widened = self._user_body({"type": "object", "properties": {
            "role": {"type": "string", "enum": ["a", "b"]}}})
        self.assertEqual(_kinds(compare_openapi(base, widened)), [("enum_widened", False)])
        dropped = self._user_body({"type": "object", "properties": {
            "role": {"type": "string"}}})
        self.assertEqual(_kinds(compare_openapi(base, dropped)), [("enum_widened", False)])
        self.assertEqual(_kinds(compare_openapi(dropped, base)), [("enum_narrowed", True)])

    def test_type_narrowed_and_widened(self):
        base = self._user_body({"type": "object", "properties": {
            "age": {"type": ["integer", "string"]}}})
        cand = self._user_body({"type": "object", "properties": {"age": {"type": "integer"}}})
        self.assertEqual(_kinds(compare_openapi(base, cand)), [("type_narrowed", True)])
        self.assertEqual(_kinds(compare_openapi(cand, base)), [("type_widened", False)])

    def test_array_items_and_deep_nesting(self):
        base = self._user_body({"type": "array", "items": {"type": "object", "properties": {
            "tags": {"type": "object", "properties": {"x": {"type": "string"}}}}}})
        cand = self._user_body({"type": "array", "items": {"type": "object", "properties": {
            "tags": {"type": "object", "properties": {
                "x": {"type": "string"}}, "required": ["x"]}}}})
        [change] = compare_openapi(base, cand).changes
        self.assertEqual((change.kind, change.subject), ("field_required_added", "user[].tags.x"))

    def test_additional_properties_recursion(self):
        base = self._user_body({"type": "object", "additionalProperties": {
            "type": "string", "enum": ["a", "b"]}})
        cand = self._user_body({"type": "object", "additionalProperties": {
            "type": "string", "enum": ["a"]}})
        [change] = compare_openapi(base, cand).changes
        self.assertEqual((change.kind, change.subject), ("enum_narrowed", "user.*"))


class DeterminismAndInputTests(unittest.TestCase):
    def test_output_is_sorted_and_stable(self):
        cand = _spec({"/z": {"get": {}}, "/a": {"post": {}}})
        first = compare_openapi(BASE, cand)
        second = compare_openapi(BASE, cand)
        self.assertEqual(first, second)
        keys = [(c.path, c.method, c.location, c.subject, c.kind, c.detail) for c in first.changes]
        self.assertEqual(keys, sorted(keys))

    def test_to_dict_is_json_serialisable(self):
        cand = copy.deepcopy(BASE)
        del cand["paths"]["/health"]
        data = compare_openapi(BASE, cand).to_dict()
        self.assertTrue(data["has_breaking_changes"])
        self.assertEqual(json.loads(json.dumps(data))["changes"][0]["kind"], "endpoint_removed")
        self.assertIsInstance(compare_openapi(BASE, cand).changes[0], OpenApiChange)

    def test_empty_documents(self):
        report = compare_openapi({}, {})
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(compare_openapi({"paths": {}}, BASE).changes[0].kind, "endpoint_added")

    def test_non_mapping_inputs_raise_type_error(self):
        with self.assertRaises(TypeError):
            compare_openapi(None, BASE)
        with self.assertRaises(TypeError):
            compare_openapi(BASE, ["not", "a", "mapping"])


if __name__ == "__main__":
    unittest.main()
