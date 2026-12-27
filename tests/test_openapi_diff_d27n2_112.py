import copy
import unittest

from repo_ready.openapi_diff_d27n2_112 import (
    CHANGE_KINDS,
    OpenApiDiff,
    compare_openapi,
)


def _doc(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _json_body(schema, required=None):
    body = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        body["required"] = required
    return body


def _ok(schema):
    return {"200": {"description": "ok", "content": {"application/json": {"schema": schema}}}}


def _kinds(report):
    return [(change.kind, change.breaking) for change in report.changes]


def _find(report, kind):
    matches = [change for change in report.changes if change.kind == kind]
    assert len(matches) == 1, [change.kind for change in report.changes]
    return matches[0]


def _with_user_body(request_schema, response_schema=None):
    """One POST operation with a JSON request body and a 200 response."""
    response_schema = response_schema or {"type": "object"}
    return _doc(
        {
            "/users": {
                "post": {
                    "requestBody": _json_body(request_schema, required=True),
                    "responses": _ok(response_schema),
                }
            }
        }
    )


class TestIdentityAndReport(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        doc = _with_user_body({"type": "object", "properties": {"name": {"type": "string"}}})
        report = compare_openapi(doc, copy.deepcopy(doc))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_report_is_a_gate_verdict_with_breaking_subset(self):
        base = _doc({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        report = compare_openapi(base, _doc({}))
        self.assertIsInstance(report, OpenApiDiff)
        self.assertIs(report.has_breaking_changes, True)
        self.assertEqual(len(report.breaking_changes), 1)
        self.assertEqual(report.to_dict()["has_breaking_changes"], True)

    def test_changes_are_sorted_and_independent_of_input_order(self):
        base = _doc(
            {
                "/z": {"get": {"responses": {"200": {"description": "ok"}}}},
                "/a": {
                    "get": {"responses": {"200": {"description": "ok"}, "404": {"description": "x"}}},
                    "put": {"responses": {"200": {"description": "ok"}}},
                },
            }
        )
        candidate = _doc({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        forward = compare_openapi(base, candidate)
        reverse = compare_openapi(dict(reversed(list(base.items()))), candidate)
        self.assertEqual(forward.changes, reverse.changes)
        self.assertEqual(
            [(c.path, c.method or "", c.kind) for c in forward.changes],
            sorted((c.path, c.method or "", c.kind) for c in forward.changes),
        )
        self.assertEqual(forward.changes, tuple(sorted(forward.changes, key=lambda c: (
            c.path, c.method or "", c.where, c.kind, c.message))))

    def test_rejects_non_mapping_documents(self):
        with self.assertRaises(TypeError):
            compare_openapi("{}", {})

    def test_circular_ref_is_rejected_not_looping(self):
        looping = {"$ref": "#/components/schemas/Node"}
        base = _doc(
            {"/n": {"post": {"requestBody": _json_body({"$ref": "#/components/schemas/Node"}, required=True),
                              "responses": _ok({"type": "object"})}}},
            components={"schemas": {"Node": looping}},
        )
        candidate = copy.deepcopy(base)
        with self.assertRaises(ValueError):
            compare_openapi(base, candidate)


class TestPathsAndMethods(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        base = _doc({"/a": {"get": {}}, "/b": {"get": {}}})
        report = compare_openapi(base, _doc({"/a": {"get": {}}}))
        change = _find(report, "path_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.path, "/b")
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method_is_breaking(self):
        base = _doc({"/a": {"get": {}, "delete": {}}})
        report = compare_openapi(base, _doc({"/a": {"get": {}}}))
        change = _find(report, "method_removed")
        self.assertTrue(change.breaking)
        self.assertEqual((change.path, change.method), ("/a", "delete"))

    def test_added_path_is_non_breaking(self):
        report = compare_openapi(_doc({}), _doc({"/new": {"get": {}}}))
        self.assertEqual(_kinds(report), [("path_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_added_method_is_non_breaking(self):
        report = compare_openapi(_doc({"/a": {"get": {}}}), _doc({"/a": {"get": {}, "post": {}}}))
        change = _find(report, "method_added")
        self.assertFalse(change.breaking)
        self.assertEqual(change.method, "post")
        self.assertFalse(report.has_breaking_changes)


class TestParameters(unittest.TestCase):
    def _op(self, parameters):
        return _doc({"/items": {"get": {"parameters": parameters, "responses": _ok({"type": "object"})}}})

    def test_new_required_parameter_is_breaking(self):
        base = self._op([])
        candidate = self._op([{"name": "limit", "in": "query", "required": True, "schema": {"type": "integer"}}])
        change = _find(compare_openapi(base, candidate), "parameter_added")
        self.assertTrue(change.breaking)
        self.assertEqual(change.where, "parameter query limit")

    def test_new_optional_parameter_is_non_breaking(self):
        base = self._op([])
        candidate = self._op([{"name": "limit", "in": "query", "schema": {"type": "integer"}}])
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [("parameter_added", False)])

    def test_optional_parameter_becoming_required_is_breaking(self):
        base = self._op([{"name": "limit", "in": "query"}])
        candidate = self._op([{"name": "limit", "in": "query", "required": True}])
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [("parameter_required", True)])

    def test_parameter_becoming_optional_is_non_breaking(self):
        base = self._op([{"name": "limit", "in": "query", "required": True}])
        candidate = self._op([{"name": "limit", "in": "query"}])
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [("parameter_optional", False)])

    def test_removed_parameter_is_non_breaking(self):
        base = self._op([{"name": "limit", "in": "query"}])
        report = compare_openapi(base, self._op([]))
        self.assertEqual(_kinds(report), [("parameter_removed", False)])

    def test_path_level_parameter_is_inherited_and_overridable(self):
        base = _doc(
            {
                "/items/{id}": {
                    "parameters": [{"name": "id", "in": "path", "required": True}],
                    "get": {"responses": _ok({"type": "object"})},
                }
            }
        )
        candidate = copy.deepcopy(base)
        candidate["paths"]["/items/{id}"]["get"]["parameters"] = [{"name": "id", "in": "path"}]
        # Path parameters are always required, so an override cannot make them optional.
        self.assertEqual(compare_openapi(base, candidate).changes, ())

    def test_enum_added_to_parameter_that_had_none_is_breaking(self):
        base = self._op([{"name": "sort", "in": "query", "schema": {"type": "string"}}])
        candidate = self._op(
            [{"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc", "desc"]}}]
        )
        change = _find(compare_openapi(base, candidate), "enum_narrowed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.where, "parameter query sort")

    def test_parameter_enum_value_removed_is_breaking(self):
        base = self._op([{"name": "sort", "in": "query", "schema": {"enum": ["asc", "desc"]}}])
        candidate = self._op([{"name": "sort", "in": "query", "schema": {"enum": ["asc"]}}])
        change = _find(compare_openapi(base, candidate), "enum_narrowed")
        self.assertTrue(change.breaking)

    def test_parameter_type_change_is_breaking(self):
        base = self._op([{"name": "limit", "in": "query", "schema": {"type": "integer"}}])
        candidate = self._op([{"name": "limit", "in": "query", "schema": {"type": "string"}}])
        self.assertTrue(_find(compare_openapi(base, candidate), "type_changed").breaking)


class TestRequestBody(unittest.TestCase):
    def test_request_body_becoming_required_is_breaking(self):
        base = _with_user_body({"type": "object"})
        candidate = copy.deepcopy(base)
        candidate["paths"]["/users"]["post"]["requestBody"]["required"] = True
        base["paths"]["/users"]["post"]["requestBody"]["required"] = False
        change = _find(compare_openapi(base, candidate), "request_body_required")
        self.assertTrue(change.breaking)

    def test_request_body_becoming_optional_is_non_breaking(self):
        base = _with_user_body({"type": "object"})
        candidate = copy.deepcopy(base)
        candidate["paths"]["/users"]["post"]["requestBody"]["required"] = False
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [("request_body_optional", False)])

    def test_added_optional_request_body_is_non_breaking(self):
        base = _doc({"/users": {"post": {"responses": _ok({"type": "object"})}}})
        candidate = _with_user_body({"type": "object"})
        candidate["paths"]["/users"]["post"]["requestBody"]["required"] = False
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [("request_body_added", False), ("media_type_added", False)])

    def test_added_required_request_body_is_breaking(self):
        base = _doc({"/users": {"post": {"responses": _ok({"type": "object"})}}})
        report = compare_openapi(base, _with_user_body({"type": "object"}))
        self.assertEqual(_kinds(report), [("request_body_added", True), ("media_type_added", False)])

    def test_removed_media_type_is_breaking(self):
        base = _with_user_body({"type": "object"})
        candidate = copy.deepcopy(base)
        candidate["paths"]["/users"]["post"]["requestBody"]["content"] = {
            "application/xml": {"schema": {"type": "object"}}
        }
        report = compare_openapi(base, candidate)
        self.assertIn(("media_type_removed", True), _kinds(report))
        self.assertIn(("media_type_added", False), _kinds(report))


class TestResponses(unittest.TestCase):
    def _op(self, responses):
        return _doc({"/users": {"get": {"responses": responses}}})

    def test_removed_status_code_is_breaking(self):
        base = self._op({"200": {"description": "ok"}, "404": {"description": "missing"}})
        report = compare_openapi(base, self._op({"200": {"description": "ok"}}))
        change = _find(report, "status_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.where, "response 404")

    def test_added_status_code_is_non_breaking(self):
        base = self._op({"200": {"description": "ok"}})
        report = compare_openapi(base, self._op({"200": {"description": "ok"}, "404": {"description": "missing"}}))
        self.assertEqual(_kinds(report), [("status_added", False)])

    def test_added_response_property_is_non_breaking(self):
        base = _with_user_body({"type": "object"}, {"type": "object", "properties": {"id": {"type": "string"}}})
        candidate = _with_user_body(
            {"type": "object"},
            {"type": "object", "properties": {"id": {"type": "string"}, "email": {"type": "string"}}},
        )
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [("field_added", False)])

    def test_added_required_response_property_is_non_breaking(self):
        base = _with_user_body({"type": "object"}, {"type": "object", "properties": {"id": {"type": "string"}}})
        candidate = _with_user_body(
            {"type": "object"},
            {"type": "object", "properties": {"id": {"type": "string"}, "email": {"type": "string"}},
             "required": ["email"]},
        )
        self.assertFalse(compare_openapi(base, candidate).has_breaking_changes)

    def test_removed_response_property_is_breaking(self):
        base = _with_user_body({"type": "object"}, {"type": "object", "properties": {"id": {"type": "string"}, "email": {"type": "string"}}})
        candidate = _with_user_body({"type": "object"}, {"type": "object", "properties": {"id": {"type": "string"}}})
        change = _find(compare_openapi(base, candidate), "field_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.where, "response 200 application/json field email")

    def test_response_property_becoming_optional_is_breaking(self):
        base = _with_user_body({"type": "object"}, {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]})
        candidate = _with_user_body({"type": "object"}, {"type": "object", "properties": {"id": {"type": "string"}}})
        self.assertEqual(_kinds(compare_openapi(base, candidate)), [("field_optional", True)])

    def test_narrowed_response_enum_is_breaking(self):
        base = _with_user_body({"type": "object"}, {"type": "object", "properties": {"state": {"type": "string", "enum": ["a", "b", "c"]}}})
        candidate = _with_user_body({"type": "object"}, {"type": "object", "properties": {"state": {"type": "string", "enum": ["a", "b"]}}})
        change = _find(compare_openapi(base, candidate), "enum_narrowed")
        self.assertTrue(change.breaking)
        self.assertIn("'c'", change.message)

    def test_response_enum_added_where_none_is_breaking(self):
        base = _with_user_body({"type": "object"}, {"type": "object", "properties": {"state": {"type": "string"}}})
        candidate = _with_user_body({"type": "object"}, {"type": "object", "properties": {"state": {"type": "string", "enum": ["a"]}}})
        self.assertTrue(_find(compare_openapi(base, candidate), "enum_narrowed").breaking)

    def test_widened_response_enum_is_non_breaking(self):
        base = _with_user_body({"type": "object"}, {"type": "object", "properties": {"state": {"type": "string", "enum": ["a"]}}})
        candidate = _with_user_body({"type": "object"}, {"type": "object", "properties": {"state": {"type": "string", "enum": ["a", "b"]}}})
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [("enum_widened", False)])


class TestRequestSchemaFields(unittest.TestCase):
    BASE_SCHEMA = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "role": {"type": "string", "enum": ["admin", "user", "guest"]},
        },
        "required": ["name"],
    }

    def test_request_enum_gained_value_is_non_breaking(self):
        candidate_schema = copy.deepcopy(self.BASE_SCHEMA)
        candidate_schema["properties"]["role"]["enum"].append("owner")
        report = compare_openapi(_with_user_body(self.BASE_SCHEMA), _with_user_body(candidate_schema))
        self.assertEqual(_kinds(report), [("enum_widened", False)])
        self.assertIn("'owner'", report.changes[0].message)

    def test_request_enum_removed_altogether_is_non_breaking(self):
        candidate_schema = copy.deepcopy(self.BASE_SCHEMA)
        del candidate_schema["properties"]["role"]["enum"]
        report = compare_openapi(_with_user_body(self.BASE_SCHEMA), _with_user_body(candidate_schema))
        self.assertEqual(_kinds(report), [("enum_widened", False)])

    def test_request_enum_value_removed_is_breaking(self):
        candidate_schema = copy.deepcopy(self.BASE_SCHEMA)
        candidate_schema["properties"]["role"]["enum"].remove("guest")
        report = compare_openapi(_with_user_body(self.BASE_SCHEMA), _with_user_body(candidate_schema))
        self.assertEqual(_kinds(report), [("enum_narrowed", True)])

    def test_request_enum_added_where_none_is_breaking(self):
        candidate_schema = copy.deepcopy(self.BASE_SCHEMA)
        candidate_schema["properties"]["name"]["enum"] = ["alice", "bob"]
        report = compare_openapi(_with_user_body(self.BASE_SCHEMA), _with_user_body(candidate_schema))
        self.assertEqual(_kinds(report), [("enum_narrowed", True)])

    def test_newly_required_request_field_is_breaking(self):
        candidate_schema = copy.deepcopy(self.BASE_SCHEMA)
        candidate_schema["properties"]["email"] = {"type": "string"}
        candidate_schema["required"] = ["name", "email"]
        report = compare_openapi(_with_user_body(self.BASE_SCHEMA), _with_user_body(candidate_schema))
        change = _find(report, "field_added")
        self.assertTrue(change.breaking)
        self.assertEqual(change.where, "request body application/json field email")

    def test_existing_optional_field_becoming_required_is_breaking(self):
        candidate_schema = copy.deepcopy(self.BASE_SCHEMA)
        candidate_schema["required"] = ["name", "role"]
        report = compare_openapi(_with_user_body(self.BASE_SCHEMA), _with_user_body(candidate_schema))
        self.assertEqual(_kinds(report), [("field_required", True)])

    def test_request_field_becoming_optional_is_non_breaking(self):
        candidate_schema = copy.deepcopy(self.BASE_SCHEMA)
        candidate_schema["required"] = []
        report = compare_openapi(_with_user_body(self.BASE_SCHEMA), _with_user_body(candidate_schema))
        self.assertEqual(_kinds(report), [("field_optional", False)])

    def test_additive_optional_request_field_is_non_breaking(self):
        candidate_schema = copy.deepcopy(self.BASE_SCHEMA)
        candidate_schema["properties"]["nickname"] = {"type": "string"}
        report = compare_openapi(_with_user_body(self.BASE_SCHEMA), _with_user_body(candidate_schema))
        self.assertEqual(_kinds(report), [("field_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_request_field_is_non_breaking(self):
        candidate_schema = copy.deepcopy(self.BASE_SCHEMA)
        del candidate_schema["properties"]["role"]
        report = compare_openapi(_with_user_body(self.BASE_SCHEMA), _with_user_body(candidate_schema))
        self.assertEqual(_kinds(report), [("field_removed", False)])

    def test_request_field_type_change_is_breaking(self):
        candidate_schema = copy.deepcopy(self.BASE_SCHEMA)
        candidate_schema["properties"]["name"]["type"] = "integer"
        report = compare_openapi(_with_user_body(self.BASE_SCHEMA), _with_user_body(candidate_schema))
        self.assertEqual(_kinds(report), [("type_changed", True)])


class TestNestedSchemas(unittest.TestCase):
    def _nested(self, address):
        return {
            "type": "object",
            "properties": {"address": address},
            "required": ["address"],
        }

    def test_newly_required_field_in_nested_object_is_breaking(self):
        base_address = {"type": "object", "properties": {"zip": {"type": "string"}}}
        cand_address = {"type": "object", "properties": {"zip": {"type": "string"}, "country": {"type": "string"}}, "required": ["country"]}
        report = compare_openapi(
            _with_user_body(self._nested(base_address)),
            _with_user_body(self._nested(cand_address)),
        )
        change = _find(report, "field_added")
        self.assertTrue(change.breaking)
        self.assertEqual(change.where, "request body application/json field address.country")

    def test_narrowed_enum_in_nested_object_is_breaking(self):
        base_address = {"type": "object", "properties": {"kind": {"type": "string", "enum": ["home", "work"]}}}
        cand_address = {"type": "object", "properties": {"kind": {"type": "string", "enum": ["home"]}}}
        report = compare_openapi(
            _with_user_body(self._nested(base_address)),
            _with_user_body(self._nested(cand_address)),
        )
        change = _find(report, "enum_narrowed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.where, "request body application/json field address.kind")

    def test_removed_field_in_nested_response_object_is_breaking(self):
        base_resp = {"type": "object", "properties": {"owner": {"type": "object", "properties": {"id": {"type": "string"}, "name": {"type": "string"}}}}}
        cand_resp = {"type": "object", "properties": {"owner": {"type": "object", "properties": {"id": {"type": "string"}}}}}
        report = compare_openapi(
            _with_user_body({"type": "object"}, base_resp),
            _with_user_body({"type": "object"}, cand_resp),
        )
        change = _find(report, "field_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.where, "response 200 application/json field owner.name")

    def test_array_item_schema_is_compared(self):
        base_resp = {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "string"}}}}
        cand_resp = {"type": "array", "items": {"type": "object", "properties": {}}}
        report = compare_openapi(
            _with_user_body({"type": "object"}, base_resp),
            _with_user_body({"type": "object"}, cand_resp),
        )
        change = _find(report, "field_removed")
        self.assertEqual(change.where, "response 200 application/json field []" + ".id")

    def test_ref_schemas_are_resolved_in_both_documents(self):
        components = {
            "schemas": {
                "User": {"type": "object", "properties": {"id": {"type": "string"}, "role": {"type": "string", "enum": ["a", "b"]}}},
            }
        }
        base = _doc(
            {"/users": {"post": {"requestBody": _json_body({"$ref": "#/components/schemas/User"}, required=True),
                                  "responses": _ok({"type": "object"})}}},
            components=copy.deepcopy(components),
        )
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["User"]["properties"]["role"]["enum"] = ["a"]
        report = compare_openapi(base, candidate)
        change = _find(report, "enum_narrowed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.where, "request body application/json field role")

    def test_recursive_ref_schema_terminates(self):
        node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        base = _doc(
            {"/n": {"post": {"requestBody": _json_body({"$ref": "#/components/schemas/Node"}, required=True),
                              "responses": _ok({"type": "object"})}}},
            components={"schemas": {"Node": node}},
        )
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [("field_added", False)])


if __name__ == "__main__":
    unittest.main()
