import copy
import json
import unittest

from repo_ready.openapi_diff_d26o7b_189 import (
    BREAKING_KINDS,
    CHANGE_KINDS,
    HTTP_METHODS,
    NON_BREAKING_KINDS,
    ApiChange,
    ApiDiffReport,
    compare_openapi,
)


def _spec(paths, components=None):
    doc = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths}
    if components is not None:
        doc["components"] = components
    return doc


def _json_body(schema, required=None):
    body = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        body["required"] = required
    return body


def _ok(schema):
    return {"200": {"description": "ok", "content": {"application/json": {"schema": schema}}}}


def _run(base, cand):
    return compare_openapi(base, cand)


def _pairs(report):
    return [(change.kind, change.breaking) for change in report.changes]


def _single(base, cand):
    report = compare_openapi(base, cand)
    if len(report.changes) != 1:
        raise AssertionError(f"expected one change, got {report.to_dict()}")
    return report.changes[0]


class TestRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        base = _spec({"/a": {"get": {}}, "/b": {"get": {}}})
        cand = _spec({"/a": {"get": {}}})
        change = _single(base, cand)
        self.assertEqual(change.kind, "path_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.path, "/b")

    def test_removed_operation_is_breaking(self):
        base = _spec({"/a": {"get": {}, "post": {}}})
        cand = _spec({"/a": {"get": {}}})
        change = _single(base, cand)
        self.assertEqual(change.kind, "operation_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.method, "post")

    def test_removed_status_code_is_breaking(self):
        base = _spec({"/a": {"get": {"responses": {"200": {"description": "ok"}, "404": {"description": "nf"}}}}})
        cand = _spec({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        change = _single(base, cand)
        self.assertEqual(change.kind, "response_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.status, "404")

    def test_removed_response_property_is_breaking(self):
        base = _spec({"/a": {"get": {"responses": _ok({"type": "object", "properties": {"id": {"type": "string"}, "name": {"type": "string"}}})}}})
        cand = _spec({"/a": {"get": {"responses": _ok({"type": "object", "properties": {"id": {"type": "string"}}})}}})
        change = _single(base, cand)
        self.assertEqual(change.kind, "response_field_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "application/json#name")
        self.assertEqual(change.status, "200")

    def test_removed_response_media_type_is_breaking(self):
        base = _spec({"/a": {"get": {"responses": {"200": {"description": "ok", "content": {
            "application/json": {"schema": {"type": "object"}},
            "application/xml": {"schema": {"type": "object"}},
        }}}}}})
        cand = _spec({"/a": {"get": {"responses": {"200": {"description": "ok", "content": {
            "application/json": {"schema": {"type": "object"}},
        }}}}}})
        change = _single(base, cand)
        self.assertEqual(change.kind, "response_media_type_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "application/xml")

    def test_removed_request_media_type_is_breaking(self):
        base = _spec({"/a": {"post": {"requestBody": {"content": {
            "application/json": {"schema": {"type": "object"}},
            "application/xml": {"schema": {"type": "object"}},
        }}}}})
        cand = _spec({"/a": {"post": {"requestBody": {"content": {
            "application/json": {"schema": {"type": "object"}},
        }}}}})
        change = _single(base, cand)
        self.assertEqual(change.kind, "request_media_type_removed")
        self.assertTrue(change.breaking)


class TestParameters(unittest.TestCase):
    def _with_param(self, param):
        return _spec({"/users": {"get": {"parameters": [param] if param else []}}})

    def test_new_required_query_param_is_breaking(self):
        change = _single(
            self._with_param(None),
            self._with_param({"name": "page", "in": "query", "required": True}),
        )
        self.assertEqual(change.kind, "required_parameter_added")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "query:page")

    def test_new_optional_param_is_non_breaking(self):
        change = _single(
            self._with_param(None),
            self._with_param({"name": "page", "in": "query"}),
        )
        self.assertEqual(change.kind, "parameter_added")
        self.assertFalse(change.breaking)

    def test_optional_param_became_required_is_breaking(self):
        change = _single(
            self._with_param({"name": "page", "in": "query"}),
            self._with_param({"name": "page", "in": "query", "required": True}),
        )
        self.assertEqual(change.kind, "parameter_became_required")
        self.assertTrue(change.breaking)

    def test_parameter_became_optional_is_non_breaking(self):
        change = _single(
            self._with_param({"name": "page", "in": "query", "required": True}),
            self._with_param({"name": "page", "in": "query"}),
        )
        self.assertEqual(change.kind, "parameter_became_optional")
        self.assertFalse(change.breaking)

    def test_removed_parameter_is_non_breaking(self):
        change = _single(
            self._with_param({"name": "page", "in": "query"}),
            self._with_param(None),
        )
        self.assertEqual(change.kind, "parameter_removed")
        self.assertFalse(change.breaking)

    def test_new_path_level_path_parameter_is_breaking(self):
        base = _spec({"/users/{id}": {"get": {}}})
        cand = _spec({"/users/{id}": {"parameters": [{"name": "id", "in": "path"}], "get": {}}})
        change = _single(base, cand)
        self.assertEqual(change.kind, "required_parameter_added")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "path:id")

    def test_path_level_parameter_reaches_each_operation(self):
        base = _spec({"/u": {"get": {}, "post": {}}})
        cand = _spec({"/u": {"parameters": [{"name": "tenant", "in": "header", "required": True}],
                             "get": {}, "post": {}}})
        report = _run(base, cand)
        self.assertEqual(sorted(c.method for c in report.changes), ["get", "post"])
        self.assertTrue(all(c.breaking for c in report.changes))

    def test_parameter_ref_is_resolved(self):
        components = {"parameters": {"Limit": {"name": "limit", "in": "query"}}}
        base = _spec({"/a": {"get": {"parameters": [{"$ref": "#/components/parameters/Limit"}]}}}, components)
        cand = _spec(
            {"/a": {"get": {"parameters": [{"$ref": "#/components/parameters/Limit"}]}}},
            {"parameters": {"Limit": {"name": "limit", "in": "query", "required": True}}},
        )
        change = _single(base, cand)
        self.assertEqual(change.kind, "parameter_became_required")
        self.assertTrue(change.breaking)

    def test_enum_added_to_parameter_that_had_none_is_breaking(self):
        change = _single(
            self._with_param({"name": "sort", "in": "query", "schema": {"type": "string"}}),
            self._with_param({"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc", "desc"]}}),
        )
        self.assertEqual(change.kind, "enum_narrowed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "query:sort")

    def test_parameter_type_change_is_breaking(self):
        change = _single(
            self._with_param({"name": "n", "in": "query", "schema": {"type": "integer"}}),
            self._with_param({"name": "n", "in": "query", "schema": {"type": "string"}}),
        )
        self.assertEqual(change.kind, "type_changed")
        self.assertTrue(change.breaking)


class TestRequestBody(unittest.TestCase):
    def _op(self, body):
        return _spec({"/pets": {"post": {"requestBody": body} if body is not None else {}}})

    def test_request_body_added_required_is_breaking(self):
        change = _single(self._op(None), self._op(_json_body({"type": "object"}, required=True)))
        self.assertEqual(change.kind, "request_body_required_added")
        self.assertTrue(change.breaking)

    def test_request_body_added_optional_is_non_breaking(self):
        change = _single(self._op(None), self._op(_json_body({"type": "object"})))
        self.assertEqual(change.kind, "request_body_added")
        self.assertFalse(change.breaking)

    def test_request_body_removed_is_non_breaking(self):
        change = _single(self._op(_json_body({"type": "object"})), self._op(None))
        self.assertEqual(change.kind, "request_body_removed")
        self.assertFalse(change.breaking)

    def test_request_body_became_required_is_breaking(self):
        change = _single(
            self._op(_json_body({"type": "object"}, required=False)),
            self._op(_json_body({"type": "object"}, required=True)),
        )
        self.assertEqual(change.kind, "request_body_became_required")
        self.assertTrue(change.breaking)

    def test_request_body_became_optional_is_non_breaking(self):
        change = _single(
            self._op(_json_body({"type": "object"}, required=True)),
            self._op(_json_body({"type": "object"}, required=False)),
        )
        self.assertEqual(change.kind, "request_body_became_optional")
        self.assertFalse(change.breaking)


class TestAdditiveChanges(unittest.TestCase):
    def test_added_path_is_non_breaking(self):
        change = _single(_spec({"/a": {"get": {}}}), _spec({"/a": {"get": {}}, "/b": {"get": {}}}))
        self.assertEqual(change.kind, "path_added")
        self.assertFalse(change.breaking)
        self.assertEqual(change.path, "/b")

    def test_added_method_is_non_breaking(self):
        change = _single(_spec({"/a": {"get": {}}}), _spec({"/a": {"get": {}, "delete": {}}}))
        self.assertEqual(change.kind, "operation_added")
        self.assertFalse(change.breaking)
        self.assertEqual(change.method, "delete")

    def test_added_status_code_is_non_breaking(self):
        base = _spec({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        cand = _spec({"/a": {"get": {"responses": {"200": {"description": "ok"}, "202": {"description": "accepted"}}}}})
        change = _single(base, cand)
        self.assertEqual(change.kind, "response_added")
        self.assertFalse(change.breaking)
        self.assertEqual(change.status, "202")

    def test_added_response_property_is_non_breaking(self):
        base = _spec({"/a": {"get": {"responses": _ok({"type": "object", "properties": {"id": {"type": "string"}}})}}})
        cand = _spec({"/a": {"get": {"responses": _ok({"type": "object", "properties": {
            "id": {"type": "string"}, "created": {"type": "string"}}})}}})
        change = _single(base, cand)
        self.assertEqual(change.kind, "response_field_added")
        self.assertFalse(change.breaking)
        self.assertEqual(change.target, "application/json#created")

    def test_response_property_became_required_is_non_breaking(self):
        base = _spec({"/a": {"get": {"responses": _ok({"type": "object", "properties": {"id": {"type": "string"}}})}}})
        cand = _spec({"/a": {"get": {"responses": _ok({"type": "object", "properties": {"id": {"type": "string"}},
                                                        "required": ["id"]})}}})
        change = _single(base, cand)
        self.assertEqual(change.kind, "response_field_became_required")
        self.assertFalse(change.breaking)

    def test_response_property_became_optional_is_breaking(self):
        base = _spec({"/a": {"get": {"responses": _ok({"type": "object", "properties": {"id": {"type": "string"}},
                                                        "required": ["id"]})}}})
        cand = _spec({"/a": {"get": {"responses": _ok({"type": "object", "properties": {"id": {"type": "string"}}})}}})
        change = _single(base, cand)
        self.assertEqual(change.kind, "response_field_became_optional")
        self.assertTrue(change.breaking)


class TestRequestFields(unittest.TestCase):
    def _post(self, schema):
        return _spec({"/pets": {"post": {"requestBody": _json_body(schema)}}})

    def test_additive_optional_request_field_is_non_breaking(self):
        base = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = self._post({"type": "object", "properties": {"name": {"type": "string"},
                                                            "tag": {"type": "string"}}})
        change = _single(base, cand)
        self.assertEqual(change.kind, "request_field_added")
        self.assertFalse(change.breaking)
        self.assertEqual(change.target, "application/json#tag")

    def test_newly_required_request_field_is_breaking(self):
        base = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = self._post({"type": "object", "properties": {"name": {"type": "string"},
                                                            "tag": {"type": "string"}},
                           "required": ["tag"]})
        change = _single(base, cand)
        self.assertEqual(change.kind, "request_field_required_added")
        self.assertTrue(change.breaking)

    def test_request_field_became_required_is_breaking(self):
        base = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = self._post({"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]})
        change = _single(base, cand)
        self.assertEqual(change.kind, "request_field_became_required")
        self.assertTrue(change.breaking)

    def test_request_field_became_optional_is_non_breaking(self):
        base = self._post({"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]})
        cand = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        change = _single(base, cand)
        self.assertEqual(change.kind, "request_field_became_optional")
        self.assertFalse(change.breaking)

    def test_removed_request_field_is_non_breaking(self):
        base = self._post({"type": "object", "properties": {"name": {"type": "string"}, "tag": {"type": "string"}}})
        cand = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        change = _single(base, cand)
        self.assertEqual(change.kind, "request_field_removed")
        self.assertFalse(change.breaking)

    def test_request_field_type_change_is_breaking(self):
        base = self._post({"type": "object", "properties": {"age": {"type": "integer"}}})
        cand = self._post({"type": "object", "properties": {"age": {"type": "string"}}})
        change = _single(base, cand)
        self.assertEqual(change.kind, "type_changed")
        self.assertTrue(change.breaking)


class TestEnums(unittest.TestCase):
    def _req(self, schema):
        return _spec({"/o": {"post": {"requestBody": _json_body({"type": "object", "properties": {"state": schema}})}}})

    def _resp(self, schema):
        return _spec({"/o": {"get": {"responses": _ok({"type": "object", "properties": {"state": schema}})}}})

    def test_request_enum_gained_value_is_non_breaking(self):
        change = _single(
            self._req({"type": "string", "enum": ["open", "closed"]}),
            self._req({"type": "string", "enum": ["open", "closed", "paused"]}),
        )
        self.assertEqual(change.kind, "enum_widened")
        self.assertFalse(change.breaking)

    def test_request_enum_removed_altogether_is_non_breaking(self):
        change = _single(
            self._req({"type": "string", "enum": ["open", "closed"]}),
            self._req({"type": "string"}),
        )
        self.assertEqual(change.kind, "enum_removed")
        self.assertFalse(change.breaking)

    def test_enum_added_to_request_field_that_had_none_is_breaking(self):
        change = _single(
            self._req({"type": "string"}),
            self._req({"type": "string", "enum": ["open", "closed"]}),
        )
        self.assertEqual(change.kind, "enum_narrowed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "application/json#state")

    def test_request_enum_narrowed_is_breaking(self):
        change = _single(
            self._req({"type": "string", "enum": ["open", "closed", "paused"]}),
            self._req({"type": "string", "enum": ["open", "closed"]}),
        )
        self.assertEqual(change.kind, "enum_narrowed")
        self.assertTrue(change.breaking)

    def test_response_enum_narrowed_is_breaking(self):
        change = _single(
            self._resp({"type": "string", "enum": ["open", "closed", "paused"]}),
            self._resp({"type": "string", "enum": ["open", "closed"]}),
        )
        self.assertEqual(change.kind, "enum_narrowed")
        self.assertTrue(change.breaking)

    def test_response_enum_widened_is_non_breaking(self):
        change = _single(
            self._resp({"type": "string", "enum": ["open"]}),
            self._resp({"type": "string", "enum": ["open", "closed"]}),
        )
        self.assertEqual(change.kind, "enum_widened")
        self.assertFalse(change.breaking)

    def test_response_enum_removed_altogether_is_non_breaking(self):
        change = _single(
            self._resp({"type": "string", "enum": ["open"]}),
            self._resp({"type": "string"}),
        )
        self.assertEqual(change.kind, "enum_removed")
        self.assertFalse(change.breaking)

    def test_enum_values_compared_by_value_not_order(self):
        report = _run(
            self._req({"type": "string", "enum": ["a", "b"]}),
            self._req({"type": "string", "enum": ["b", "a"]}),
        )
        self.assertEqual(report.changes, ())


class TestNestedSchemas(unittest.TestCase):
    def _post(self, schema):
        return _spec({"/o": {"post": {"requestBody": _json_body(schema)}}})

    def test_nested_new_required_field_is_breaking(self):
        base = self._post({"type": "object", "properties": {"address": {
            "type": "object", "properties": {"city": {"type": "string"}}}}})
        cand = self._post({"type": "object", "properties": {"address": {
            "type": "object", "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
            "required": ["zip"]}}})
        change = _single(base, cand)
        self.assertEqual(change.kind, "request_field_required_added")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "application/json#address.zip")

    def test_nested_array_item_field_removed_in_response_is_breaking(self):
        base = _spec({"/o": {"get": {"responses": _ok({"type": "array", "items": {
            "type": "object", "properties": {"id": {"type": "string"}, "email": {"type": "string"}}}})}}})
        cand = _spec({"/o": {"get": {"responses": _ok({"type": "array", "items": {
            "type": "object", "properties": {"id": {"type": "string"}}}})}}})
        change = _single(base, cand)
        self.assertEqual(change.kind, "response_field_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "application/json#[].email")

    def test_nested_type_change_is_breaking(self):
        base = self._post({"type": "object", "properties": {"geo": {"type": "object", "properties": {
            "lat": {"type": "number"}}}}})
        cand = self._post({"type": "object", "properties": {"geo": {"type": "object", "properties": {
            "lat": {"type": "string"}}}}})
        change = _single(base, cand)
        self.assertEqual(change.kind, "type_changed")
        self.assertEqual(change.target, "application/json#geo.lat")

    def test_ref_schemas_are_resolved_on_both_sides(self):
        base = _spec({"/o": {"post": {"requestBody": _json_body({"$ref": "#/components/schemas/Pet"})}}},
                     {"schemas": {"Pet": {"type": "object", "properties": {"name": {"type": "string"}}}}})
        cand = _spec({"/o": {"post": {"requestBody": _json_body({"$ref": "#/components/schemas/Pet"})}}},
                     {"schemas": {"Pet": {"type": "object", "properties": {"name": {"type": "string"},
                                                                            "age": {"type": "integer"}},
                                          "required": ["age"]}}})
        change = _single(base, cand)
        self.assertEqual(change.kind, "request_field_required_added")
        self.assertEqual(change.target, "application/json#age")

    def test_recursive_schema_terminates_and_reports_nested_change(self):
        node = {"type": "object", "properties": {"value": {"type": "string"},
                                                 "child": {"$ref": "#/components/schemas/Node"}}}
        base = _spec({"/n": {"get": {"responses": _ok({"$ref": "#/components/schemas/Node"})}}},
                     {"schemas": {"Node": copy.deepcopy(node)}})
        changed = copy.deepcopy(node)
        del changed["properties"]["value"]
        cand = _spec({"/n": {"get": {"responses": _ok({"$ref": "#/components/schemas/Node"})}}},
                     {"schemas": {"Node": changed}})
        change = _single(base, cand)
        self.assertEqual(change.kind, "response_field_removed")
        self.assertEqual(change.target, "application/json#value")

    def test_allof_members_are_merged(self):
        base = self._post({"allOf": [{"type": "object", "properties": {"a": {"type": "string"}}},
                                     {"properties": {"b": {"type": "string"}}}]})
        cand = self._post({"allOf": [{"type": "object", "properties": {"a": {"type": "string"}}},
                                     {"properties": {"b": {"type": "string"}}, "required": ["b"]}]})
        change = _single(base, cand)
        self.assertEqual(change.kind, "request_field_became_required")
        self.assertEqual(change.target, "application/json#b")


class TestReportContract(unittest.TestCase):
    def setUp(self):
        base_pets = {"type": "array", "items": {"type": "object", "properties": {
            "id": {"type": "string"}, "name": {"type": "string"}}}}
        cand_pets = {"type": "array", "items": {"type": "object", "properties": {
            "id": {"type": "string"}, "tag": {"type": "string"}}}}
        self.base = _spec({
            "/pets": {"get": {"responses": _ok(base_pets)}, "delete": {}},
            "/old": {"get": {}},
        })
        self.cand = _spec({
            "/pets": {
                "parameters": [{"name": "tenant", "in": "header", "required": True}],
                "get": {"responses": _ok(cand_pets)},
                "post": {},
            },
            "/new": {"get": {}},
        })

    def test_identical_documents_have_no_changes(self):
        report = _run(self.base, self.base)
        self.assertEqual(report.changes, ())
        self.assertIs(report.has_breaking_changes, False)

    def test_changes_are_sorted_by_path_method_status_then_kind(self):
        report = _run(self.base, self.cand)
        paths = [c.path for c in report.changes]
        self.assertEqual(paths, sorted(paths))
        pets = [(c.method, c.status) for c in report.changes if c.path == "/pets"]
        self.assertEqual(pets, sorted(pets, key=lambda m: (HTTP_METHODS.index(m[0]) if m[0] else -1, m[1] or "")))

    def test_report_is_independent_of_key_order(self):
        reordered = dict(self.cand)
        reordered["paths"] = dict(reversed(list(self.cand["paths"].items())))
        self.assertEqual(_run(self.base, self.cand).changes, _run(self.base, reordered).changes)

    def test_gate_is_true_when_any_change_is_breaking(self):
        report = _run(self.base, self.cand)
        self.assertIs(report.has_breaking_changes, True)
        self.assertTrue(all(c.breaking for c in report.breaking_changes))
        self.assertEqual(len(report.breaking_changes) + len(report.non_breaking_changes), len(report.changes))

    def test_gate_is_false_when_only_additive_changes(self):
        additive = copy.deepcopy(self.base)
        additive["paths"]["/new"] = {"get": {}}
        report = _run(self.base, additive)
        self.assertEqual(_pairs(report), [("path_added", False)])
        self.assertIs(report.has_breaking_changes, False)

    def test_to_dict_reports_gate_and_changes(self):
        data = _run(self.base, self.cand).to_dict()
        self.assertIs(data["has_breaking_changes"], True)
        self.assertEqual(len(data["changes"]), len(_run(self.base, self.cand).changes))
        self.assertEqual(set(data["changes"][0]), {"kind", "breaking", "location", "path", "method",
                                                   "status", "target", "message"})

    def test_kind_tables_cover_every_kind_once(self):
        self.assertEqual(len(CHANGE_KINDS), len(set(CHANGE_KINDS)))
        self.assertEqual(set(BREAKING_KINDS) & set(NON_BREAKING_KINDS), set())
        self.assertIsInstance(compare_openapi(self.base, self.cand), ApiDiffReport)
        self.assertIsInstance(compare_openapi(self.base, self.cand).changes[0], ApiChange)

    def test_json_text_input_is_accepted(self):
        report = compare_openapi(json.dumps(self.base), json.dumps(self.cand))
        self.assertEqual(report.changes, _run(self.base, self.cand).changes)


class TestInputErrors(unittest.TestCase):
    def test_invalid_json_text_raises_value_error(self):
        with self.assertRaises(ValueError):
            compare_openapi("{not json", _spec({}))

    def test_non_mapping_json_raises_value_error(self):
        with self.assertRaises(ValueError):
            compare_openapi("[1, 2]", _spec({}))

    def test_other_argument_types_raise_type_error(self):
        with self.assertRaises(TypeError):
            compare_openapi(42, _spec({}))

    def test_external_ref_is_rejected(self):
        base = _spec({"/a": {"get": {"responses": _ok({"$ref": "other.yaml#/Pet"})}}})
        with self.assertRaises(ValueError):
            compare_openapi(base, base)

    def test_unresolvable_ref_is_rejected(self):
        base = _spec({"/a": {"get": {"responses": _ok({"$ref": "#/components/schemas/Missing"})}}})
        with self.assertRaises(ValueError):
            compare_openapi(base, base)


if __name__ == "__main__":
    unittest.main()
