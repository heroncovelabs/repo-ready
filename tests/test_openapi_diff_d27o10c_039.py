import copy
import unittest

from repo_ready.openapi_diff_d27o10c_039 import ChangeRecord, DiffReport, compare_openapi


def doc(paths=None, **extra):
    base = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths or {}}
    base.update(extra)
    return base


def op(parameters=None, body=None, responses=None):
    operation = {"responses": responses if responses is not None else {"200": {"description": "ok"}}}
    if parameters is not None:
        operation["parameters"] = parameters
    if body is not None:
        operation["requestBody"] = body
    return operation


def json_body(schema, required=None):
    body = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        body["required"] = required
    return body


def json_response(schema):
    return {"description": "ok", "content": {"application/json": {"schema": schema}}}


def kinds(report):
    return [(c.kind, c.breaking) for c in report.changes]


def only(report, kind):
    found = [c for c in report.changes if c.kind == kind]
    assert len(found) == 1, report.changes
    return found[0]


class RemovalTests(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        before = doc({"/a": {"get": op()}, "/b": {"get": op()}})
        after = doc({"/a": {"get": op()}})
        report = compare_openapi(before, after)
        self.assertEqual(kinds(report), [("path_removed", True)])
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(only(report, "path_removed").path, "/b")

    def test_removed_method_is_breaking(self):
        before = doc({"/a": {"get": op(), "delete": op()}})
        after = doc({"/a": {"get": op()}})
        report = compare_openapi(before, after)
        self.assertEqual(kinds(report), [("operation_removed", True)])
        self.assertEqual(only(report, "operation_removed").method, "delete")

    def test_removed_response_status_is_breaking(self):
        before = doc({"/a": {"get": op(responses={"200": {"description": "ok"}, "404": {"description": "no"}})}})
        after = doc({"/a": {"get": op(responses={"200": {"description": "ok"}})}})
        report = compare_openapi(before, after)
        self.assertEqual(kinds(report), [("response_removed", True)])
        self.assertEqual(only(report, "response_removed").target, "response:404")

    def test_added_path_method_and_status_are_non_breaking(self):
        before = doc({"/a": {"get": op()}})
        after = doc({
            "/a": {"get": op(responses={"200": {"description": "ok"}, "201": {"description": "c"}}),
                   "post": op()},
            "/b": {"get": op()},
        })
        report = compare_openapi(before, after)
        self.assertEqual(sorted(kinds(report)),
                         sorted([("path_added", False), ("operation_added", False), ("response_added", False)]))
        self.assertFalse(report.has_breaking_changes)

    def test_removed_media_type_is_breaking_and_added_is_not(self):
        before = doc({"/a": {"post": op(body=json_body({"type": "object"}))}})
        after = doc({"/a": {"post": op(body={"content": {"application/xml": {"schema": {"type": "object"}}}})}})
        report = compare_openapi(before, after)
        self.assertEqual(sorted(kinds(report)), [("media_type_added", False), ("media_type_removed", True)])


class ParameterTests(unittest.TestCase):
    def test_newly_required_param_is_breaking(self):
        before = doc({"/a": {"get": op(parameters=[])}})
        after = doc({"/a": {"get": op(parameters=[{"name": "q", "in": "query", "required": True, "schema": {"type": "string"}}])}})
        report = compare_openapi(before, after)
        self.assertEqual(kinds(report), [("parameter_added_required", True)])
        self.assertEqual(only(report, "parameter_added_required").target, "parameter:query:q")

    def test_optional_param_added_is_non_breaking(self):
        before = doc({"/a": {"get": op()}})
        after = doc({"/a": {"get": op(parameters=[{"name": "q", "in": "query", "schema": {"type": "string"}}])}})
        report = compare_openapi(before, after)
        self.assertEqual(kinds(report), [("parameter_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_existing_param_became_required_is_breaking(self):
        before = doc({"/a": {"get": op(parameters=[{"name": "q", "in": "query"}])}})
        after = doc({"/a": {"get": op(parameters=[{"name": "q", "in": "query", "required": True}])}})
        self.assertEqual(kinds(compare_openapi(before, after)), [("parameter_became_required", True)])

    def test_param_became_optional_is_non_breaking(self):
        before = doc({"/a": {"get": op(parameters=[{"name": "q", "in": "query", "required": True}])}})
        after = doc({"/a": {"get": op(parameters=[{"name": "q", "in": "query"}])}})
        self.assertEqual(kinds(compare_openapi(before, after)), [("parameter_became_optional", False)])

    def test_removed_param_is_non_breaking(self):
        before = doc({"/a": {"get": op(parameters=[{"name": "q", "in": "query"}])}})
        after = doc({"/a": {"get": op(parameters=[])}})
        self.assertEqual(kinds(compare_openapi(before, after)), [("parameter_removed", False)])

    def test_param_enum_added_where_none_is_breaking(self):
        before = doc({"/a": {"get": op(parameters=[{"name": "sort", "in": "query", "schema": {"type": "string"}}])}})
        after = doc({"/a": {"get": op(parameters=[{"name": "sort", "in": "query",
                                                  "schema": {"type": "string", "enum": ["asc", "desc"]}}])}})
        report = compare_openapi(before, after)
        self.assertEqual(kinds(report), [("enum_added", True)])
        self.assertEqual(only(report, "enum_added").target, "parameter:query:sort")

    def test_param_enum_narrowed_is_breaking(self):
        before = doc({"/a": {"get": op(parameters=[{"name": "s", "in": "query", "schema": {"enum": ["a", "b"]}}])}})
        after = doc({"/a": {"get": op(parameters=[{"name": "s", "in": "query", "schema": {"enum": ["a"]}}])}})
        self.assertEqual(kinds(compare_openapi(before, after)), [("enum_narrowed", True)])

    def test_path_level_param_and_ref_are_resolved(self):
        before = doc({"/a/{id}": {"parameters": [{"$ref": "#/components/parameters/Id"}], "get": op()}},
                     components={"parameters": {"Id": {"name": "id", "in": "path"}}})
        after = copy.deepcopy(before)
        after["paths"]["/a/{id}"]["get"]["parameters"] = [{"name": "id", "in": "path", "schema": {"type": "string"}}]
        self.assertEqual(compare_openapi(before, after).changes, ())


class RequestSchemaTests(unittest.TestCase):
    def schema_doc(self, schema):
        return doc({"/u": {"post": op(body=json_body(schema, required=True))}})

    def test_newly_required_request_field_is_breaking(self):
        before = self.schema_doc({"type": "object", "properties": {"name": {"type": "string"}}})
        after = self.schema_doc({"type": "object", "properties": {"name": {"type": "string"},
                                                                 "email": {"type": "string"}},
                                 "required": ["email"]})
        report = compare_openapi(before, after)
        self.assertEqual(kinds(report), [("field_added_required", True)])

    def test_additive_optional_field_is_non_breaking(self):
        before = self.schema_doc({"type": "object", "properties": {"name": {"type": "string"}}})
        after = self.schema_doc({"type": "object", "properties": {"name": {"type": "string"},
                                                                 "nickname": {"type": "string"}}})
        report = compare_openapi(before, after)
        self.assertEqual(kinds(report), [("field_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_existing_field_became_required_is_breaking(self):
        before = self.schema_doc({"type": "object", "properties": {"name": {"type": "string"}}})
        after = self.schema_doc({"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]})
        self.assertEqual(kinds(compare_openapi(before, after)), [("field_became_required", True)])

    def test_field_became_optional_is_non_breaking(self):
        before = self.schema_doc({"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]})
        after = self.schema_doc({"type": "object", "properties": {"name": {"type": "string"}}})
        self.assertEqual(kinds(compare_openapi(before, after)), [("field_became_optional", False)])

    def test_removed_request_field_is_non_breaking(self):
        before = self.schema_doc({"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}}})
        after = self.schema_doc({"type": "object", "properties": {"a": {"type": "string"}}})
        self.assertEqual(kinds(compare_openapi(before, after)), [("field_removed", False)])

    def test_request_enum_narrowed_is_breaking(self):
        before = self.schema_doc({"type": "object", "properties": {"s": {"type": "string", "enum": ["a", "b", "c"]}}})
        after = self.schema_doc({"type": "object", "properties": {"s": {"type": "string", "enum": ["a", "b"]}}})
        report = compare_openapi(before, after)
        self.assertEqual(kinds(report), [("enum_narrowed", True)])
        self.assertIn('["c"]', only(report, "enum_narrowed").detail)

    def test_request_enum_gained_value_is_non_breaking(self):
        before = self.schema_doc({"type": "object", "properties": {"s": {"type": "string", "enum": ["a"]}}})
        after = self.schema_doc({"type": "object", "properties": {"s": {"type": "string", "enum": ["a", "b"]}}})
        self.assertEqual(kinds(compare_openapi(before, after)), [("enum_widened", False)])

    def test_request_enum_removed_altogether_is_non_breaking(self):
        before = self.schema_doc({"type": "object", "properties": {"s": {"type": "string", "enum": ["a"]}}})
        after = self.schema_doc({"type": "object", "properties": {"s": {"type": "string"}}})
        self.assertEqual(kinds(compare_openapi(before, after)), [("enum_removed", False)])

    def test_request_field_enum_added_where_none_is_breaking(self):
        before = self.schema_doc({"type": "object", "properties": {"s": {"type": "string"}}})
        after = self.schema_doc({"type": "object", "properties": {"s": {"type": "string", "enum": ["a"]}}})
        self.assertEqual(kinds(compare_openapi(before, after)), [("enum_added", True)])

    def test_enum_values_compare_by_type(self):
        before = self.schema_doc({"type": "object", "properties": {"n": {"enum": [1]}}})
        after = self.schema_doc({"type": "object", "properties": {"n": {"enum": [True]}}})
        self.assertEqual(sorted(kinds(compare_openapi(before, after))),
                         [("enum_narrowed", True), ("enum_widened", False)])

    def test_request_body_became_required_is_breaking(self):
        before = doc({"/u": {"post": op(body=json_body({"type": "object"}, required=False))}})
        after = doc({"/u": {"post": op(body=json_body({"type": "object"}, required=True))}})
        self.assertEqual(kinds(compare_openapi(before, after)), [("request_body_became_required", True)])

    def test_request_body_became_optional_is_non_breaking(self):
        before = doc({"/u": {"post": op(body=json_body({"type": "object"}, required=True))}})
        after = doc({"/u": {"post": op(body=json_body({"type": "object"}))}})
        self.assertEqual(kinds(compare_openapi(before, after)), [("request_body_became_optional", False)])

    def test_request_body_added_required_is_breaking_and_added_optional_is_not(self):
        base = doc({"/u": {"post": op()}})
        required = doc({"/u": {"post": op(body=json_body({"type": "object"}, required=True))}})
        optional = doc({"/u": {"post": op(body=json_body({"type": "object"}))}})
        self.assertEqual(kinds(compare_openapi(base, required)), [("request_body_added_required", True)])
        self.assertEqual(kinds(compare_openapi(base, optional)), [("request_body_added", False)])

    def test_request_body_removed_is_non_breaking(self):
        before = doc({"/u": {"post": op(body=json_body({"type": "object"}))}})
        after = doc({"/u": {"post": op()}})
        self.assertEqual(kinds(compare_openapi(before, after)), [("request_body_removed", False)])


class ResponseSchemaTests(unittest.TestCase):
    def resp_doc(self, schema):
        return doc({"/u": {"get": op(responses={"200": json_response(schema)})}})

    def test_removed_response_property_is_breaking(self):
        before = self.resp_doc({"type": "object", "properties": {"id": {"type": "string"}, "name": {"type": "string"}}})
        after = self.resp_doc({"type": "object", "properties": {"id": {"type": "string"}}})
        report = compare_openapi(before, after)
        self.assertEqual(kinds(report), [("response_property_removed", True)])
        self.assertEqual(only(report, "response_property_removed").target, "response:200[application/json].name")

    def test_added_response_property_is_non_breaking(self):
        before = self.resp_doc({"type": "object", "properties": {"id": {"type": "string"}}})
        after = self.resp_doc({"type": "object", "properties": {"id": {"type": "string"}, "extra": {"type": "string"}}})
        self.assertEqual(kinds(compare_openapi(before, after)), [("response_property_added", False)])

    def test_response_enum_narrowed_is_breaking(self):
        before = self.resp_doc({"type": "object", "properties": {"s": {"enum": ["a", "b"]}}})
        after = self.resp_doc({"type": "object", "properties": {"s": {"enum": ["a"]}}})
        self.assertEqual(kinds(compare_openapi(before, after)), [("enum_narrowed", True)])

    def test_response_enum_added_where_none_is_breaking(self):
        before = self.resp_doc({"type": "object", "properties": {"s": {"type": "string"}}})
        after = self.resp_doc({"type": "object", "properties": {"s": {"type": "string", "enum": ["a"]}}})
        self.assertEqual(kinds(compare_openapi(before, after)), [("enum_added", True)])

    def test_response_enum_gained_value_is_non_breaking(self):
        before = self.resp_doc({"type": "string", "enum": ["a"]})
        after = self.resp_doc({"type": "string", "enum": ["a", "b"]})
        self.assertEqual(kinds(compare_openapi(before, after)), [("enum_widened", False)])

    def test_response_property_became_optional_is_breaking(self):
        before = self.resp_doc({"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]})
        after = self.resp_doc({"type": "object", "properties": {"id": {"type": "string"}}})
        self.assertEqual(kinds(compare_openapi(before, after)), [("response_property_became_optional", True)])

    def test_response_property_became_required_is_non_breaking(self):
        before = self.resp_doc({"type": "object", "properties": {"id": {"type": "string"}}})
        after = self.resp_doc({"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]})
        self.assertEqual(kinds(compare_openapi(before, after)), [("response_property_became_required", False)])


class NestedSchemaTests(unittest.TestCase):
    def test_nested_object_and_array_items_are_diffed(self):
        def schema(address_props, required=()):
            return {"type": "object", "properties": {
                "items": {"type": "array", "items": {"type": "object", "properties": {
                    "address": {"type": "object", "properties": address_props, "required": list(required)},
                }}},
            }}
        before = doc({"/o": {"put": op(body=json_body(schema({"zip": {"type": "string"}})))}})
        after = doc({"/o": {"put": op(body=json_body(schema(
            {"zip": {"type": "string"}, "country": {"type": "string"}}, required=["country"])))}})
        report = compare_openapi(before, after)
        self.assertEqual(kinds(report), [("field_added_required", True)])
        self.assertEqual(only(report, "field_added_required").target,
                         "requestBody[application/json].items[].address.country")

    def test_type_change_is_breaking(self):
        before = doc({"/o": {"get": op(responses={"200": json_response({"type": "string"})})}})
        after = doc({"/o": {"get": op(responses={"200": json_response({"type": "integer"})})}})
        self.assertEqual(kinds(compare_openapi(before, after)), [("type_changed", True)])

    def test_recursive_schema_terminates(self):
        node = {"type": "object", "properties": {}}
        node["properties"]["child"] = node
        before = doc({"/t": {"post": op(body=json_body(node))}})
        after = copy.deepcopy(before)
        self.assertEqual(compare_openapi(before, after).changes, ())


class ContractTests(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        d = doc({"/a": {"get": op(parameters=[{"name": "q", "in": "query"}])}})
        report = compare_openapi(d, copy.deepcopy(d))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_changes_are_sorted_and_deterministic(self):
        before = doc({"/b": {"get": op()}, "/a": {"get": op(), "put": op()}})
        after = doc({"/a": {"get": op()}})
        report = compare_openapi(before, after)
        self.assertEqual([c.path for c in report.changes], ["/a", "/b"])
        self.assertEqual(report.changes, compare_openapi(before, after).changes)
        self.assertEqual(list(report.changes), sorted(report.changes, key=lambda c: c.sort_key))
        self.assertIsInstance(report, DiffReport)
        self.assertIsInstance(report.changes[0], ChangeRecord)
        self.assertEqual(report.changes[0].to_dict()["kind"], "operation_removed")
        self.assertEqual(report.changes[1].to_dict()["kind"], "path_removed")

    def test_gate_verdict_is_boolean_and_matches_breaking_changes(self):
        before = doc({"/a": {"get": op()}})
        report = compare_openapi(before, doc({"/a": {"get": op()}, "/b": {"get": op()}}))
        self.assertIs(report.has_breaking_changes, False)
        report = compare_openapi(before, doc({}))
        self.assertIs(report.has_breaking_changes, True)
        self.assertEqual(len(report.breaking_changes), 1)

    def test_malformed_input_is_rejected(self):
        with self.assertRaises(TypeError):
            compare_openapi("{}", doc())
        with self.assertRaises(ValueError):
            compare_openapi(doc({"/a": []}), doc())
        bad_ref = doc({"/a": {"get": op(parameters=[{"$ref": "http://x/p.json"}])}})
        with self.assertRaises(ValueError):
            compare_openapi(bad_ref, copy.deepcopy(bad_ref))


if __name__ == "__main__":
    unittest.main()
