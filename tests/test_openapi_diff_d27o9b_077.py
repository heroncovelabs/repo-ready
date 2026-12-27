import copy
import unittest

from repo_ready.openapi_diff_d27o9b_077 import (
    BREAKING,
    NON_BREAKING,
    OpenApiDiffReport,
    compare_openapi,
)


def doc(paths=None, components=None):
    out = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths or {}}
    if components is not None:
        out["components"] = components
    return out


def op(**extra):
    base = {"responses": {"200": {"description": "ok"}}}
    base.update(extra)
    return base


def get_with_params(params, responses=None):
    return doc({"/items": {"get": op(parameters=params, responses=responses or {"200": {"description": "ok"}})}})


def body_doc(schema, required=None, responses=None):
    request_body = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        request_body["required"] = required
    return doc({"/items": {"post": op(requestBody=request_body,
                                      responses=responses or {"201": {"description": "ok"}})}})


def response_doc(schema, status="200"):
    return doc({"/items": {"get": op(responses={status: {
        "description": "ok",
        "content": {"application/json": {"schema": schema}},
    }})}})


def kinds(report):
    return [(c.kind, c.breaking) for c in report.changes]


def find(report, kind):
    matches = [c for c in report.changes if c.kind == kind]
    if not matches:
        raise AssertionError(f"no {kind} in {kinds(report)}")
    return matches[0]


class RemovalTests(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        base = doc({"/a": {"get": op()}, "/b": {"get": op()}})
        cand = doc({"/a": {"get": op()}})
        report = compare_openapi(base, cand)
        change = find(report, "path_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.path, "/b")
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method_is_breaking(self):
        base = doc({"/a": {"get": op(), "delete": op()}})
        cand = doc({"/a": {"get": op()}})
        change = find(compare_openapi(base, cand), "method_removed")
        self.assertTrue(change.breaking)
        self.assertEqual((change.path, change.method), ("/a", "delete"))

    def test_removed_response_status_is_breaking(self):
        base = get_with_params([], {"200": {"description": "ok"}, "404": {"description": "nf"}})
        cand = get_with_params([], {"200": {"description": "ok"}})
        change = find(compare_openapi(base, cand), "response_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.location, "response:404")

    def test_added_path_method_and_status_are_non_breaking(self):
        base = doc({"/a": {"get": op()}})
        cand = doc({"/a": {"get": op(), "post": op()}, "/b": {"get": op()}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("method_added", False), ("path_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_added_response_status_is_non_breaking(self):
        base = get_with_params([], {"200": {"description": "ok"}})
        cand = get_with_params([], {"200": {"description": "ok"}, "202": {"description": "later"}})
        change = find(compare_openapi(base, cand), "response_added")
        self.assertFalse(change.breaking)
        self.assertEqual(change.location, "response:202")


class ParameterTests(unittest.TestCase):
    def test_newly_required_parameter_is_breaking(self):
        base = get_with_params([])
        cand = get_with_params([{"name": "q", "in": "query", "required": True, "schema": {"type": "string"}}])
        change = find(compare_openapi(base, cand), "required_parameter_added")
        self.assertTrue(change.breaking)
        self.assertEqual((change.location, change.field), ("parameter:query", "q"))

    def test_optional_parameter_that_became_required_is_breaking(self):
        base = get_with_params([{"name": "q", "in": "query", "schema": {"type": "string"}}])
        cand = get_with_params([{"name": "q", "in": "query", "required": True, "schema": {"type": "string"}}])
        self.assertTrue(find(compare_openapi(base, cand), "parameter_became_required").breaking)

    def test_parameter_that_became_optional_is_non_breaking(self):
        base = get_with_params([{"name": "q", "in": "query", "required": True, "schema": {"type": "string"}}])
        cand = get_with_params([{"name": "q", "in": "query", "schema": {"type": "string"}}])
        report = compare_openapi(base, cand)
        self.assertFalse(find(report, "parameter_became_optional").breaking)
        self.assertFalse(report.has_breaking_changes)

    def test_added_optional_parameter_is_non_breaking(self):
        base = get_with_params([])
        cand = get_with_params([{"name": "page", "in": "query", "schema": {"type": "integer"}}])
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("parameter_added", False)])

    def test_removed_parameter_is_non_breaking(self):
        base = get_with_params([{"name": "page", "in": "query", "schema": {"type": "integer"}}])
        cand = get_with_params([])
        self.assertFalse(find(compare_openapi(base, cand), "parameter_removed").breaking)

    def test_path_parameter_is_always_required(self):
        base = doc({"/items/{id}": {"get": op(parameters=[{"name": "id", "in": "path", "schema": {"type": "string"}}])}})
        cand = doc({"/items/{id}": {"get": op(parameters=[{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}])}})
        self.assertEqual(kinds(compare_openapi(base, cand)), [])

    def test_path_level_parameters_are_inherited(self):
        shared = {"name": "trace", "in": "header", "required": True, "schema": {"type": "string"}}
        base = doc({"/a": {"parameters": [shared], "get": op()}})
        cand = doc({"/a": {"get": op(parameters=[shared])}})
        self.assertEqual(kinds(compare_openapi(base, cand)), [])

    def test_parameter_enum_added_where_none_is_breaking(self):
        base = get_with_params([{"name": "sort", "in": "query", "schema": {"type": "string"}}])
        cand = get_with_params([{"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc"]}}])
        change = find(compare_openapi(base, cand), "enum_added")
        self.assertTrue(change.breaking)
        self.assertEqual(change.field, "sort")

    def test_parameter_type_change_is_breaking(self):
        base = get_with_params([{"name": "limit", "in": "query", "schema": {"type": "integer"}}])
        cand = get_with_params([{"name": "limit", "in": "query", "schema": {"type": "string"}}])
        self.assertTrue(find(compare_openapi(base, cand), "type_changed").breaking)


class RequestBodyTests(unittest.TestCase):
    def test_request_body_became_required_is_breaking(self):
        schema = {"type": "object", "properties": {"name": {"type": "string"}}}
        base = body_doc(schema, required=False)
        cand = body_doc(schema, required=True)
        self.assertTrue(find(compare_openapi(base, cand), "request_body_became_required").breaking)

    def test_request_body_became_optional_is_non_breaking(self):
        schema = {"type": "object", "properties": {"name": {"type": "string"}}}
        report = compare_openapi(body_doc(schema, required=True), body_doc(schema, required=False))
        self.assertFalse(find(report, "request_body_became_optional").breaking)

    def test_added_optional_request_body_is_non_breaking(self):
        base = get_with_params([])
        cand = doc({"/items": {"get": op(requestBody={"content": {"application/json": {"schema": {"type": "object"}}}})}})
        self.assertFalse(find(compare_openapi(base, cand), "request_body_added").breaking)

    def test_removed_media_type_is_breaking_and_added_is_not(self):
        schema = {"type": "object"}
        base = body_doc(schema)
        cand = doc({"/items": {"post": op(requestBody={"content": {"application/xml": {"schema": schema}}},
                                          responses={"201": {"description": "ok"}})}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("media_type_added", False), ("media_type_removed", True)])


class RequestFieldTests(unittest.TestCase):
    def test_newly_required_request_field_is_breaking(self):
        base = body_doc({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = body_doc({"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]})
        change = find(compare_openapi(base, cand), "request_field_became_required")
        self.assertTrue(change.breaking)
        self.assertEqual(change.field, "name")

    def test_new_required_request_field_is_breaking(self):
        base = body_doc({"type": "object", "properties": {}})
        cand = body_doc({"type": "object", "properties": {"email": {"type": "string"}}, "required": ["email"]})
        self.assertTrue(find(compare_openapi(base, cand), "required_request_field_added").breaking)

    def test_additive_optional_request_field_is_non_breaking(self):
        base = body_doc({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = body_doc({"type": "object", "properties": {"name": {"type": "string"},
                                                          "nickname": {"type": "string"}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("request_field_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_request_field_that_became_optional_is_non_breaking(self):
        base = body_doc({"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]})
        cand = body_doc({"type": "object", "properties": {"name": {"type": "string"}}})
        report = compare_openapi(base, cand)
        self.assertFalse(find(report, "request_field_became_optional").breaking)
        self.assertFalse(report.has_breaking_changes)

    def test_removed_request_field_is_non_breaking(self):
        base = body_doc({"type": "object", "properties": {"name": {"type": "string"}, "x": {"type": "string"}}})
        cand = body_doc({"type": "object", "properties": {"name": {"type": "string"}}})
        self.assertFalse(find(compare_openapi(base, cand), "request_field_removed").breaking)

    def test_request_field_type_change_is_breaking(self):
        base = body_doc({"type": "object", "properties": {"age": {"type": "integer"}}})
        cand = body_doc({"type": "object", "properties": {"age": {"type": "string"}}})
        change = find(compare_openapi(base, cand), "type_changed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.field, "age")

    def test_request_field_enum_added_where_none_is_breaking(self):
        base = body_doc({"type": "object", "properties": {"role": {"type": "string"}}})
        cand = body_doc({"type": "object", "properties": {"role": {"type": "string", "enum": ["admin"]}}})
        self.assertTrue(find(compare_openapi(base, cand), "enum_added").breaking)

    def test_request_enum_gained_value_is_non_breaking(self):
        base = body_doc({"type": "object", "properties": {"role": {"type": "string", "enum": ["admin"]}}})
        cand = body_doc({"type": "object", "properties": {"role": {"type": "string", "enum": ["admin", "user"]}}})
        change = find(compare_openapi(base, cand), "enum_value_added")
        self.assertFalse(change.breaking)
        self.assertEqual(change.detail, '"user"')

    def test_request_enum_value_removed_is_breaking(self):
        base = body_doc({"type": "object", "properties": {"role": {"type": "string", "enum": ["admin", "user"]}}})
        cand = body_doc({"type": "object", "properties": {"role": {"type": "string", "enum": ["admin"]}}})
        change = find(compare_openapi(base, cand), "enum_value_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.detail, '"user"')

    def test_request_enum_removed_altogether_is_non_breaking(self):
        base = body_doc({"type": "object", "properties": {"role": {"type": "string", "enum": ["admin"]}}})
        cand = body_doc({"type": "object", "properties": {"role": {"type": "string"}}})
        self.assertFalse(find(compare_openapi(base, cand), "enum_removed").breaking)


class ResponseTests(unittest.TestCase):
    def test_removed_response_property_is_breaking(self):
        base = response_doc({"type": "object", "properties": {"id": {"type": "string"}, "name": {"type": "string"}}})
        cand = response_doc({"type": "object", "properties": {"id": {"type": "string"}}})
        change = find(compare_openapi(base, cand), "response_property_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.location, "response:200")
        self.assertEqual(change.field, "name")

    def test_added_response_property_is_non_breaking(self):
        base = response_doc({"type": "object", "properties": {"id": {"type": "string"}}})
        cand = response_doc({"type": "object", "properties": {"id": {"type": "string"}, "tag": {"type": "string"}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("response_property_added", False)])

    def test_response_property_became_optional_is_breaking(self):
        base = response_doc({"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]})
        cand = response_doc({"type": "object", "properties": {"id": {"type": "string"}}})
        self.assertTrue(find(compare_openapi(base, cand), "response_property_became_optional").breaking)

    def test_response_property_became_required_is_non_breaking(self):
        base = response_doc({"type": "object", "properties": {"id": {"type": "string"}}})
        cand = response_doc({"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]})
        self.assertFalse(find(compare_openapi(base, cand), "response_property_became_required").breaking)

    def test_response_enum_narrowed_is_breaking(self):
        base = response_doc({"type": "string", "enum": ["open", "closed", "archived"]})
        cand = response_doc({"type": "string", "enum": ["open", "closed"]})
        change = find(compare_openapi(base, cand), "enum_value_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.detail, '"archived"')

    def test_response_enum_added_where_none_is_breaking(self):
        base = response_doc({"type": "string"})
        cand = response_doc({"type": "string", "enum": ["open"]})
        self.assertTrue(find(compare_openapi(base, cand), "enum_added").breaking)

    def test_response_enum_widened_is_non_breaking(self):
        base = response_doc({"type": "string", "enum": ["open"]})
        cand = response_doc({"type": "string", "enum": ["open", "closed"]})
        self.assertFalse(find(compare_openapi(base, cand), "enum_value_added").breaking)

    def test_response_enum_removed_altogether_is_non_breaking(self):
        base = response_doc({"type": "string", "enum": ["open"]})
        cand = response_doc({"type": "string"})
        self.assertFalse(find(compare_openapi(base, cand), "enum_removed").breaking)

    def test_response_type_change_is_breaking(self):
        base = response_doc({"type": "object", "properties": {"count": {"type": "integer"}}})
        cand = response_doc({"type": "object", "properties": {"count": {"type": "number"}}})
        self.assertTrue(find(compare_openapi(base, cand), "type_changed").breaking)


class NestedSchemaTests(unittest.TestCase):
    def test_nested_object_and_array_fields_are_diffed(self):
        base = body_doc({"type": "object", "properties": {
            "address": {"type": "object", "properties": {"zip": {"type": "string"}}},
            "tags": {"type": "array", "items": {"type": "object", "properties": {
                "label": {"type": "string"}}}},
        }})
        cand = body_doc({"type": "object", "properties": {
            "address": {"type": "object", "properties": {
                "zip": {"type": "integer"},
                "city": {"type": "string"},
            }, "required": ["city"]},
            "tags": {"type": "array", "items": {"type": "object", "properties": {}}},
        }})
        report = compare_openapi(base, cand)
        by_kind = {(c.kind, c.field): c for c in report.changes}
        self.assertTrue(by_kind[("type_changed", "address.zip")].breaking)
        self.assertTrue(by_kind[("required_request_field_added", "address.city")].breaking)
        self.assertFalse(by_kind[("request_field_removed", "tags[].label")].breaking)

    def test_ref_to_component_schema_is_resolved(self):
        components = {"schemas": {"Pet": {"type": "object", "properties": {"name": {"type": "string"}}}}}
        base = body_doc({"$ref": "#/components/schemas/Pet"})
        base["components"] = components
        cand_components = copy.deepcopy(components)
        cand_components["schemas"]["Pet"]["properties"]["name"]["type"] = "integer"
        cand = body_doc({"$ref": "#/components/schemas/Pet"})
        cand["components"] = cand_components
        self.assertTrue(find(compare_openapi(base, cand), "type_changed").breaking)

    def test_recursive_schema_terminates(self):
        node = {"type": "object", "properties": {"name": {"type": "string"}}}
        node["properties"]["children"] = {"type": "array", "items": {"$ref": "#/components/schemas/Node"}}
        base = body_doc({"$ref": "#/components/schemas/Node"})
        base["components"] = {"schemas": {"Node": node}}
        cand = copy.deepcopy(base)
        cand["components"]["schemas"]["Node"]["properties"]["name"]["type"] = "integer"
        report = compare_openapi(base, cand)
        self.assertTrue(find(report, "type_changed").breaking)

    def test_unresolvable_ref_raises(self):
        base = body_doc({"$ref": "#/components/schemas/Missing"})
        with self.assertRaises(ValueError):
            compare_openapi(base, base)

    def test_external_ref_raises(self):
        base = body_doc({"$ref": "other.yaml#/Pet"})
        with self.assertRaises(ValueError):
            compare_openapi(base, base)


class ReportTests(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        d = body_doc({"type": "object", "properties": {"name": {"type": "string"}}})
        report = compare_openapi(d, copy.deepcopy(d))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)
        self.assertIsInstance(report, OpenApiDiffReport)

    def test_has_breaking_changes_is_boolean_gate(self):
        base = doc({"/a": {"get": op()}, "/b": {"get": op()}})
        cand = doc({"/a": {"get": op()}})
        report = compare_openapi(base, cand)
        self.assertIs(report.has_breaking_changes, True)
        self.assertEqual([c.severity for c in report.breaking_changes], [BREAKING])
        additive = compare_openapi(cand, base)
        self.assertIs(additive.has_breaking_changes, False)
        self.assertEqual([c.severity for c in additive.changes], [NON_BREAKING])

    def test_changes_are_sorted_and_independent_of_key_order(self):
        base = doc({
            "/z": {"get": op(), "delete": op()},
            "/a": {"put": op(), "get": op()},
        })
        cand = doc({"/a": {"get": op()}})
        first = compare_openapi(base, cand)
        reversed_base = doc({
            "/a": {"get": op(), "put": op()},
            "/z": {"delete": op(), "get": op()},
        })
        second = compare_openapi(reversed_base, cand)
        self.assertEqual(first.changes, second.changes)
        paths = [c.path for c in first.changes]
        self.assertEqual(paths, sorted(paths))

    def test_to_dict_reports_verdict_and_changes(self):
        base = doc({"/a": {"get": op()}, "/b": {"get": op()}})
        cand = doc({"/a": {"get": op()}})
        data = compare_openapi(base, cand).to_dict()
        self.assertIs(data["has_breaking_changes"], True)
        self.assertEqual(data["changes"][0]["kind"], "path_removed")
        self.assertEqual(data["changes"][0]["severity"], BREAKING)

    def test_non_mapping_documents_raise_type_error(self):
        with self.assertRaises(TypeError):
            compare_openapi("{}", doc())
        with self.assertRaises(TypeError):
            compare_openapi(doc(), None)


if __name__ == "__main__":
    unittest.main()
