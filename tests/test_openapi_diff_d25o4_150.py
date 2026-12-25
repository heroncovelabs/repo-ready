import copy
import json
import unittest

from repo_ready.openapi_diff_d25o4_150 import (
    CHANGE_BREAKING,
    OpenApiChange,
    compare_openapi,
)


def doc(paths=None, components=None):
    out = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths or {}}
    if components is not None:
        out["components"] = components
    return out


def op(parameters=None, request=None, responses=None):
    out = {"responses": responses if responses is not None else {"200": {"description": "ok"}}}
    if parameters is not None:
        out["parameters"] = parameters
    if request is not None:
        out["requestBody"] = request
    return out


def json_body(schema, required=None):
    body = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        body["required"] = required
    return body


def json_response(schema):
    return {"description": "ok", "content": {"application/json": {"schema": schema}}}


def kinds(report):
    return [(c.kind, c.breaking) for c in report.changes]


def find(report, kind):
    matches = [c for c in report.changes if c.kind == kind]
    if len(matches) != 1:
        raise AssertionError(f"expected one {kind}, got {report.changes}")
    return matches[0]


class EndpointTests(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        base = doc({"/users": {"get": op()}})
        cand = doc({})
        report = compare_openapi(base, cand)
        change = find(report, "endpoint_removed")
        self.assertTrue(change.breaking)
        self.assertEqual((change.path, change.method), ("/users", "get"))
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method_on_kept_path_is_breaking(self):
        base = doc({"/users": {"get": op(), "post": op()}})
        cand = doc({"/users": {"get": op()}})
        report = compare_openapi(base, cand)
        change = find(report, "endpoint_removed")
        self.assertEqual(change.method, "post")
        self.assertTrue(report.has_breaking_changes)

    def test_added_path_and_method_are_not_breaking(self):
        base = doc({"/users": {"get": op()}})
        cand = doc({"/users": {"get": op(), "post": op()}, "/items": {"get": op()}})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [("endpoint_added", False), ("endpoint_added", False)],
        )
        self.assertFalse(report.has_breaking_changes)


class ParameterTests(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        base = doc({"/users": {"get": op()}})
        req = {"name": "tenant", "in": "query", "required": True, "schema": {"type": "string"}}
        cand = doc({"/users": {"get": op(parameters=[req])}})
        report = compare_openapi(base, cand)
        self.assertEqual(find(report, "required_parameter_added").subject, "query:tenant")
        self.assertTrue(report.has_breaking_changes)

    def test_new_optional_parameter_is_not_breaking(self):
        base = doc({"/users": {"get": op()}})
        opt = {"name": "page", "in": "query", "schema": {"type": "integer"}}
        cand = doc({"/users": {"get": op(parameters=[opt])}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("parameter_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_optional_parameter_becoming_required_is_breaking(self):
        p = {"name": "q", "in": "query", "schema": {"type": "string"}}
        base = doc({"/s": {"get": op(parameters=[p])}})
        cand = doc({"/s": {"get": op(parameters=[dict(p, required=True)])}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("parameter_required", True)])

    def test_required_parameter_becoming_optional_is_not_breaking(self):
        p = {"name": "q", "in": "query", "required": True, "schema": {"type": "string"}}
        base = doc({"/s": {"get": op(parameters=[p])}})
        cand = doc({"/s": {"get": op(parameters=[dict(p, required=False)])}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("parameter_optional", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_parameter_is_not_breaking(self):
        p = {"name": "q", "in": "query", "schema": {"type": "string"}}
        base = doc({"/s": {"get": op(parameters=[p])}})
        cand = doc({"/s": {"get": op(parameters=[])}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("parameter_removed", False)])

    def test_path_parameter_is_always_required(self):
        base = doc({"/u/{id}": {"get": op(parameters=[])}})
        cand = doc({"/u/{id}": {"get": op(parameters=[{"name": "id", "in": "path", "schema": {"type": "string"}}])}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("required_parameter_added", True)])

    def test_path_level_parameters_apply_to_operations(self):
        base = doc({"/u": {"parameters": [{"name": "k", "in": "header", "schema": {"type": "string"}}], "get": op()}})
        cand = doc({"/u": {"parameters": [{"name": "k", "in": "header", "required": True, "schema": {"type": "string"}}], "get": op()}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("parameter_required", True)])

    def test_parameter_enum_added_is_narrowing(self):
        base = doc({"/s": {"get": op(parameters=[{"name": "sort", "in": "query", "schema": {"type": "string"}}])}})
        cand = doc({"/s": {"get": op(parameters=[{"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc", "desc"]}}])}})
        report = compare_openapi(base, cand)
        self.assertEqual(find(report, "enum_narrowed").subject, "query:sort")
        self.assertTrue(report.has_breaking_changes)

    def test_parameter_enum_gaining_value_is_widening(self):
        base = doc({"/s": {"get": op(parameters=[{"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc"]}}])}})
        cand = doc({"/s": {"get": op(parameters=[{"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc", "desc"]}}])}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("enum_widened", False)])


class RequestSchemaTests(unittest.TestCase):
    def _pair(self, base_schema, cand_schema):
        base = doc({"/u": {"post": op(request=json_body(base_schema))}})
        cand = doc({"/u": {"post": op(request=json_body(cand_schema))}})
        return compare_openapi(base, cand)

    def test_new_required_request_field_is_breaking(self):
        report = self._pair(
            {"type": "object", "properties": {"name": {"type": "string"}}},
            {"type": "object", "properties": {"name": {"type": "string"}, "email": {"type": "string"}}, "required": ["email"]},
        )
        change = find(report, "request_field_required")
        self.assertEqual(change.subject, "email")
        self.assertTrue(report.has_breaking_changes)

    def test_additive_optional_request_field_is_not_breaking(self):
        report = self._pair(
            {"type": "object", "properties": {"name": {"type": "string"}}},
            {"type": "object", "properties": {"name": {"type": "string"}, "nick": {"type": "string"}}},
        )
        self.assertEqual(kinds(report), [("request_field_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_optional_request_field_becoming_required_is_breaking(self):
        report = self._pair(
            {"type": "object", "properties": {"name": {"type": "string"}}},
            {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
        )
        self.assertEqual(kinds(report), [("request_field_required", True)])

    def test_required_request_field_becoming_optional_is_not_breaking(self):
        report = self._pair(
            {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
            {"type": "object", "properties": {"name": {"type": "string"}}},
        )
        self.assertEqual(kinds(report), [("request_field_optional", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_request_field_is_not_breaking(self):
        report = self._pair(
            {"type": "object", "properties": {"name": {"type": "string"}, "old": {"type": "string"}}},
            {"type": "object", "properties": {"name": {"type": "string"}}},
        )
        self.assertEqual(kinds(report), [("request_field_removed", False)])

    def test_request_enum_gaining_value_is_not_breaking(self):
        report = self._pair(
            {"type": "object", "properties": {"role": {"type": "string", "enum": ["a"]}}},
            {"type": "object", "properties": {"role": {"type": "string", "enum": ["a", "b"]}}},
        )
        self.assertEqual(kinds(report), [("enum_widened", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_request_enum_losing_value_is_breaking(self):
        report = self._pair(
            {"type": "object", "properties": {"role": {"type": "string", "enum": ["a", "b"]}}},
            {"type": "object", "properties": {"role": {"type": "string", "enum": ["a"]}}},
        )
        change = find(report, "enum_narrowed")
        self.assertEqual(change.subject, "role")
        self.assertTrue(report.has_breaking_changes)

    def test_request_enum_added_where_none_is_breaking(self):
        report = self._pair(
            {"type": "object", "properties": {"role": {"type": "string"}}},
            {"type": "object", "properties": {"role": {"type": "string", "enum": ["a"]}}},
        )
        self.assertEqual(kinds(report), [("enum_narrowed", True)])

    def test_request_enum_constraint_removed_is_not_breaking(self):
        report = self._pair(
            {"type": "object", "properties": {"role": {"type": "string", "enum": ["a"]}}},
            {"type": "object", "properties": {"role": {"type": "string"}}},
        )
        self.assertEqual(kinds(report), [("enum_widened", False)])

    def test_request_field_type_change_is_breaking(self):
        report = self._pair(
            {"type": "object", "properties": {"age": {"type": "integer"}}},
            {"type": "object", "properties": {"age": {"type": "string"}}},
        )
        self.assertEqual(kinds(report), [("type_changed", True)])

    def test_nested_required_field_added_is_breaking(self):
        base_schema = {
            "type": "object",
            "properties": {"address": {"type": "object", "properties": {"city": {"type": "string"}}}},
        }
        cand_schema = {
            "type": "object",
            "properties": {
                "address": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
                    "required": ["zip"],
                }
            },
        }
        report = self._pair(base_schema, cand_schema)
        change = find(report, "request_field_required")
        self.assertEqual(change.subject, "address.zip")
        self.assertEqual(change.location, "request:application/json")

    def test_nested_array_item_enum_is_compared(self):
        base_schema = {
            "type": "object",
            "properties": {"tags": {"type": "array", "items": {"type": "string", "enum": ["x", "y"]}}},
        }
        cand_schema = {
            "type": "object",
            "properties": {"tags": {"type": "array", "items": {"type": "string", "enum": ["x"]}}},
        }
        report = self._pair(base_schema, cand_schema)
        change = find(report, "enum_narrowed")
        self.assertEqual(change.subject, "tags[]")

    def test_ref_schemas_are_resolved(self):
        components = {
            "schemas": {
                "User": {"type": "object", "properties": {"name": {"type": "string"}}},
            }
        }
        base = doc({"/u": {"post": op(request=json_body({"$ref": "#/components/schemas/User"}))}}, components)
        cand_components = copy.deepcopy(components)
        cand_components["schemas"]["User"]["required"] = ["name"]
        cand_components["schemas"]["User"]["properties"]["age"] = {"type": "integer"}
        cand = doc({"/u": {"post": op(request=json_body({"$ref": "#/components/schemas/User"}))}}, cand_components)
        report = compare_openapi(base, cand)
        self.assertEqual(find(report, "request_field_required").subject, "name")
        self.assertEqual(find(report, "request_field_added").subject, "age")

    def test_recursive_schema_terminates(self):
        components = {
            "schemas": {
                "Node": {
                    "type": "object",
                    "properties": {
                        "value": {"type": "string"},
                        "child": {"$ref": "#/components/schemas/Node"},
                    },
                }
            }
        }
        base = doc({"/n": {"post": op(request=json_body({"$ref": "#/components/schemas/Node"}))}}, components)
        cand_components = copy.deepcopy(components)
        cand_components["schemas"]["Node"]["properties"]["extra"] = {"type": "string"}
        cand = doc({"/n": {"post": op(request=json_body({"$ref": "#/components/schemas/Node"}))}}, cand_components)
        report = compare_openapi(base, cand)
        self.assertEqual([c.subject for c in report.changes], ["extra"])

    def test_request_media_type_removed_is_breaking_and_added_is_not(self):
        base = doc({"/u": {"post": op(request={"content": {"application/json": {"schema": {"type": "object"}}}})}})
        cand = doc({"/u": {"post": op(request={"content": {"application/xml": {"schema": {"type": "object"}}}})}})
        report = compare_openapi(base, cand)
        self.assertEqual(find(report, "request_media_type_removed").subject, "application/json")
        self.assertEqual(find(report, "request_media_type_added").subject, "application/xml")
        self.assertTrue(report.has_breaking_changes)

    def test_optional_request_body_becoming_required_is_breaking(self):
        base = doc({"/u": {"post": op(request=json_body({"type": "object"}, required=False))}})
        cand = doc({"/u": {"post": op(request=json_body({"type": "object"}, required=True))}})
        self.assertEqual(kinds(compare_openapi(base, cand)), [("request_body_required", True)])

    def test_required_request_body_becoming_optional_is_not_breaking(self):
        base = doc({"/u": {"post": op(request=json_body({"type": "object"}, required=True))}})
        cand = doc({"/u": {"post": op(request=json_body({"type": "object"}, required=False))}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("request_body_optional", False)])
        self.assertFalse(report.has_breaking_changes)


class ResponseTests(unittest.TestCase):
    def _pair(self, base_schema, cand_schema):
        base = doc({"/u": {"get": op(responses={"200": json_response(base_schema)})}})
        cand = doc({"/u": {"get": op(responses={"200": json_response(cand_schema)})}})
        return compare_openapi(base, cand)

    def test_removed_response_property_is_breaking(self):
        report = self._pair(
            {"type": "object", "properties": {"id": {"type": "string"}, "name": {"type": "string"}}},
            {"type": "object", "properties": {"id": {"type": "string"}}},
        )
        change = find(report, "response_property_removed")
        self.assertEqual(change.subject, "name")
        self.assertTrue(report.has_breaking_changes)

    def test_added_response_property_is_not_breaking(self):
        report = self._pair(
            {"type": "object", "properties": {"id": {"type": "string"}}},
            {"type": "object", "properties": {"id": {"type": "string"}, "name": {"type": "string"}}},
        )
        self.assertEqual(kinds(report), [("response_property_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_nested_removed_response_property_is_breaking(self):
        report = self._pair(
            {"type": "object", "properties": {"owner": {"type": "object", "properties": {"id": {"type": "string"}, "email": {"type": "string"}}}}},
            {"type": "object", "properties": {"owner": {"type": "object", "properties": {"id": {"type": "string"}}}}},
        )
        self.assertEqual(find(report, "response_property_removed").subject, "owner.email")

    def test_response_enum_narrowed_is_breaking(self):
        report = self._pair(
            {"type": "object", "properties": {"state": {"type": "string", "enum": ["on", "off"]}}},
            {"type": "object", "properties": {"state": {"type": "string", "enum": ["on"]}}},
        )
        self.assertEqual(kinds(report), [("enum_narrowed", True)])

    def test_response_enum_widened_is_not_breaking(self):
        report = self._pair(
            {"type": "object", "properties": {"state": {"type": "string", "enum": ["on"]}}},
            {"type": "object", "properties": {"state": {"type": "string", "enum": ["on", "off"]}}},
        )
        self.assertEqual(kinds(report), [("enum_widened", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_response_enum_added_where_none_is_breaking(self):
        report = self._pair(
            {"type": "object", "properties": {"state": {"type": "string"}}},
            {"type": "object", "properties": {"state": {"type": "string", "enum": ["on"]}}},
        )
        self.assertEqual(kinds(report), [("enum_narrowed", True)])

    def test_response_type_change_is_breaking(self):
        report = self._pair(
            {"type": "object", "properties": {"n": {"type": "integer"}}},
            {"type": "object", "properties": {"n": {"type": "number"}}},
        )
        self.assertEqual(kinds(report), [("type_changed", True)])

    def test_removed_status_is_breaking(self):
        base = doc({"/u": {"get": op(responses={"200": json_response({"type": "object"}), "404": {"description": "nf"}})}})
        cand = doc({"/u": {"get": op(responses={"200": json_response({"type": "object"})})}})
        report = compare_openapi(base, cand)
        self.assertEqual(find(report, "response_status_removed").subject, "404")
        self.assertTrue(report.has_breaking_changes)

    def test_added_status_is_not_breaking(self):
        base = doc({"/u": {"get": op(responses={"200": json_response({"type": "object"})})}})
        cand = doc({"/u": {"get": op(responses={"200": json_response({"type": "object"}), "404": {"description": "nf"}})}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("response_status_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_response_media_type_removed_is_breaking_and_added_is_not(self):
        base = doc({"/u": {"get": op(responses={"200": json_response({"type": "object"})})}})
        cand = doc({"/u": {"get": op(responses={"200": {"description": "ok", "content": {"text/plain": {"schema": {"type": "string"}}}}})}})
        report = compare_openapi(base, cand)
        self.assertEqual(find(report, "response_media_type_removed").subject, "200:application/json")
        self.assertEqual(find(report, "response_media_type_added").subject, "200:text/plain")

    def test_nested_array_response_property_removed_is_breaking(self):
        base_schema = {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "string"}, "tag": {"type": "string"}}}}
        cand_schema = {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "string"}}}}
        report = self._pair(base_schema, cand_schema)
        self.assertEqual(find(report, "response_property_removed").subject, "[].tag")


class ReportTests(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        d = doc({"/u": {"get": op(parameters=[{"name": "q", "in": "query", "schema": {"type": "string"}}])}})
        report = compare_openapi(d, copy.deepcopy(d))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_changes_are_sorted_and_independent_of_key_order(self):
        base = doc({"/b": {"get": op()}, "/a": {"get": op(), "post": op()}})
        cand = doc({"/c": {"get": op()}, "/a": {"get": op()}})
        report = compare_openapi(base, cand)
        paths = [(c.path, c.method) for c in report.changes]
        self.assertEqual(paths, sorted(paths))
        reversed_base = json.loads(json.dumps(base))
        reversed_base["paths"] = dict(reversed(list(reversed_base["paths"].items())))
        self.assertEqual(compare_openapi(reversed_base, cand), report)

    def test_changes_are_immutable_records_with_breaking_flag(self):
        report = compare_openapi(doc({"/u": {"get": op()}}), doc({}))
        change = report.changes[0]
        self.assertIsInstance(change, OpenApiChange)
        self.assertTrue(change.breaking)
        self.assertIs(change.breaking, CHANGE_BREAKING[change.kind])
        self.assertEqual(report.breaking_changes, report.changes)

    def test_inputs_are_not_modified(self):
        base = doc({"/u": {"post": op(request=json_body({"type": "object", "properties": {"a": {"type": "string"}}}))}})
        cand = doc({"/u": {"post": op(request=json_body({"type": "object", "properties": {"b": {"type": "string"}}, "required": ["b"]}))}})
        before = (copy.deepcopy(base), copy.deepcopy(cand))
        compare_openapi(base, cand)
        self.assertEqual((base, cand), before)

    def test_non_mapping_document_raises_type_error(self):
        with self.assertRaises(TypeError):
            compare_openapi([], doc())
        with self.assertRaises(TypeError):
            compare_openapi(doc(), "not a doc")

    def test_non_local_ref_raises_value_error(self):
        base = doc({"/u": {"post": op(request=json_body({"$ref": "other.json#/X"}))}})
        cand = doc({"/u": {"post": op(request=json_body({"type": "object"}))}})
        with self.assertRaises(ValueError):
            compare_openapi(base, cand)


if __name__ == "__main__":
    unittest.main()
