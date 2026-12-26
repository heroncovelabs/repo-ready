import copy
import unittest

from repo_ready.openapi_diff_d26o7b_150 import (
    BREAKING,
    NON_BREAKING,
    OpenApiChange,
    OpenApiDiffReport,
    compare_openapi,
)


def doc(paths=None, components=None):
    d = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths or {}}
    if components is not None:
        d["components"] = components
    return d


def op(**extra):
    base = {"responses": {"200": {"description": "ok"}}}
    base.update(extra)
    return base


def users_get(params=None, responses=None):
    return doc({"/users": {"get": op(parameters=params or [], responses=responses or {"200": {"description": "ok"}})}})


def body_doc(schema, required=None, media="application/json"):
    rb = {"content": {media: {"schema": schema}}}
    if required is not None:
        rb["required"] = required
    return doc({"/users": {"post": op(requestBody=rb, responses={"200": {"description": "ok"}})}})


def post_without_body():
    return doc({"/users": {"post": op()}})


def response_doc(schema, media="application/json"):
    return doc({"/users": {"get": op(responses={"200": {"description": "ok", "content": {media: {"schema": schema}}}})}})


def kinds(report, severity=None):
    return [
        c.kind
        for c in report.changes
        if severity is None or c.severity == severity
    ]


def only(report):
    """Return the single change of a report, asserting there is exactly one."""
    assert len(report.changes) == 1, report.changes
    return report.changes[0]


class TestPathsAndOperations(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        base = doc({"/users": {"get": op()}})
        report = compare_openapi(base, doc({}))
        change = only(report)
        self.assertEqual(change.kind, "path_removed")
        self.assertEqual(change.severity, BREAKING)
        self.assertEqual(change.location, "/users")
        self.assertTrue(report.has_breaking_changes)

    def test_removed_operation_is_breaking(self):
        base = doc({"/users": {"get": op(), "post": op()}})
        cand = doc({"/users": {"get": op()}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "operation_removed")
        self.assertEqual(change.severity, BREAKING)
        self.assertEqual(change.location, "POST /users")

    def test_added_path_is_non_breaking(self):
        report = compare_openapi(doc({}), doc({"/users": {"get": op()}}))
        self.assertEqual(kinds(report), ["path_added"])
        self.assertEqual(report.changes[0].severity, NON_BREAKING)
        self.assertFalse(report.has_breaking_changes)

    def test_added_method_is_non_breaking(self):
        base = doc({"/users": {"get": op()}})
        cand = doc({"/users": {"get": op(), "delete": op()}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "operation_added")
        self.assertEqual(change.severity, NON_BREAKING)
        self.assertEqual(change.location, "DELETE /users")

    def test_added_response_status_is_non_breaking(self):
        base = users_get()
        cand = users_get(responses={"200": {"description": "ok"}, "404": {"description": "nope"}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "response_status_added")
        self.assertEqual(change.severity, NON_BREAKING)
        self.assertEqual(change.location, "GET /users responses[404]")

    def test_removed_response_status_is_breaking(self):
        base = users_get(responses={"200": {"description": "ok"}, "404": {"description": "nope"}})
        cand = users_get()
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "response_status_removed")
        self.assertEqual(change.severity, BREAKING)

    def test_removed_response_media_type_is_breaking(self):
        base = response_doc({"type": "object"}, media="application/json")
        cand = response_doc({"type": "object"}, media="application/xml")
        report = compare_openapi(base, cand)
        self.assertIn("media_type_removed", kinds(report, BREAKING))
        self.assertIn("media_type_added", kinds(report, NON_BREAKING))

    def test_added_request_body_media_type_is_non_breaking(self):
        base = body_doc({"type": "object"})
        cand = copy.deepcopy(base)
        cand["paths"]["/users"]["post"]["requestBody"]["content"]["text/plain"] = {"schema": {"type": "string"}}
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "media_type_added")
        self.assertEqual(change.severity, NON_BREAKING)

    def test_path_level_parameters_apply_to_operations(self):
        base = doc({"/users/{id}": {"parameters": [{"name": "id", "in": "path", "required": True}], "get": op()}})
        cand = doc({"/users/{id}": {"parameters": [{"name": "id", "in": "path", "required": True}], "get": op()}})
        self.assertEqual(compare_openapi(base, cand).changes, ())


class TestParameters(unittest.TestCase):
    def test_newly_required_parameter_added_is_breaking(self):
        base = users_get()
        cand = users_get(params=[{"name": "tenant", "in": "header", "required": True, "schema": {"type": "string"}}])
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "parameter_added_required")
        self.assertEqual(change.severity, BREAKING)
        self.assertEqual(change.location, "GET /users parameters[tenant:header]")

    def test_new_optional_parameter_is_non_breaking(self):
        base = users_get()
        cand = users_get(params=[{"name": "limit", "in": "query", "schema": {"type": "integer"}}])
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "parameter_added")
        self.assertEqual(change.severity, NON_BREAKING)

    def test_parameter_becoming_required_is_breaking(self):
        base = users_get(params=[{"name": "q", "in": "query", "schema": {"type": "string"}}])
        cand = users_get(params=[{"name": "q", "in": "query", "required": True, "schema": {"type": "string"}}])
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "parameter_became_required")
        self.assertEqual(change.severity, BREAKING)

    def test_parameter_becoming_optional_is_non_breaking(self):
        base = users_get(params=[{"name": "q", "in": "query", "required": True, "schema": {"type": "string"}}])
        cand = users_get(params=[{"name": "q", "in": "query", "schema": {"type": "string"}}])
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "parameter_became_optional")
        self.assertEqual(change.severity, NON_BREAKING)

    def test_removed_parameter_is_non_breaking(self):
        base = users_get(params=[{"name": "q", "in": "query", "schema": {"type": "string"}}])
        change = only(compare_openapi(base, users_get()))
        self.assertEqual(change.kind, "parameter_removed")
        self.assertEqual(change.severity, NON_BREAKING)

    def test_parameter_type_change_is_breaking(self):
        base = users_get(params=[{"name": "limit", "in": "query", "schema": {"type": "integer"}}])
        cand = users_get(params=[{"name": "limit", "in": "query", "schema": {"type": "string"}}])
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "type_changed")
        self.assertEqual(change.severity, BREAKING)
        self.assertEqual(change.location, "GET /users parameters[limit:query]")

    def test_enum_added_to_parameter_with_none_is_breaking(self):
        base = users_get(params=[{"name": "sort", "in": "query", "schema": {"type": "string"}}])
        cand = users_get(params=[{"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc", "desc"]}}])
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "enum_introduced")
        self.assertEqual(change.severity, BREAKING)

    def test_request_enum_value_gained_is_non_breaking(self):
        base = users_get(params=[{"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc"]}}])
        cand = users_get(params=[{"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc", "desc"]}}])
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "enum_value_added")
        self.assertEqual(change.severity, NON_BREAKING)

    def test_request_enum_removed_altogether_is_non_breaking(self):
        base = users_get(params=[{"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc"]}}])
        cand = users_get(params=[{"name": "sort", "in": "query", "schema": {"type": "string"}}])
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "enum_removed")
        self.assertEqual(change.severity, NON_BREAKING)

    def test_request_enum_value_removed_is_breaking(self):
        base = users_get(params=[{"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc", "desc"]}}])
        cand = users_get(params=[{"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc"]}}])
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "enum_value_removed")
        self.assertEqual(change.severity, BREAKING)
        self.assertEqual(change.detail, '"desc"')


class TestRequestBodies(unittest.TestCase):
    def test_request_body_added_required_is_breaking(self):
        base = post_without_body()
        cand = body_doc({"type": "object"}, required=True)
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_body_added_required")
        self.assertEqual(change.severity, BREAKING)

    def test_request_body_added_optional_is_non_breaking(self):
        base = post_without_body()
        cand = body_doc({"type": "object"}, required=False)
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_body_added")
        self.assertEqual(change.severity, NON_BREAKING)

    def test_request_body_becoming_required_is_breaking(self):
        base = body_doc({"type": "object"}, required=False)
        cand = body_doc({"type": "object"}, required=True)
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_body_became_required")
        self.assertEqual(change.severity, BREAKING)

    def test_request_body_becoming_optional_is_non_breaking(self):
        base = body_doc({"type": "object"}, required=True)
        cand = body_doc({"type": "object"}, required=False)
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_body_became_optional")
        self.assertEqual(change.severity, NON_BREAKING)

    def test_request_body_removed_is_breaking(self):
        base = body_doc({"type": "object"}, required=False)
        cand = post_without_body()
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_body_removed")
        self.assertEqual(change.severity, BREAKING)


class TestSchemas(unittest.TestCase):
    def test_newly_required_request_field_is_breaking(self):
        base = body_doc({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = body_doc({"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_field_became_required")
        self.assertEqual(change.severity, BREAKING)
        self.assertEqual(change.location, "POST /users requestBody[application/json].name")

    def test_new_required_request_field_added_is_breaking(self):
        base = body_doc({"type": "object", "properties": {}})
        cand = body_doc({"type": "object", "properties": {"email": {"type": "string"}}, "required": ["email"]})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_field_added_required")
        self.assertEqual(change.severity, BREAKING)

    def test_additive_optional_request_field_is_non_breaking(self):
        base = body_doc({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = body_doc({"type": "object", "properties": {"name": {"type": "string"}, "nick": {"type": "string"}}})
        report = compare_openapi(base, cand)
        change = only(report)
        self.assertEqual(change.kind, "request_field_added")
        self.assertEqual(change.severity, NON_BREAKING)
        self.assertFalse(report.has_breaking_changes)

    def test_request_field_becoming_optional_is_non_breaking(self):
        base = body_doc({"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]})
        cand = body_doc({"type": "object", "properties": {"name": {"type": "string"}}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_field_became_optional")
        self.assertEqual(change.severity, NON_BREAKING)

    def test_removed_request_field_is_non_breaking(self):
        base = body_doc({"type": "object", "properties": {"name": {"type": "string"}, "nick": {"type": "string"}}})
        cand = body_doc({"type": "object", "properties": {"name": {"type": "string"}}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_field_removed")
        self.assertEqual(change.severity, NON_BREAKING)

    def test_request_field_type_change_is_breaking(self):
        base = body_doc({"type": "object", "properties": {"age": {"type": "integer"}}})
        cand = body_doc({"type": "object", "properties": {"age": {"type": "string"}}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "type_changed")
        self.assertEqual(change.severity, BREAKING)
        self.assertEqual(change.detail, '"integer" -> "string"')

    def test_response_property_removed_is_breaking(self):
        base = response_doc({"type": "object", "properties": {"id": {"type": "string"}, "name": {"type": "string"}}})
        cand = response_doc({"type": "object", "properties": {"id": {"type": "string"}}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "response_property_removed")
        self.assertEqual(change.severity, BREAKING)
        self.assertEqual(change.location, "GET /users responses[200][application/json].name")

    def test_response_property_added_is_non_breaking(self):
        base = response_doc({"type": "object", "properties": {"id": {"type": "string"}}})
        cand = response_doc({"type": "object", "properties": {"id": {"type": "string"}, "name": {"type": "string"}}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "response_property_added")
        self.assertEqual(change.severity, NON_BREAKING)

    def test_response_enum_narrowed_is_breaking(self):
        base = response_doc({"type": "string", "enum": ["a", "b", "c"]})
        cand = response_doc({"type": "string", "enum": ["a", "b"]})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "enum_value_removed")
        self.assertEqual(change.severity, BREAKING)

    def test_response_enum_widened_is_non_breaking(self):
        base = response_doc({"type": "string", "enum": ["a"]})
        cand = response_doc({"type": "string", "enum": ["a", "b"]})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "enum_value_added")
        self.assertEqual(change.severity, NON_BREAKING)

    def test_nested_object_field_removed_is_reported_at_nested_location(self):
        base = body_doc({
            "type": "object",
            "properties": {
                "address": {
                    "type": "object",
                    "properties": {"zip": {"type": "string"}, "city": {"type": "string"}},
                }
            },
        })
        cand = body_doc({
            "type": "object",
            "properties": {"address": {"type": "object", "properties": {"zip": {"type": "string"}}}},
        })
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_field_removed")
        self.assertEqual(change.location, "POST /users requestBody[application/json].address.city")

    def test_nested_required_field_is_breaking(self):
        base = body_doc({
            "type": "object",
            "properties": {"address": {"type": "object", "properties": {"zip": {"type": "string"}}}},
        })
        cand = body_doc({
            "type": "object",
            "properties": {"address": {"type": "object", "properties": {"zip": {"type": "string"}}, "required": ["zip"]}},
        })
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_field_became_required")
        self.assertEqual(change.severity, BREAKING)
        self.assertEqual(change.location, "POST /users requestBody[application/json].address.zip")

    def test_nested_array_items_are_compared(self):
        base = body_doc({"type": "array", "items": {"type": "object", "properties": {"id": {"type": "integer"}}}})
        cand = body_doc({"type": "array", "items": {"type": "object", "properties": {"id": {"type": "string"}}}})
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "type_changed")
        self.assertEqual(change.location, "POST /users requestBody[application/json][].id")

    def test_ref_to_component_schema_is_followed(self):
        components = {"schemas": {"User": {"type": "object", "properties": {"id": {"type": "integer"}}}}}
        base = body_doc({"$ref": "#/components/schemas/User"})
        base["components"] = components
        cand = body_doc({"$ref": "#/components/schemas/User"})
        cand["components"] = {"schemas": {"User": {"type": "object", "properties": {}}}}
        change = only(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_field_removed")
        self.assertEqual(change.location, "POST /users requestBody[application/json].id")

    def test_recursive_schema_terminates(self):
        node = {"type": "object", "properties": {"name": {"type": "string"}}}
        node["properties"]["child"] = {"$ref": "#/components/schemas/Node"}
        base = body_doc({"$ref": "#/components/schemas/Node"})
        base["components"] = {"schemas": {"Node": node}}
        cand = copy.deepcopy(base)
        cand["components"]["schemas"]["Node"]["properties"]["name"] = {"type": "integer"}
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), ["type_changed"])


class TestReportContract(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        base = body_doc({"type": "object", "properties": {"name": {"type": "string"}}})
        report = compare_openapi(base, copy.deepcopy(base))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_non_breaking_only_report_has_no_breaking_gate(self):
        report = compare_openapi(doc({}), doc({"/users": {"get": op()}}))
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(report.breaking_changes, ())
        self.assertEqual(len(report.non_breaking_changes), 1)

    def test_changes_are_sorted_and_deterministic(self):
        base = doc({
            "/b": {"get": op()},
            "/a": {"get": op(), "post": op()},
        })
        cand = doc({
            "/c": {"get": op()},
            "/a": {"get": op()},
        })
        first = compare_openapi(base, cand)
        second = compare_openapi(copy.deepcopy(base), copy.deepcopy(cand))
        self.assertEqual(first, second)
        keys = [(c.location, c.kind, c.detail) for c in first.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(
            [c.kind for c in first.changes],
            ["path_removed", "path_added", "operation_removed"],
        )

    def test_to_dict_is_serialisable(self):
        report = compare_openapi(doc({"/a": {"get": op()}}), doc({}))
        data = report.to_dict()
        self.assertTrue(data["has_breaking_changes"])
        self.assertEqual(data["changes"][0]["kind"], "path_removed")
        self.assertIsInstance(report.changes[0], OpenApiChange)

    def test_non_mapping_input_raises_type_error(self):
        with self.assertRaises(TypeError):
            compare_openapi([], doc({}))
        with self.assertRaises(TypeError):
            compare_openapi(doc({}), "nope")


if __name__ == "__main__":
    unittest.main()
