import copy
import unittest

from repo_ready.openapi_diff_d27o9a_002 import (
    CHANGE_KINDS,
    HTTP_METHODS,
    OpenApiChange,
    OpenApiDiffReport,
    diff_openapi,
)


def _doc(paths=None, components=None):
    doc = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths or {}}
    if components is not None:
        doc["components"] = components
    return doc


def _op(parameters=None, request_schema=None, responses=None, request_required=None):
    op = {"responses": responses if responses is not None else {"200": _json_response({"type": "object"})}}
    if parameters is not None:
        op["parameters"] = parameters
    if request_schema is not None:
        body = {"content": {"application/json": {"schema": request_schema}}}
        if request_required is not None:
            body["required"] = request_required
        op["requestBody"] = body
    return op


def _json_response(schema):
    return {"description": "ok", "content": {"application/json": {"schema": schema}}}


def _one(base, candidate):
    """Diff two documents and return the single change, failing otherwise."""
    changes = diff_openapi(base, candidate).changes
    if len(changes) != 1:
        raise AssertionError(f"expected one change, got {changes}")
    return changes[0]


def _kinds(base, candidate):
    return [(c.kind, c.breaking) for c in diff_openapi(base, candidate).changes]


def _post(schema, responses=None, required=None):
    return _doc({"/items": {"post": _op(request_schema=schema, responses=responses, request_required=required)}})


class TestIdentityAndReport(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        doc = _doc({"/a": {"get": _op(parameters=[{"name": "q", "in": "query", "schema": {"type": "string"}}])}})
        report = diff_openapi(doc, copy.deepcopy(doc))
        self.assertEqual(report.changes, ())
        self.assertIs(report.has_breaking_changes, False)

    def test_report_type_and_change_type(self):
        base = _doc({"/a": {"get": _op()}})
        report = diff_openapi(base, _doc())
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertIsInstance(report.changes[0], OpenApiChange)

    def test_non_mapping_input_raises(self):
        with self.assertRaises(TypeError):
            diff_openapi("{}", _doc())

    def test_unresolvable_ref_raises(self):
        base = _post({"$ref": "#/components/schemas/Missing"})
        with self.assertRaises(ValueError):
            diff_openapi(base, base)

    def test_remote_ref_raises(self):
        base = _post({"$ref": "other.yaml#/Thing"})
        with self.assertRaises(ValueError):
            diff_openapi(base, base)

    def test_changes_are_sorted_regardless_of_input_order(self):
        base = _doc({"/b": {"get": _op()}, "/a": {"get": _op()}, "/c": {"get": _op()}})
        cand = _doc()
        forward = diff_openapi(base, cand)
        reordered_base = _doc({"/c": {"get": _op()}, "/a": {"get": _op()}, "/b": {"get": _op()}})
        backward = diff_openapi(reordered_base, cand)
        self.assertEqual(forward, backward)
        self.assertEqual([c.path for c in forward.changes], ["/a", "/b", "/c"])

    def test_multiple_changes_on_one_path_are_sorted_by_method(self):
        base = _doc({"/a": {"get": _op(), "post": _op(), "delete": _op()}})
        cand = _doc({"/a": {}})
        report = diff_openapi(base, cand)
        self.assertEqual([c.method for c in report.changes], ["delete", "get", "post"])
        self.assertTrue(all(c.kind == "operation_removed" for c in report.changes))

    def test_change_kinds_cover_all_kinds_emitted(self):
        self.assertEqual(len(CHANGE_KINDS), len(set(CHANGE_KINDS)))
        self.assertEqual(HTTP_METHODS, ("get", "put", "post", "delete", "options", "head", "patch", "trace"))


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        base = _doc({"/users": {"get": _op()}})
        change = _one(base, _doc())
        self.assertEqual(change.kind, "path_removed")
        self.assertTrue(change.breaking)
        self.assertIsNone(change.method)
        self.assertTrue(diff_openapi(base, _doc()).has_breaking_changes)

    def test_removed_path_reports_only_the_path_not_its_operations(self):
        base = _doc({"/users": {"get": _op(), "post": _op()}})
        self.assertEqual(len(diff_openapi(base, _doc()).changes), 1)

    def test_removed_method_is_breaking(self):
        base = _doc({"/users": {"get": _op(), "delete": _op()}})
        cand = _doc({"/users": {"get": _op()}})
        change = _one(base, cand)
        self.assertEqual(change.kind, "operation_removed")
        self.assertEqual(change.method, "delete")
        self.assertTrue(change.breaking)

    def test_removed_status_code_is_breaking(self):
        base = _doc({"/a": {"get": _op(responses={"200": {"description": "ok"}, "404": {"description": "no"}})}})
        cand = _doc({"/a": {"get": _op(responses={"200": {"description": "ok"}})}})
        change = _one(base, cand)
        self.assertEqual(change.kind, "response_removed")
        self.assertEqual(change.target, "responses[404]")
        self.assertTrue(change.breaking)

    def test_removed_request_media_type_is_breaking(self):
        base = _doc({"/a": {"post": {"requestBody": {"content": {
            "application/json": {"schema": {"type": "object"}},
            "application/xml": {"schema": {"type": "object"}},
        }}, "responses": {}}}})
        cand = _doc({"/a": {"post": {"requestBody": {"content": {
            "application/json": {"schema": {"type": "object"}},
        }}, "responses": {}}}})
        change = _one(base, cand)
        self.assertEqual(change.kind, "request_media_type_removed")
        self.assertTrue(change.breaking)

    def test_removed_response_media_type_is_breaking(self):
        base = _doc({"/a": {"get": _op(responses={"200": {"description": "ok", "content": {
            "application/json": {"schema": {"type": "object"}},
            "text/csv": {"schema": {"type": "string"}},
        }}})}})
        cand = _doc({"/a": {"get": _op(responses={"200": {"description": "ok", "content": {
            "application/json": {"schema": {"type": "object"}},
        }}})}})
        change = _one(base, cand)
        self.assertEqual(change.kind, "response_media_type_removed")
        self.assertTrue(change.breaking)


class TestAdditions(unittest.TestCase):
    def test_added_path_is_non_breaking(self):
        change = _one(_doc(), _doc({"/new": {"get": _op()}}))
        self.assertEqual((change.kind, change.breaking), ("path_added", False))

    def test_added_method_is_non_breaking(self):
        base = _doc({"/a": {"get": _op()}})
        cand = _doc({"/a": {"get": _op(), "post": _op()}})
        change = _one(base, cand)
        self.assertEqual((change.kind, change.method, change.breaking), ("operation_added", "post", False))

    def test_added_status_code_is_non_breaking(self):
        base = _doc({"/a": {"get": _op(responses={"200": {"description": "ok"}})}})
        cand = _doc({"/a": {"get": _op(responses={"200": {"description": "ok"}, "202": {"description": "later"}})}})
        change = _one(base, cand)
        self.assertEqual((change.kind, change.target, change.breaking), ("response_added", "responses[202]", False))

    def test_added_response_property_is_non_breaking(self):
        base = _doc({"/a": {"get": _op(responses={"200": _json_response(
            {"type": "object", "properties": {"id": {"type": "string"}}})})}})
        cand = _doc({"/a": {"get": _op(responses={"200": _json_response(
            {"type": "object", "properties": {"id": {"type": "string"}, "name": {"type": "string"}}})})}})
        change = _one(base, cand)
        self.assertEqual((change.kind, change.target, change.breaking), (
            "response_property_added", "responses[200][application/json].name", False))

    def test_added_request_body_is_non_breaking_when_optional(self):
        base = _doc({"/a": {"post": _op()}})
        cand = _doc({"/a": {"post": _op(request_schema={"type": "object"}, request_required=False)}})
        self.assertEqual(_kinds(base, cand), [("request_body_added", False)])

    def test_added_media_type_is_non_breaking(self):
        base = _doc({"/a": {"post": _op(request_schema={"type": "object"})}})
        cand = _doc({"/a": {"post": {"requestBody": {"content": {
            "application/json": {"schema": {"type": "object"}},
            "text/plain": {"schema": {"type": "string"}},
        }}, "responses": {"200": _json_response({"type": "object"})}}}})
        self.assertEqual(_kinds(base, cand), [("request_media_type_added", False)])


class TestNewlyRequiredParameters(unittest.TestCase):
    def test_new_required_query_parameter_is_breaking(self):
        base = _doc({"/a": {"get": _op(parameters=[])}})
        cand = _doc({"/a": {"get": _op(parameters=[{"name": "tenant", "in": "query", "required": True,
                                                    "schema": {"type": "string"}}])}})
        change = _one(base, cand)
        self.assertEqual((change.kind, change.target, change.breaking), (
            "parameter_added_required", "parameter query:tenant", True))

    def test_new_required_header_parameter_is_breaking(self):
        base = _doc({"/a": {"get": _op(parameters=[])}})
        cand = _doc({"/a": {"get": _op(parameters=[{"name": "X-Key", "in": "header", "required": True,
                                                    "schema": {"type": "string"}}])}})
        self.assertEqual(_kinds(base, cand), [("parameter_added_required", True)])

    def test_new_path_parameter_counts_as_required(self):
        base = _doc({"/a/{id}": {"get": _op(parameters=[])}})
        cand = _doc({"/a/{id}": {"get": _op(parameters=[{"name": "id", "in": "path",
                                                         "schema": {"type": "string"}}])}})
        self.assertEqual(_kinds(base, cand), [("parameter_added_required", True)])

    def test_optional_parameter_became_required_is_breaking(self):
        base = _doc({"/a": {"get": _op(parameters=[{"name": "q", "in": "query", "schema": {"type": "string"}}])}})
        cand = _doc({"/a": {"get": _op(parameters=[{"name": "q", "in": "query", "required": True,
                                                    "schema": {"type": "string"}}])}})
        self.assertEqual(_kinds(base, cand), [("parameter_made_required", True)])

    def test_required_parameter_became_optional_is_non_breaking(self):
        base = _doc({"/a": {"get": _op(parameters=[{"name": "q", "in": "query", "required": True,
                                                    "schema": {"type": "string"}}])}})
        cand = _doc({"/a": {"get": _op(parameters=[{"name": "q", "in": "query",
                                                    "schema": {"type": "string"}}])}})
        self.assertEqual(_kinds(base, cand), [("parameter_made_optional", False)])

    def test_new_optional_parameter_is_non_breaking(self):
        base = _doc({"/a": {"get": _op(parameters=[])}})
        cand = _doc({"/a": {"get": _op(parameters=[{"name": "page", "in": "query",
                                                    "schema": {"type": "integer"}}])}})
        self.assertEqual(_kinds(base, cand), [("parameter_added", False)])

    def test_removed_parameter_is_non_breaking(self):
        base = _doc({"/a": {"get": _op(parameters=[{"name": "page", "in": "query",
                                                    "schema": {"type": "integer"}}])}})
        cand = _doc({"/a": {"get": _op(parameters=[])}})
        self.assertEqual(_kinds(base, cand), [("parameter_removed", False)])

    def test_path_level_parameter_is_inherited(self):
        base = _doc({"/a": {"parameters": [{"name": "q", "in": "query", "schema": {"type": "string"}}],
                            "get": _op()}})
        cand = _doc({"/a": {"parameters": [{"name": "q", "in": "query", "required": True,
                                            "schema": {"type": "string"}}], "get": _op()}})
        self.assertEqual(_kinds(base, cand), [("parameter_made_required", True)])

    def test_parameter_ref_is_resolved(self):
        components = {"parameters": {"Limit": {"name": "limit", "in": "query", "schema": {"type": "integer"}}}}
        base = _doc({"/a": {"get": _op(parameters=[{"$ref": "#/components/parameters/Limit"}])}}, components)
        cand_components = {"parameters": {"Limit": {"name": "limit", "in": "query", "required": True,
                                                    "schema": {"type": "integer"}}}}
        cand = _doc({"/a": {"get": _op(parameters=[{"$ref": "#/components/parameters/Limit"}])}}, cand_components)
        self.assertEqual(_kinds(base, cand), [("parameter_made_required", True)])


class TestRequestBodyRequirement(unittest.TestCase):
    def test_request_body_became_required_is_breaking(self):
        base = _post({"type": "object"}, required=False)
        cand = _post({"type": "object"}, required=True)
        self.assertEqual(_kinds(base, cand), [("request_body_made_required", True)])

    def test_new_required_request_body_is_breaking(self):
        base = _doc({"/a": {"post": _op()}})
        cand = _doc({"/a": {"post": _op(request_schema={"type": "object"}, request_required=True)}})
        self.assertEqual(_kinds(base, cand), [("request_body_added_required", True)])

    def test_request_body_made_optional_is_non_breaking(self):
        base = _post({"type": "object"}, required=True)
        cand = _post({"type": "object"}, required=False)
        self.assertEqual(_kinds(base, cand), [("request_body_made_optional", False)])

    def test_removed_request_body_is_non_breaking(self):
        base = _post({"type": "object"})
        cand = _doc({"/items": {"post": {"responses": {"200": _json_response({"type": "object"})}}}})
        self.assertEqual(_kinds(base, cand), [("request_body_removed", False)])


class TestRequestSchemaFields(unittest.TestCase):
    def test_new_required_request_field_is_breaking(self):
        base = _post({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = _post({"type": "object", "properties": {"name": {"type": "string"},
                                                       "email": {"type": "string"}},
                      "required": ["email"]})
        change = _one(base, cand)
        self.assertEqual((change.kind, change.breaking), ("request_field_added_required", True))
        self.assertEqual(change.target, "requestBody[application/json].email")

    def test_field_made_required_is_breaking(self):
        base = _post({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = _post({"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]})
        self.assertEqual(_kinds(base, cand), [("request_field_made_required", True)])

    def test_field_made_optional_is_non_breaking(self):
        base = _post({"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]})
        cand = _post({"type": "object", "properties": {"name": {"type": "string"}}})
        self.assertEqual(_kinds(base, cand), [("request_field_made_optional", False)])

    def test_additive_optional_field_is_non_breaking(self):
        base = _post({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = _post({"type": "object", "properties": {"name": {"type": "string"},
                                                       "nickname": {"type": "string"}}})
        change = _one(base, cand)
        self.assertEqual((change.kind, change.breaking), ("request_field_added", False))

    def test_removed_request_field_is_non_breaking(self):
        base = _post({"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}}})
        cand = _post({"type": "object", "properties": {"name": {"type": "string"}}})
        self.assertEqual(_kinds(base, cand), [("request_field_removed", False)])

    def test_changed_request_field_type_is_breaking(self):
        base = _post({"type": "object", "properties": {"age": {"type": "integer"}}})
        cand = _post({"type": "object", "properties": {"age": {"type": "string"}}})
        change = _one(base, cand)
        self.assertEqual((change.kind, change.target, change.breaking), (
            "type_changed", "requestBody[application/json].age", True))

    def test_request_enum_gained_value_is_non_breaking(self):
        base = _post({"type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}}})
        cand = _post({"type": "object", "properties": {"color": {"type": "string", "enum": ["red", "blue"]}}})
        self.assertEqual(_kinds(base, cand), [("enum_widened", False)])

    def test_request_enum_removed_altogether_is_non_breaking(self):
        base = _post({"type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}}})
        cand = _post({"type": "object", "properties": {"color": {"type": "string"}}})
        self.assertEqual(_kinds(base, cand), [("enum_widened", False)])

    def test_request_enum_added_where_none_is_breaking(self):
        base = _post({"type": "object", "properties": {"color": {"type": "string"}}})
        cand = _post({"type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}}})
        self.assertEqual(_kinds(base, cand), [("enum_narrowed", True)])

    def test_request_enum_value_removed_is_breaking(self):
        base = _post({"type": "object", "properties": {"color": {"type": "string", "enum": ["red", "blue"]}}})
        cand = _post({"type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}}})
        self.assertEqual(_kinds(base, cand), [("enum_narrowed", True)])

    def test_enum_reordered_only_is_not_a_change(self):
        base = _post({"type": "object", "properties": {"color": {"type": "string", "enum": ["red", "blue"]}}})
        cand = _post({"type": "object", "properties": {"color": {"type": "string", "enum": ["blue", "red"]}}})
        self.assertEqual(diff_openapi(base, cand).changes, ())

    def test_parameter_enum_added_where_none_is_breaking(self):
        base = _doc({"/a": {"get": _op(parameters=[{"name": "sort", "in": "query", "schema": {"type": "string"}}])}})
        cand = _doc({"/a": {"get": _op(parameters=[{"name": "sort", "in": "query",
                                                    "schema": {"type": "string", "enum": ["asc", "desc"]}}])}})
        change = _one(base, cand)
        self.assertEqual((change.kind, change.target, change.breaking), (
            "enum_narrowed", "parameter query:sort", True))

    def test_parameter_type_changed_is_breaking(self):
        base = _doc({"/a": {"get": _op(parameters=[{"name": "n", "in": "query", "schema": {"type": "integer"}}])}})
        cand = _doc({"/a": {"get": _op(parameters=[{"name": "n", "in": "query", "schema": {"type": "string"}}])}})
        self.assertEqual(_kinds(base, cand), [("type_changed", True)])


class TestResponseSchemaFields(unittest.TestCase):
    def test_removed_response_property_is_breaking(self):
        base = _doc({"/a": {"get": _op(responses={"200": _json_response(
            {"type": "object", "properties": {"id": {"type": "string"}, "name": {"type": "string"}}})})}})
        cand = _doc({"/a": {"get": _op(responses={"200": _json_response(
            {"type": "object", "properties": {"id": {"type": "string"}}})})}})
        change = _one(base, cand)
        self.assertEqual((change.kind, change.target, change.breaking), (
            "response_property_removed", "responses[200][application/json].name", True))

    def test_response_enum_narrowed_is_breaking(self):
        base = _doc({"/a": {"get": _op(responses={"200": _json_response(
            {"type": "object", "properties": {"s": {"type": "string", "enum": ["a", "b"]}}})})}})
        cand = _doc({"/a": {"get": _op(responses={"200": _json_response(
            {"type": "object", "properties": {"s": {"type": "string", "enum": ["a"]}}})})}})
        self.assertEqual(_kinds(base, cand), [("enum_narrowed", True)])

    def test_response_enum_added_where_none_is_breaking(self):
        base = _doc({"/a": {"get": _op(responses={"200": _json_response(
            {"type": "object", "properties": {"s": {"type": "string"}}})})}})
        cand = _doc({"/a": {"get": _op(responses={"200": _json_response(
            {"type": "object", "properties": {"s": {"type": "string", "enum": ["a"]}}})})}})
        self.assertEqual(_kinds(base, cand), [("enum_narrowed", True)])

    def test_response_enum_gained_value_is_non_breaking(self):
        base = _doc({"/a": {"get": _op(responses={"200": _json_response(
            {"type": "object", "properties": {"s": {"type": "string", "enum": ["a"]}}})})}})
        cand = _doc({"/a": {"get": _op(responses={"200": _json_response(
            {"type": "object", "properties": {"s": {"type": "string", "enum": ["a", "b"]}}})})}})
        self.assertEqual(_kinds(base, cand), [("enum_widened", False)])

    def test_response_enum_removed_altogether_is_non_breaking(self):
        base = _doc({"/a": {"get": _op(responses={"200": _json_response(
            {"type": "object", "properties": {"s": {"type": "string", "enum": ["a"]}}})})}})
        cand = _doc({"/a": {"get": _op(responses={"200": _json_response(
            {"type": "object", "properties": {"s": {"type": "string"}}})})}})
        self.assertEqual(_kinds(base, cand), [("enum_widened", False)])

    def test_response_required_change_is_not_reported(self):
        base = _doc({"/a": {"get": _op(responses={"200": _json_response(
            {"type": "object", "properties": {"id": {"type": "string"}}})})}})
        cand = _doc({"/a": {"get": _op(responses={"200": _json_response(
            {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]})})}})
        self.assertEqual(diff_openapi(base, cand).changes, ())


class TestNestedSchemaDiffs(unittest.TestCase):
    def test_nested_object_field_added_required_is_breaking(self):
        base = _post({"type": "object", "properties": {"address": {"type": "object", "properties": {
            "city": {"type": "string"}}}}})
        cand = _post({"type": "object", "properties": {"address": {"type": "object", "properties": {
            "city": {"type": "string"}, "zip": {"type": "string"}}, "required": ["zip"]}}})
        change = _one(base, cand)
        self.assertEqual((change.kind, change.target, change.breaking), (
            "request_field_added_required", "requestBody[application/json].address.zip", True))

    def test_nested_object_field_added_optional_is_non_breaking(self):
        base = _post({"type": "object", "properties": {"address": {"type": "object", "properties": {
            "city": {"type": "string"}}}}})
        cand = _post({"type": "object", "properties": {"address": {"type": "object", "properties": {
            "city": {"type": "string"}, "zip": {"type": "string"}}}}})
        self.assertEqual(_kinds(base, cand), [("request_field_added", False)])

    def test_nested_response_property_removed_is_breaking(self):
        base = _doc({"/a": {"get": _op(responses={"200": _json_response({"type": "object", "properties": {
            "owner": {"type": "object", "properties": {"id": {"type": "string"}, "email": {"type": "string"}}}}})})}})
        cand = _doc({"/a": {"get": _op(responses={"200": _json_response({"type": "object", "properties": {
            "owner": {"type": "object", "properties": {"id": {"type": "string"}}}}})})}})
        change = _one(base, cand)
        self.assertEqual((change.kind, change.target, change.breaking), (
            "response_property_removed", "responses[200][application/json].owner.email", True))

    def test_array_item_field_added_required_is_breaking(self):
        base = _post({"type": "object", "properties": {"tags": {"type": "array", "items": {
            "type": "object", "properties": {"label": {"type": "string"}}}}}})
        cand = _post({"type": "object", "properties": {"tags": {"type": "array", "items": {
            "type": "object", "properties": {"label": {"type": "string"}, "color": {"type": "string"}},
            "required": ["color"]}}}})
        change = _one(base, cand)
        self.assertEqual((change.kind, change.target), (
            "request_field_added_required", "requestBody[application/json].tags[].color"))
        self.assertTrue(change.breaking)

    def test_refs_in_components_are_resolved_for_nested_diffs(self):
        components_base = {"schemas": {"Address": {"type": "object", "properties": {
            "city": {"type": "string"}}}}}
        components_cand = {"schemas": {"Address": {"type": "object", "properties": {
            "city": {"type": "string"}}, "required": ["city"]}}}
        base = _doc({"/a": {"post": _op(request_schema={"$ref": "#/components/schemas/Address"})}}, components_base)
        cand = _doc({"/a": {"post": _op(request_schema={"$ref": "#/components/schemas/Address"})}}, components_cand)
        change = _one(base, cand)
        self.assertEqual((change.kind, change.target), (
            "request_field_made_required", "requestBody[application/json].city"))

    def test_recursive_schema_terminates(self):
        components = {"schemas": {"Node": {"type": "object", "properties": {
            "value": {"type": "string"},
            "children": {"type": "array", "items": {"$ref": "#/components/schemas/Node"}},
        }}}}
        base = _doc({"/a": {"post": _op(request_schema={"$ref": "#/components/schemas/Node"})}}, components)
        cand_components = copy.deepcopy(components)
        cand_components["schemas"]["Node"]["properties"]["depth"] = {"type": "integer"}
        cand = _doc({"/a": {"post": _op(request_schema={"$ref": "#/components/schemas/Node"})}}, cand_components)
        self.assertEqual(_kinds(base, cand), [("request_field_added", False)])


if __name__ == "__main__":
    unittest.main()
