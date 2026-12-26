import copy
import unittest

from repo_ready.openapi_diff_d26o7a_138 import (
    HTTP_METHODS,
    ChangeRecord,
    OpenApiDiffReport,
    compare_openapi_specs,
)


def _doc(paths, **components):
    doc = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths}
    if components:
        doc["components"] = components
    return doc


def _json_body(schema, required=None):
    body = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        body["required"] = required
    return body


def _ok(schema):
    return {"200": {"description": "ok", "content": {"application/json": {"schema": schema}}}}


def _change(report, kind):
    """Return the single change of ``kind``, failing if there is not exactly one."""
    matches = [c for c in report.changes if c.kind == kind]
    if len(matches) != 1:
        raise AssertionError(f"expected one {kind}, got {[c.kind for c in report.changes]}")
    return matches[0]


def _kinds(report):
    return sorted((c.kind, c.breaking) for c in report.changes)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        base = _doc({"/users": {"get": {}}, "/pets": {"get": {}}})
        cand = _doc({"/users": {"get": {}}})
        report = compare_openapi_specs(base, cand)
        change = _change(report, "path_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.path, "/pets")
        self.assertIsNone(change.method)
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method_is_breaking(self):
        base = _doc({"/users": {"get": {}, "delete": {}}})
        cand = _doc({"/users": {"get": {}}})
        report = compare_openapi_specs(base, cand)
        change = _change(report, "operation_removed")
        self.assertTrue(change.breaking)
        self.assertEqual((change.path, change.method), ("/users", "delete"))
        self.assertEqual(len(report.changes), 1)

    def test_removed_response_status_is_breaking(self):
        base = _doc({"/u": {"get": {"responses": {"200": {"description": "ok"}, "404": {"description": "nf"}}}}})
        cand = _doc({"/u": {"get": {"responses": {"200": {"description": "ok"}}}}})
        report = compare_openapi_specs(base, cand)
        change = _change(report, "response_status_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "responses.404")

    def test_removed_response_property_is_breaking(self):
        base = _doc({"/u": {"get": {"responses": _ok({
            "type": "object", "properties": {"id": {"type": "integer"}, "email": {"type": "string"}},
        })}}})
        cand = _doc({"/u": {"get": {"responses": _ok({
            "type": "object", "properties": {"id": {"type": "integer"}},
        })}}})
        report = compare_openapi_specs(base, cand)
        change = _change(report, "response_property_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "responses.200.application/json.email")

    def test_removed_media_type_is_breaking(self):
        base = _doc({"/u": {"get": {"responses": {"200": {"description": "ok", "content": {
            "application/json": {"schema": {"type": "object"}},
            "application/xml": {"schema": {"type": "object"}},
        }}}}}})
        cand = _doc({"/u": {"get": {"responses": {"200": {"description": "ok", "content": {
            "application/json": {"schema": {"type": "object"}},
        }}}}}})
        report = compare_openapi_specs(base, cand)
        change = _change(report, "media_type_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "responses.200.application/xml")


class TestRequiredAndOptionalChanges(unittest.TestCase):
    def test_newly_required_query_parameter_is_breaking(self):
        base = _doc({"/u": {"get": {"parameters": [{"name": "q", "in": "query"}]}}})
        cand = _doc({"/u": {"get": {"parameters": [
            {"name": "q", "in": "query"},
            {"name": "page", "in": "query", "required": True},
        ]}}})
        report = compare_openapi_specs(base, cand)
        change = _change(report, "parameter_added_required")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "parameters.query.page")

    def test_optional_parameter_made_required_is_breaking(self):
        base = _doc({"/u": {"get": {"parameters": [{"name": "q", "in": "query"}]}}})
        cand = _doc({"/u": {"get": {"parameters": [{"name": "q", "in": "query", "required": True}]}}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("parameter_made_required", True)])

    def test_path_parameter_is_always_required(self):
        base = _doc({"/u/{id}": {"get": {"parameters": []}}})
        cand = _doc({"/u/{id}": {"get": {"parameters": [{"name": "id", "in": "path"}]}}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("parameter_added_required", True)])

    def test_path_level_parameters_are_inherited_by_operations(self):
        base = _doc({"/u/{id}": {"parameters": [{"name": "id", "in": "path", "required": True}],
                                 "get": {}}})
        cand = _doc({"/u/{id}": {"parameters": [{"name": "id", "in": "path", "required": True}],
                                 "get": {}}})
        self.assertEqual(compare_openapi_specs(base, cand).changes, ())

    def test_parameter_made_optional_is_non_breaking(self):
        base = _doc({"/u": {"get": {"parameters": [{"name": "q", "in": "query", "required": True}]}}})
        cand = _doc({"/u": {"get": {"parameters": [{"name": "q", "in": "query"}]}}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("parameter_made_optional", False)])

    def test_removed_parameter_is_non_breaking(self):
        base = _doc({"/u": {"get": {"parameters": [{"name": "q", "in": "query"}]}}})
        cand = _doc({"/u": {"get": {"parameters": []}}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("parameter_removed", False)])

    def test_added_optional_parameter_is_non_breaking(self):
        base = _doc({"/u": {"get": {}}})
        cand = _doc({"/u": {"get": {"parameters": [{"name": "q", "in": "query"}]}}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("parameter_added_optional", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_newly_required_request_field_is_breaking(self):
        base = _doc({"/u": {"post": {"requestBody": _json_body({
            "type": "object", "properties": {"name": {"type": "string"}},
        })}}})
        cand = _doc({"/u": {"post": {"requestBody": _json_body({
            "type": "object", "properties": {"name": {"type": "string"}, "email": {"type": "string"}},
            "required": ["email"],
        })}}})
        report = compare_openapi_specs(base, cand)
        change = _change(report, "request_field_added_required")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "requestBody.application/json.email")

    def test_existing_optional_request_field_made_required_is_breaking(self):
        base = _doc({"/u": {"post": {"requestBody": _json_body({
            "type": "object", "properties": {"name": {"type": "string"}},
        })}}})
        cand = _doc({"/u": {"post": {"requestBody": _json_body({
            "type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"],
        })}}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("request_field_made_required", True)])

    def test_request_field_made_optional_is_non_breaking(self):
        base = _doc({"/u": {"post": {"requestBody": _json_body({
            "type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"],
        })}}})
        cand = _doc({"/u": {"post": {"requestBody": _json_body({
            "type": "object", "properties": {"name": {"type": "string"}},
        })}}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("request_field_made_optional", False)])

    def test_request_body_made_required_is_breaking(self):
        base = _doc({"/u": {"post": {"requestBody": _json_body({"type": "object"}, required=False)}}})
        cand = _doc({"/u": {"post": {"requestBody": _json_body({"type": "object"}, required=True)}}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("request_body_made_required", True)])

    def test_added_required_request_body_is_breaking(self):
        base = _doc({"/u": {"post": {}}})
        cand = _doc({"/u": {"post": {"requestBody": _json_body({"type": "object"}, required=True)}}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("request_body_added", True)])

    def test_added_optional_request_body_is_non_breaking(self):
        base = _doc({"/u": {"post": {}}})
        cand = _doc({"/u": {"post": {"requestBody": _json_body({"type": "object"})}}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("request_body_added", False)])

    def test_request_body_made_optional_is_non_breaking(self):
        base = _doc({"/u": {"post": {"requestBody": _json_body({"type": "object"}, required=True)}}})
        cand = _doc({"/u": {"post": {"requestBody": _json_body({"type": "object"}, required=False)}}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("request_body_made_optional", False)])


class TestAdditiveAndHarmlessChanges(unittest.TestCase):
    def test_added_optional_request_field_is_non_breaking(self):
        base = _doc({"/u": {"post": {"requestBody": _json_body({
            "type": "object", "properties": {"name": {"type": "string"}},
        })}}})
        cand = _doc({"/u": {"post": {"requestBody": _json_body({
            "type": "object", "properties": {"name": {"type": "string"}, "nickname": {"type": "string"}},
        })}}})
        report = compare_openapi_specs(base, cand)
        change = _change(report, "request_field_added_optional")
        self.assertFalse(change.breaking)
        self.assertFalse(report.has_breaking_changes)

    def test_added_optional_response_property_is_non_breaking(self):
        base = _doc({"/u": {"get": {"responses": _ok({
            "type": "object", "properties": {"id": {"type": "integer"}},
        })}}})
        cand = _doc({"/u": {"get": {"responses": _ok({
            "type": "object", "properties": {"id": {"type": "integer"}, "name": {"type": "string"}},
        })}}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("response_property_added", False)])

    def test_removed_request_field_is_non_breaking(self):
        base = _doc({"/u": {"post": {"requestBody": _json_body({
            "type": "object", "properties": {"name": {"type": "string"}, "old": {"type": "string"}},
        })}}})
        cand = _doc({"/u": {"post": {"requestBody": _json_body({
            "type": "object", "properties": {"name": {"type": "string"}},
        })}}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("request_field_removed", False)])

    def test_added_path_is_non_breaking(self):
        base = _doc({"/u": {"get": {}}})
        cand = _doc({"/u": {"get": {}}, "/p": {"get": {}}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("path_added", False)])

    def test_added_method_is_non_breaking(self):
        base = _doc({"/u": {"get": {}}})
        cand = _doc({"/u": {"get": {}, "put": {}}})
        report = compare_openapi_specs(base, cand)
        change = _change(report, "operation_added")
        self.assertFalse(change.breaking)
        self.assertEqual(change.method, "put")

    def test_added_response_status_is_non_breaking(self):
        base = _doc({"/u": {"get": {"responses": {"200": {"description": "ok"}}}}})
        cand = _doc({"/u": {"get": {"responses": {
            "200": {"description": "ok"}, "404": {"description": "nf"},
        }}}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("response_status_added", False)])

    def test_request_enum_gained_value_is_non_breaking(self):
        base = _doc({"/u": {"get": {"parameters": [
            {"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc"]}},
        ]}}})
        cand = _doc({"/u": {"get": {"parameters": [
            {"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc", "desc"]}},
        ]}}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("enum_widened", False)])

    def test_request_enum_removed_altogether_is_non_breaking(self):
        base = _doc({"/u": {"post": {"requestBody": _json_body({
            "type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}},
        })}}})
        cand = _doc({"/u": {"post": {"requestBody": _json_body({
            "type": "object", "properties": {"color": {"type": "string"}},
        })}}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("enum_removed", False)])

    def test_enum_added_to_parameter_that_had_none_is_breaking(self):
        base = _doc({"/u": {"get": {"parameters": [{"name": "sort", "in": "query", "schema": {"type": "string"}}]}}})
        cand = _doc({"/u": {"get": {"parameters": [
            {"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc"]}},
        ]}}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("enum_added", True)])

    def test_enum_added_to_request_field_that_had_none_is_breaking(self):
        base = _doc({"/u": {"post": {"requestBody": _json_body({
            "type": "object", "properties": {"color": {"type": "string"}},
        })}}})
        cand = _doc({"/u": {"post": {"requestBody": _json_body({
            "type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}},
        })}}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("enum_added", True)])

    def test_new_optional_field_with_enum_is_not_breaking(self):
        base = _doc({"/u": {"post": {"requestBody": _json_body({"type": "object", "properties": {}})}}})
        cand = _doc({"/u": {"post": {"requestBody": _json_body({
            "type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}},
        })}}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("request_field_added_optional", False)])

    def test_request_enum_narrowed_is_breaking(self):
        base = _doc({"/u": {"get": {"parameters": [
            {"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc", "desc"]}},
        ]}}})
        cand = _doc({"/u": {"get": {"parameters": [
            {"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc"]}},
        ]}}})
        report = compare_openapi_specs(base, cand)
        change = _change(report, "enum_narrowed")
        self.assertTrue(change.breaking)
        self.assertIn("'desc'", change.message)

    def test_response_enum_narrowed_is_breaking(self):
        base = _doc({"/u": {"get": {"responses": _ok({
            "type": "object", "properties": {"state": {"type": "string", "enum": ["on", "off"]}},
        })}}})
        cand = _doc({"/u": {"get": {"responses": _ok({
            "type": "object", "properties": {"state": {"type": "string", "enum": ["on"]}},
        })}}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("enum_narrowed", True)])

    def test_response_enum_widened_is_non_breaking(self):
        base = _doc({"/u": {"get": {"responses": _ok({
            "type": "object", "properties": {"state": {"type": "string", "enum": ["on"]}},
        })}}})
        cand = _doc({"/u": {"get": {"responses": _ok({
            "type": "object", "properties": {"state": {"type": "string", "enum": ["on", "off"]}},
        })}}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("enum_widened", False)])

    def test_enum_added_to_response_that_had_none_is_breaking(self):
        base = _doc({"/u": {"get": {"responses": _ok({
            "type": "object", "properties": {"state": {"type": "string"}},
        })}}})
        cand = _doc({"/u": {"get": {"responses": _ok({
            "type": "object", "properties": {"state": {"type": "string", "enum": ["on"]}},
        })}}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("enum_added", True)])

    def test_response_enum_removed_altogether_is_non_breaking(self):
        base = _doc({"/u": {"get": {"responses": _ok({
            "type": "object", "properties": {"state": {"type": "string", "enum": ["on"]}},
        })}}})
        cand = _doc({"/u": {"get": {"responses": _ok({
            "type": "object", "properties": {"state": {"type": "string"}},
        })}}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("enum_removed", False)])

    def test_request_field_type_changed_is_breaking(self):
        base = _doc({"/u": {"post": {"requestBody": _json_body({
            "type": "object", "properties": {"age": {"type": "integer"}},
        })}}})
        cand = _doc({"/u": {"post": {"requestBody": _json_body({
            "type": "object", "properties": {"age": {"type": "string"}},
        })}}})
        report = compare_openapi_specs(base, cand)
        change = _change(report, "type_changed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "requestBody.application/json.age")

    def test_response_property_type_changed_is_breaking(self):
        base = _doc({"/u": {"get": {"responses": _ok({
            "type": "object", "properties": {"id": {"type": "integer"}},
        })}}})
        cand = _doc({"/u": {"get": {"responses": _ok({
            "type": "object", "properties": {"id": {"type": "string"}},
        })}}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("type_changed", True)])

    def test_parameter_type_changed_is_breaking(self):
        base = _doc({"/u": {"get": {"parameters": [{"name": "n", "in": "query", "schema": {"type": "integer"}}]}}})
        cand = _doc({"/u": {"get": {"parameters": [{"name": "n", "in": "query", "schema": {"type": "number"}}]}}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("type_changed", True)])


class TestNestedSchemas(unittest.TestCase):
    def test_nested_object_required_field_is_reported_with_full_pointer(self):
        base = _doc({"/u": {"post": {"requestBody": _json_body({
            "type": "object",
            "properties": {"address": {"type": "object", "properties": {
                "zip": {"type": "string"}, "city": {"type": "string"},
            }}},
        })}}})
        cand = _doc({"/u": {"post": {"requestBody": _json_body({
            "type": "object",
            "properties": {"address": {"type": "object", "properties": {
                "zip": {"type": "string"}, "city": {"type": "string"},
            }, "required": ["zip"]}},
        })}}})
        report = compare_openapi_specs(base, cand)
        change = _change(report, "request_field_made_required")
        self.assertEqual(change.target, "requestBody.application/json.address.zip")
        self.assertTrue(change.breaking)

    def test_nested_response_property_removed_is_breaking(self):
        base = _doc({"/u": {"get": {"responses": _ok({
            "type": "object", "properties": {"owner": {"type": "object", "properties": {
                "id": {"type": "integer"}, "name": {"type": "string"},
            }}},
        })}}})
        cand = _doc({"/u": {"get": {"responses": _ok({
            "type": "object", "properties": {"owner": {"type": "object", "properties": {
                "id": {"type": "integer"},
            }}},
        })}}})
        report = compare_openapi_specs(base, cand)
        change = _change(report, "response_property_removed")
        self.assertEqual(change.target, "responses.200.application/json.owner.name")

    def test_array_items_are_compared(self):
        base = _doc({"/u": {"get": {"responses": _ok({
            "type": "array", "items": {"type": "object", "properties": {"id": {"type": "integer"}}},
        })}}})
        cand = _doc({"/u": {"get": {"responses": _ok({
            "type": "array", "items": {"type": "object", "properties": {"id": {"type": "string"}}},
        })}}})
        report = compare_openapi_specs(base, cand)
        change = _change(report, "type_changed")
        self.assertEqual(change.target, "responses.200.application/json[].id")

    def test_nested_added_optional_field_is_non_breaking(self):
        base = _doc({"/u": {"post": {"requestBody": _json_body({
            "type": "object", "properties": {"meta": {"type": "object", "properties": {}}},
        })}}})
        cand = _doc({"/u": {"post": {"requestBody": _json_body({
            "type": "object", "properties": {"meta": {"type": "object", "properties": {
                "source": {"type": "string"},
            }}},
        })}}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("request_field_added_optional", False)])
        self.assertEqual(report.changes[0].target, "requestBody.application/json.meta.source")

    def test_local_refs_are_resolved_and_compared(self):
        schemas = {"Address": {"type": "object", "properties": {"zip": {"type": "string"}}}}
        base_components = {"schemas": {"Address": schemas["Address"]}}
        cand_components = {"schemas": {"Address": {
            "type": "object",
            "properties": {"zip": {"type": "integer"}},
        }}}
        ref = {"$ref": "#/components/schemas/Address"}
        base = _doc({"/u": {"post": {"requestBody": _json_body(ref)}}}, **base_components)
        cand = _doc({"/u": {"post": {"requestBody": _json_body(ref)}}}, **cand_components)
        report = compare_openapi_specs(base, cand)
        change = _change(report, "type_changed")
        self.assertEqual(change.target, "requestBody.application/json.zip")

    def test_recursive_schema_terminates(self):
        node = {"type": "object", "properties": {
            "child": {"$ref": "#/components/schemas/Node"},
            "value": {"type": "string"},
        }}
        base = _doc({"/n": {"get": {"responses": _ok({"$ref": "#/components/schemas/Node"})}}},
                    schemas={"Node": node})
        cand = copy.deepcopy(base)
        cand["components"]["schemas"]["Node"]["properties"]["value"] = {"type": "integer"}
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("type_changed", True)])

    def test_unresolvable_ref_raises(self):
        base = _doc({"/u": {"post": {"requestBody": _json_body({"$ref": "#/components/schemas/Missing"})}}})
        with self.assertRaises(ValueError):
            compare_openapi_specs(base, base)


class TestReportContract(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        doc = _doc({"/u": {"get": {"responses": _ok({"type": "object"})}}})
        report = compare_openapi_specs(doc, copy.deepcopy(doc))
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertEqual(report.changes, ())
        self.assertIs(report.has_breaking_changes, False)

    def test_additive_only_changes_do_not_gate(self):
        base = _doc({"/u": {"get": {}}})
        cand = _doc({"/u": {"get": {}, "post": {}}, "/p": {"get": {}}})
        report = compare_openapi_specs(base, cand)
        self.assertIs(report.has_breaking_changes, False)
        self.assertEqual(len(report.changes), 2)

    def test_has_breaking_changes_is_true_with_one_breaking_change(self):
        base = _doc({"/u": {"get": {}}, "/p": {"get": {}}})
        cand = _doc({"/u": {"get": {}}, "/q": {"get": {}}})
        report = compare_openapi_specs(base, cand)
        self.assertIs(report.has_breaking_changes, True)
        self.assertEqual([c.kind for c in report.breaking_changes], ["path_removed"])

    def test_changes_are_sorted_and_independent_of_input_order(self):
        base = _doc({
            "/z": {"get": {}, "delete": {}},
            "/a": {"get": {}},
        })
        cand = _doc({
            "/m": {"get": {}},
            "/a": {"get": {}, "put": {}},
        })
        forward = compare_openapi_specs(base, cand)
        reversed_ = compare_openapi_specs(
            dict(reversed(list(base.items()))), dict(reversed(list(cand.items()))),
        )
        self.assertEqual(forward, reversed_)
        keys = [(c.path, c.method or "", c.target, c.kind, c.message) for c in forward.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(
            [(c.kind, c.path) for c in forward.changes],
            [("operation_added", "/a"), ("path_added", "/m"), ("path_removed", "/z")],
        )
        self.assertEqual(forward.to_dict(), reversed_.to_dict())

    def test_report_serialises_to_plain_data(self):
        base = _doc({"/u": {"get": {}}})
        cand = _doc({})
        data = compare_openapi_specs(base, cand).to_dict()
        self.assertEqual(data["has_breaking_changes"], True)
        self.assertEqual(data["changes"][0]["kind"], "path_removed")
        self.assertIsInstance(compare_openapi_specs(base, cand).changes[0], ChangeRecord)

    def test_methods_constant_lists_http_methods(self):
        self.assertIn("get", HTTP_METHODS)
        self.assertIn("patch", HTTP_METHODS)

    def test_non_mapping_document_raises_type_error(self):
        with self.assertRaises(TypeError):
            compare_openapi_specs("{}", _doc({}))


if __name__ == "__main__":
    unittest.main()
