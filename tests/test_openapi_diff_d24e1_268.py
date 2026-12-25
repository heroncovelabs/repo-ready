import copy
import unittest

from repo_ready.openapi_diff_d24e1_268 import (
    BREAKING_KINDS,
    CHANGE_KINDS,
    OpenApiChange,
    OpenApiDiffReport,
    compare_openapi,
)


def _doc(paths=None):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths or {}}


def _kinds(report):
    return [(c.kind, c.breaking) for c in report.changes]


def _get_op(**extra):
    op = {"responses": {"200": {"description": "ok"}}}
    op.update(extra)
    return {"/items": {"get": op}}


class CompareOpenApiTests(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        doc = _doc(_get_op(parameters=[{"name": "q", "in": "query", "schema": {"type": "string"}}]))
        report = compare_openapi(doc, copy.deepcopy(doc))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_endpoint_is_breaking(self):
        base = _doc({"/a": {"get": {"responses": {}}}, "/b": {"post": {"responses": {}}}})
        cand = _doc({"/a": {"get": {"responses": {}}}})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("endpoint_removed", True)])
        self.assertEqual(report.changes[0].path, "/b")
        self.assertEqual(report.changes[0].method, "post")
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method_is_breaking_and_added_method_is_not(self):
        base = _doc({"/a": {"get": {"responses": {}}}})
        cand = _doc({"/a": {"put": {"responses": {}}}})
        report = compare_openapi(base, cand)
        self.assertEqual(
            _kinds(report), [("endpoint_removed", True), ("endpoint_added", False)]
        )

    def test_added_endpoint_is_not_breaking(self):
        report = compare_openapi(_doc(), _doc({"/a": {"get": {"responses": {}}}}))
        self.assertEqual(_kinds(report), [("endpoint_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_newly_required_parameter_is_breaking(self):
        base = _doc(_get_op())
        cand = _doc(_get_op(parameters=[{"name": "id", "in": "query", "required": True}]))
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("required_parameter_added", True)])
        self.assertEqual(report.changes[0].location, "parameters.query.id")

    def test_new_optional_parameter_is_not_breaking(self):
        base = _doc(_get_op())
        cand = _doc(_get_op(parameters=[{"name": "page", "in": "query"}]))
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("optional_parameter_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_existing_parameter_becoming_required_is_breaking(self):
        p = {"name": "id", "in": "path", "schema": {"type": "string"}}
        base = _doc({"/x/{id}": {"get": {"parameters": [p], "responses": {}}}})
        cand = _doc({"/x/{id}": {"get": {
            "parameters": [dict(p, required=True)], "responses": {}}}})
        self.assertEqual(_kinds(compare_openapi(base, cand)), [("parameter_required", True)])

    def test_removed_required_parameter_is_breaking_optional_is_not(self):
        base = _doc(_get_op(parameters=[
            {"name": "a", "in": "query", "required": True},
            {"name": "b", "in": "query"},
        ]))
        report = compare_openapi(base, _doc(_get_op()))
        self.assertEqual(
            _kinds(report),
            [("required_parameter_removed", True), ("optional_parameter_removed", False)],
        )

    def test_path_level_parameters_are_merged(self):
        base = {"/x": {"parameters": [{"name": "v", "in": "header", "required": True}],
                       "get": {"responses": {}}}}
        cand = {"/x": {"parameters": [{"name": "v", "in": "header", "required": True}],
                       "get": {"responses": {}}}}
        self.assertEqual(compare_openapi(_doc(base), _doc(cand)).changes, ())

    def test_request_body_becoming_required_is_breaking(self):
        base = _doc({"/u": {"post": {"requestBody": {"content": {}}, "responses": {}}}})
        cand = _doc({"/u": {"post": {"requestBody": {"required": True, "content": {}},
                                     "responses": {}}}})
        self.assertEqual(_kinds(compare_openapi(base, cand)), [("request_body_required", True)])

    def test_request_media_type_removed_is_breaking(self):
        def body(media):
            return {"requestBody": {"content": {media: {"schema": {}}}}, "responses": {}}
        base = _doc({"/u": {"post": body("application/json")}})
        cand = _doc({"/u": {"post": body("application/xml")}})
        self.assertEqual(
            _kinds(compare_openapi(base, cand)),
            [("request_media_removed", True)],
        )

    def test_newly_required_request_field_is_breaking(self):
        def schema(required):
            s = {"type": "object", "properties": {"name": {"type": "string"}}}
            if required:
                s["required"] = ["name"]
            return s
        base = _doc(_post_body(schema(False)))
        cand = _doc(_post_body(schema(True)))
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("request_field_required", True)])
        self.assertEqual(report.changes[0].location, "requestBody.application/json.name")

    def test_additive_optional_request_field_is_not_breaking(self):
        base = _doc(_post_body({"type": "object", "properties": {"name": {"type": "string"}}}))
        cand = _doc(_post_body({"type": "object", "properties": {
            "name": {"type": "string"}, "nickname": {"type": "string"}}}))
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("request_field_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_newly_added_required_request_field_is_breaking(self):
        base = _doc(_post_body({"type": "object", "properties": {}}))
        cand = _doc(_post_body({"type": "object", "properties": {"email": {"type": "string"}},
                                "required": ["email"]}))
        self.assertEqual(_kinds(compare_openapi(base, cand)), [("request_field_required", True)])

    def test_removed_request_field_is_not_breaking(self):
        base = _doc(_post_body({"type": "object", "properties": {"a": {"type": "string"}}}))
        cand = _doc(_post_body({"type": "object", "properties": {}}))
        self.assertEqual(_kinds(compare_openapi(base, cand)), [("request_field_removed", False)])

    def test_nested_request_schema_diff_reports_full_location(self):
        def schema(extra_required):
            address = {"type": "object", "properties": {"zip": {"type": "string"}}}
            if extra_required:
                address["required"] = ["zip"]
            return {"type": "object", "properties": {"address": address}}
        base = _doc(_post_body(schema(False)))
        cand = _doc(_post_body(schema(True)))
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("request_field_required", True)])
        self.assertEqual(
            report.changes[0].location,
            "requestBody.application/json.address.zip",
        )

    def test_nested_array_items_schema_diff(self):
        def schema(items_props):
            return {"type": "array", "items": {"type": "object", "properties": items_props}}
        base = _doc(_post_body(schema({"id": {"type": "int"}, "tag": {"type": "string"}})))
        cand = _doc(_post_body(schema({"id": {"type": "int"}})))
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("request_field_removed", False)])
        self.assertEqual(report.changes[0].location,
                         "requestBody.application/json.items.tag")

    def test_narrowed_enum_is_breaking_and_widened_is_not(self):
        def schema(values):
            return {"type": "object", "properties": {"color": {"type": "string", "enum": values}}}
        base = _doc(_post_body(schema(["red", "green", "blue"])))
        narrowed = _doc(_post_body(schema(["red", "green"])))
        widened = _doc(_post_body(schema(["red", "green", "blue", "pink"])))
        report = compare_openapi(base, narrowed)
        self.assertEqual(_kinds(report), [("enum_narrowed", True)])
        self.assertIn("'blue'", report.changes[0].message)
        self.assertEqual(compare_openapi(base, widened).changes, ())

    def test_enum_introduced_is_narrowing(self):
        base = _doc(_post_body({"type": "string"}))
        cand = _doc(_post_body({"type": "string", "enum": ["a"]}))
        self.assertEqual(_kinds(compare_openapi(base, cand)), [("enum_narrowed", True)])

    def test_enum_dropped_is_not_reported(self):
        base = _doc(_post_body({"type": "string", "enum": ["a"]}))
        cand = _doc(_post_body({"type": "string"}))
        self.assertEqual(compare_openapi(base, cand).changes, ())

    def test_removed_response_status_is_breaking(self):
        base = _doc({"/a": {"get": {"responses": {"200": {}, "404": {}}}}})
        cand = _doc({"/a": {"get": {"responses": {"200": {}}}}})
        self.assertEqual(_kinds(compare_openapi(base, cand)), [("response_removed", True)])

    def test_added_response_status_is_not_breaking(self):
        base = _doc({"/a": {"get": {"responses": {"200": {}}}}})
        cand = _doc({"/a": {"get": {"responses": {"200": {}, 404: {}}}}})
        self.assertEqual(_kinds(compare_openapi(base, cand)), [("response_added", False)])

    def test_removed_response_property_is_breaking(self):
        base = _doc(_get_response({"type": "object", "properties": {
            "id": {"type": "integer"}, "name": {"type": "string"}}}))
        cand = _doc(_get_response({"type": "object", "properties": {"id": {"type": "integer"}}}))
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("response_field_removed", True)])
        self.assertEqual(report.changes[0].location,
                         "responses.200.application/json.name")

    def test_added_response_property_is_not_breaking(self):
        base = _doc(_get_response({"type": "object", "properties": {}}))
        cand = _doc(_get_response({"type": "object", "properties": {"id": {"type": "integer"}}}))
        self.assertEqual(_kinds(compare_openapi(base, cand)), [("response_field_added", False)])

    def test_nested_response_property_removal_is_breaking(self):
        def schema(inner):
            return {"type": "object", "properties": {"user": {"type": "object",
                                                              "properties": inner}}}
        base = _doc(_get_response(schema({"id": {"type": "integer"}, "mail": {"type": "string"}})))
        cand = _doc(_get_response(schema({"id": {"type": "integer"}})))
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("response_field_removed", True)])
        self.assertTrue(report.changes[0].location.endswith("user.mail"))

    def test_report_is_deterministic_and_sorted(self):
        base = _doc({
            "/b": {"get": {"responses": {}}},
            "/a": {"delete": {"responses": {}}, "get": {"responses": {}}},
        })
        cand = _doc({"/c": {"get": {"responses": {}}}})
        first = compare_openapi(base, cand)
        second = compare_openapi(copy.deepcopy(base), copy.deepcopy(cand))
        self.assertEqual(first, second)
        keys = [(c.path, c.method, c.location, c.kind, c.message) for c in first.changes]
        self.assertEqual(keys, sorted(keys))

    def test_non_dict_input_raises_type_error(self):
        with self.assertRaises(TypeError):
            compare_openapi(None, _doc())
        with self.assertRaises(TypeError):
            compare_openapi(_doc(), [])

    def test_empty_documents_have_no_changes(self):
        report = compare_openapi({}, {})
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_breaking_kinds_are_listed_in_change_kinds(self):
        self.assertTrue(BREAKING_KINDS <= set(CHANGE_KINDS))
        self.assertIsInstance(OpenApiChange("endpoint_removed", True, "/a", "get", "", ""),
                              OpenApiChange)


def _post_body(schema):
    return {"/items": {"post": {
        "requestBody": {"content": {"application/json": {"schema": schema}}},
        "responses": {},
    }}}


def _get_response(schema):
    return {"/items": {"get": {"responses": {
        "200": {"description": "ok", "content": {"application/json": {"schema": schema}}},
    }}}}


if __name__ == "__main__":
    unittest.main()
