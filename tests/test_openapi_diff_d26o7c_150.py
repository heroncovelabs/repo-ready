import unittest

from repo_ready.openapi_diff_d26o7c_150 import (
    BREAKING_KINDS,
    CHANGE_KINDS,
    OpenApiChange,
    OpenApiDiffReport,
    compare_openapi,
)


def doc(paths, **extra):
    base = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths}
    base.update(extra)
    return base


def op(**fields):
    return {"get": {"responses": {"200": {"description": "ok"}}, **fields}}


def body(schema):
    return {"content": {"application/json": {"schema": schema}}}


def kinds(report):
    return [(change.kind, change.breaking) for change in report.changes]


class TestPathsAndMethods(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        spec = doc({"/a": op()})
        report = compare_openapi(spec, spec)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_path_is_breaking(self):
        base = doc({"/a": op(), "/b": op()})
        candidate = doc({"/a": op()})
        report = compare_openapi(base, candidate)
        self.assertEqual(kinds(report), [("path_removed", True)])
        change = report.changes[0]
        self.assertEqual(change.path, "/b")
        self.assertIsNone(change.method)
        self.assertTrue(report.has_breaking_changes)

    def test_added_path_is_non_breaking(self):
        base = doc({"/a": op()})
        candidate = doc({"/a": op(), "/b": op()})
        report = compare_openapi(base, candidate)
        self.assertEqual(kinds(report), [("path_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_method_is_breaking(self):
        base = doc({"/a": {"get": op()["get"], "delete": op()["get"]}})
        candidate = doc({"/a": op()})
        report = compare_openapi(base, candidate)
        self.assertEqual(kinds(report), [("operation_removed", True)])
        self.assertEqual(report.changes[0].method, "delete")
        self.assertTrue(report.has_breaking_changes)

    def test_added_method_is_non_breaking(self):
        base = doc({"/a": op()})
        candidate = doc({"/a": {"get": op()["get"], "post": op()["get"]}})
        report = compare_openapi(base, candidate)
        self.assertEqual(kinds(report), [("operation_added", False)])
        self.assertEqual(report.changes[0].method, "post")
        self.assertFalse(report.has_breaking_changes)


class TestParameters(unittest.TestCase):
    def test_new_required_query_parameter_is_breaking(self):
        base = doc({"/a": op()})
        params = [{"name": "limit", "in": "query", "required": True, "schema": {"type": "integer"}}]
        candidate = doc({"/a": op(parameters=params)})
        report = compare_openapi(base, candidate)
        self.assertEqual(kinds(report), [("parameter_required_added", True)])
        self.assertEqual(report.changes[0].subject, "limit")
        self.assertTrue(report.has_breaking_changes)

    def test_optional_parameter_that_became_required_is_breaking(self):
        before = [{"name": "q", "in": "query", "required": False}]
        after = [{"name": "q", "in": "query", "required": True}]
        report = compare_openapi(doc({"/a": op(parameters=before)}),
                                 doc({"/a": op(parameters=after)}))
        self.assertEqual(kinds(report), [("parameter_required_added", True)])

    def test_new_optional_parameter_is_non_breaking(self):
        params = [{"name": "page", "in": "query"}]
        report = compare_openapi(doc({"/a": op()}), doc({"/a": op(parameters=params)}))
        self.assertEqual(kinds(report), [("parameter_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_parameter_is_breaking(self):
        params = [{"name": "page", "in": "query"}]
        report = compare_openapi(doc({"/a": op(parameters=params)}), doc({"/a": op()}))
        self.assertEqual(kinds(report), [("parameter_removed", True)])
        self.assertTrue(report.has_breaking_changes)

    def test_path_parameter_is_always_required(self):
        params = [{"name": "id", "in": "path"}]
        report = compare_openapi(doc({"/a/{id}": op()}),
                                 doc({"/a/{id}": op(parameters=params)}))
        self.assertEqual(kinds(report), [("parameter_required_added", True)])

    def test_path_level_parameters_are_shared_by_operations(self):
        item = {"parameters": [{"name": "k", "in": "header", "required": True}],
                "get": op()["get"]}
        report = compare_openapi(doc({"/a": {"get": op()["get"]}}), doc({"/a": item}))
        self.assertEqual(kinds(report), [("parameter_required_added", True)])

    def test_ref_parameter_is_resolved(self):
        candidate = doc(
            {"/a": op(parameters=[{"$ref": "#/components/parameters/Limit"}])},
            components={"parameters": {"Limit": {"name": "limit", "in": "query",
                                                  "required": True}}},
        )
        report = compare_openapi(doc({"/a": op()}), candidate)
        self.assertEqual(kinds(report), [("parameter_required_added", True)])
        self.assertEqual(report.changes[0].subject, "limit")


class TestRequestSchemas(unittest.TestCase):
    def test_new_required_field_is_breaking(self):
        before = {"type": "object", "properties": {"name": {"type": "string"}}}
        after = {"type": "object", "properties": {"name": {"type": "string"},
                                                  "email": {"type": "string"}},
                 "required": ["email"]}
        report = compare_openapi(doc({"/u": {"post": {"requestBody": body(before)}}}),
                                 doc({"/u": {"post": {"requestBody": body(after)}}}))
        self.assertEqual(kinds(report), [("request_field_required_added", True)])
        self.assertEqual(report.changes[0].subject, "email")
        self.assertEqual(report.changes[0].method, "post")

    def test_additive_optional_field_is_non_breaking(self):
        before = {"type": "object", "properties": {"name": {"type": "string"}}}
        after = {"type": "object", "properties": {"name": {"type": "string"},
                                                  "nick": {"type": "string"}}}
        report = compare_openapi(doc({"/u": {"post": {"requestBody": body(before)}}}),
                                 doc({"/u": {"post": {"requestBody": body(after)}}}))
        self.assertEqual(kinds(report), [("request_field_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_request_field_is_breaking(self):
        before = {"type": "object", "properties": {"name": {"type": "string"},
                                                   "nick": {"type": "string"}}}
        after = {"type": "object", "properties": {"name": {"type": "string"}}}
        report = compare_openapi(doc({"/u": {"post": {"requestBody": body(before)}}}),
                                 doc({"/u": {"post": {"requestBody": body(after)}}}))
        self.assertEqual(kinds(report), [("request_field_removed", True)])
        self.assertEqual(report.changes[0].subject, "nick")

    def test_field_made_required_is_breaking(self):
        before = {"type": "object", "properties": {"name": {"type": "string"}}}
        after = dict(before, required=["name"])
        report = compare_openapi(doc({"/u": {"post": {"requestBody": body(before)}}}),
                                 doc({"/u": {"post": {"requestBody": body(after)}}}))
        self.assertEqual(kinds(report), [("request_field_required_added", True)])

    def test_nested_schema_diff_reports_dotted_subject(self):
        before = {"type": "object", "properties": {"address": {
            "type": "object", "properties": {"zip": {"type": "string"}}}}}
        after = {"type": "object", "properties": {"address": {
            "type": "object", "properties": {"zip": {"type": "string"},
                                             "city": {"type": "string"}},
            "required": ["city"]}}}
        report = compare_openapi(doc({"/u": {"put": {"requestBody": body(before)}}}),
                                 doc({"/u": {"put": {"requestBody": body(after)}}}))
        self.assertEqual(kinds(report), [("request_field_required_added", True)])
        self.assertEqual(report.changes[0].subject, "address.city")

    def test_array_items_diff_uses_brackets(self):
        before = {"type": "array", "items": {"type": "object", "properties": {
            "id": {"type": "string"}, "old": {"type": "string"}}}}
        after = {"type": "array", "items": {"type": "object", "properties": {
            "id": {"type": "string"}}}}
        report = compare_openapi(doc({"/u": {"post": {"requestBody": body(before)}}}),
                                 doc({"/u": {"post": {"requestBody": body(after)}}}))
        self.assertEqual(kinds(report), [("request_field_removed", True)])
        self.assertEqual(report.changes[0].subject, "[].old")

    def test_narrowed_enum_is_breaking_and_widened_is_not(self):
        before = {"type": "object", "properties": {
            "state": {"type": "string", "enum": ["a", "b"]}}}
        after = {"type": "object", "properties": {
            "state": {"type": "string", "enum": ["b", "c"]}}}
        report = compare_openapi(doc({"/u": {"post": {"requestBody": body(before)}}}),
                                 doc({"/u": {"post": {"requestBody": body(after)}}}))
        self.assertEqual(kinds(report), [("enum_narrowed", True), ("enum_widened", False)])
        self.assertEqual(report.changes[0].subject, "state")
        self.assertTrue(report.has_breaking_changes)


class TestResponses(unittest.TestCase):
    def test_removed_status_code_is_breaking(self):
        base = doc({"/a": {"get": {"responses": {"200": {"description": "ok"},
                                                 "404": {"description": "nf"}}}}})
        candidate = doc({"/a": op()})
        report = compare_openapi(base, candidate)
        self.assertEqual(kinds(report), [("response_removed", True)])
        self.assertEqual(report.changes[0].subject, "404")

    def test_added_status_code_is_non_breaking(self):
        base = doc({"/a": op()})
        candidate = doc({"/a": {"get": {"responses": {"200": {"description": "ok"},
                                                      "201": {"description": "c"}}}}})
        report = compare_openapi(base, candidate)
        self.assertEqual(kinds(report), [("response_added", False)])

    def test_removed_response_property_is_breaking(self):
        before = {"type": "object", "properties": {"id": {"type": "string"},
                                                   "name": {"type": "string"}}}
        after = {"type": "object", "properties": {"id": {"type": "string"}}}
        base = doc({"/a": {"get": {"responses": {"200": {
            "description": "ok", **body(before)}}}}})
        candidate = doc({"/a": {"get": {"responses": {"200": {
            "description": "ok", **body(after)}}}}})
        report = compare_openapi(base, candidate)
        self.assertEqual(kinds(report), [("response_field_removed", True)])
        self.assertEqual(report.changes[0].subject, "name")

    def test_added_response_property_is_non_breaking(self):
        before = {"type": "object", "properties": {"id": {"type": "string"}}}
        after = {"type": "object", "properties": {"id": {"type": "string"},
                                                  "extra": {"type": "string"}}}
        base = doc({"/a": {"get": {"responses": {"200": {
            "description": "ok", **body(before)}}}}})
        candidate = doc({"/a": {"get": {"responses": {"200": {
            "description": "ok", **body(after)}}}}})
        report = compare_openapi(base, candidate)
        self.assertEqual(kinds(report), [("response_field_added", False)])
        self.assertFalse(report.has_breaking_changes)


class TestReportAndErrors(unittest.TestCase):
    def test_changes_are_sorted_deterministically(self):
        base = doc({"/b": op(), "/a": op()})
        candidate = doc({"/c": op()})
        report = compare_openapi(base, candidate)
        self.assertEqual(
            [(c.kind, c.path) for c in report.changes],
            [("path_removed", "/a"), ("path_removed", "/b"), ("path_added", "/c")],
        )
        self.assertEqual(report, compare_openapi(base, candidate))

    def test_breaking_and_non_breaking_views(self):
        base = doc({"/a": op(), "/b": op()})
        candidate = doc({"/a": op(), "/c": op()})
        report = compare_openapi(base, candidate)
        self.assertEqual([c.path for c in report.breaking], ["/b"])
        self.assertEqual([c.path for c in report.non_breaking], ["/c"])

    def test_json_text_input_is_accepted(self):
        import json
        base = json.dumps(doc({"/a": op(), "/b": op()}))
        candidate = json.dumps(doc({"/a": op()}))
        self.assertEqual(kinds(compare_openapi(base, candidate)), [("path_removed", True)])

    def test_to_dict_round_trip_shape(self):
        report = compare_openapi(doc({"/a": op()}), doc({}))
        data = report.to_dict()
        self.assertTrue(data["has_breaking_changes"])
        self.assertEqual(data["changes"][0]["kind"], "path_removed")
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertIsInstance(report.changes[0], OpenApiChange)

    def test_breaking_kinds_are_subset_of_change_kinds(self):
        self.assertTrue(BREAKING_KINDS <= set(CHANGE_KINDS))

    def test_invalid_json_text_raises(self):
        with self.assertRaises(ValueError):
            compare_openapi("{not json", doc({}))

    def test_non_object_document_raises(self):
        with self.assertRaises(TypeError):
            compare_openapi([], doc({}))

    def test_bad_paths_type_raises(self):
        with self.assertRaises(ValueError):
            compare_openapi({"paths": []}, doc({}))

    def test_invalid_parameter_location_raises(self):
        params = [{"name": "x", "in": "body"}]
        with self.assertRaises(ValueError):
            compare_openapi(doc({"/a": op()}), doc({"/a": op(parameters=params)}))

    def test_unresolved_ref_raises(self):
        params = [{"$ref": "#/components/parameters/Missing"}]
        with self.assertRaises(ValueError):
            compare_openapi(doc({"/a": op()}), doc({"/a": op(parameters=params)}))

    def test_external_ref_raises(self):
        params = [{"$ref": "other.yaml#/Limit"}]
        with self.assertRaises(ValueError):
            compare_openapi(doc({"/a": op()}), doc({"/a": op(parameters=params)}))

    def test_circular_ref_raises(self):
        params = [{"$ref": "#/components/parameters/A"}]
        components = {"parameters": {"A": {"$ref": "#/components/parameters/A"}}}
        with self.assertRaises(ValueError):
            compare_openapi(doc({"/a": op()}),
                            doc({"/a": op(parameters=params)}, components=components))


if __name__ == "__main__":
    unittest.main()
