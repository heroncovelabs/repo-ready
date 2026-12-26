import copy
import unittest

from repo_ready.openapi_diff_d26o8b_150 import Change, DiffReport, compare_openapi


def doc(paths=None):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths or {}}


def op_doc(operation, path="/items", method="get"):
    return doc({path: {method: operation}})


def kinds(report):
    return [(c.location, c.kind, c.breaking) for c in report.changes]


class TestPathsAndOperations(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        base = op_doc({"responses": {"200": {"description": "ok"}}})
        report = compare_openapi(base, copy.deepcopy(base))
        self.assertEqual(report, DiffReport((), False))

    def test_removed_path_is_breaking(self):
        base = doc({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        report = compare_openapi(base, doc())
        self.assertEqual(kinds(report), [("/a", "path.removed", True)])
        self.assertTrue(report.has_breaking_changes)

    def test_added_path_is_non_breaking(self):
        cand = doc({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        report = compare_openapi(doc(), cand)
        self.assertEqual(kinds(report), [("/a", "path.added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_operation_is_breaking(self):
        base = doc({"/a": {"get": {}, "post": {}}})
        cand = doc({"/a": {"get": {}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("POST /a", "operation.removed", True)])
        self.assertTrue(report.has_breaking_changes)

    def test_added_operation_is_non_breaking(self):
        base = doc({"/a": {"get": {}}})
        cand = doc({"/a": {"get": {}, "put": {}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("PUT /a", "operation.added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_non_method_keys_are_ignored(self):
        base = doc({"/a": {"summary": "x", "get": {}}})
        cand = doc({"/a": {"summary": "y", "get": {}}})
        self.assertEqual(compare_openapi(base, cand), DiffReport((), False))

    def test_changes_are_sorted_deterministically(self):
        base = doc({"/b": {"get": {}}, "/a": {"get": {}}})
        cand = doc({"/c": {"get": {}}})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [
                ("/a", "path.removed", True),
                ("/b", "path.removed", True),
                ("/c", "path.added", False),
            ],
        )
        self.assertEqual(report, compare_openapi(base, cand))


class TestParameters(unittest.TestCase):
    def param_op(self, params):
        return op_doc({"parameters": params, "responses": {"200": {"description": "ok"}}})

    def test_newly_required_parameter_is_breaking(self):
        base = self.param_op([])
        cand = self.param_op([{"name": "q", "in": "query", "required": True, "schema": {"type": "string"}}])
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("GET /items", "parameter.required_added", True)])
        self.assertEqual(report.changes[0].detail, "query:q")
        self.assertTrue(report.has_breaking_changes)

    def test_new_optional_parameter_is_non_breaking(self):
        base = self.param_op([])
        cand = self.param_op([{"name": "q", "in": "query", "schema": {"type": "string"}}])
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("GET /items", "parameter.added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_optional_parameter_becoming_required_is_breaking(self):
        base = self.param_op([{"name": "q", "in": "query"}])
        cand = self.param_op([{"name": "q", "in": "query", "required": True}])
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("GET /items", "parameter.became_required", True)])

    def test_required_parameter_becoming_optional_is_non_breaking(self):
        base = self.param_op([{"name": "q", "in": "query", "required": True}])
        cand = self.param_op([{"name": "q", "in": "query"}])
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("GET /items", "parameter.became_optional", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_parameter_is_non_breaking(self):
        base = self.param_op([{"name": "q", "in": "query"}])
        report = compare_openapi(base, self.param_op([]))
        self.assertEqual(kinds(report), [("GET /items", "parameter.removed", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_same_name_different_location_is_a_different_parameter(self):
        base = self.param_op([{"name": "id", "in": "path", "required": True}])
        cand = self.param_op([{"name": "id", "in": "query"}])
        report = compare_openapi(base, cand)
        self.assertEqual(
            [(c.kind, c.detail) for c in report.changes],
            [("parameter.added", "query:id"), ("parameter.removed", "path:id")],
        )

    def test_malformed_parameter_raises(self):
        base = self.param_op([])
        cand = self.param_op([{"in": "query"}])
        with self.assertRaises(ValueError):
            compare_openapi(base, cand)

    def test_parameters_must_be_a_list(self):
        base = self.param_op({})
        with self.assertRaises(ValueError):
            compare_openapi(base, base)


class TestRequestBody(unittest.TestCase):
    def body_op(self, body):
        op = {"responses": {"200": {"description": "ok"}}}
        if body is not None:
            op["requestBody"] = body
        return op_doc(op, path="/pets", method="post")

    def schema_body(self, schema, required=False):
        return {"required": required, "content": {"application/json": {"schema": schema}}}

    def test_new_required_body_is_breaking(self):
        base = self.body_op(None)
        cand = self.body_op(self.schema_body({"type": "object"}, required=True))
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("POST /pets", "request_body.required_added", True)])

    def test_new_optional_body_is_non_breaking(self):
        base = self.body_op(None)
        cand = self.body_op(self.schema_body({"type": "object"}))
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("POST /pets", "request_body.added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_body_becoming_required_is_breaking(self):
        base = self.body_op(self.schema_body({"type": "object"}))
        cand = self.body_op(self.schema_body({"type": "object"}, required=True))
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("POST /pets", "request_body.became_required", True)])

    def test_removed_body_is_non_breaking(self):
        base = self.body_op(self.schema_body({"type": "object"}))
        report = compare_openapi(base, self.body_op(None))
        self.assertEqual(kinds(report), [("POST /pets", "request_body.removed", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_media_type_is_breaking(self):
        base = self.body_op({"content": {"application/json": {}, "application/xml": {}}})
        cand = self.body_op({"content": {"application/json": {}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("POST /pets", "media_type.removed", True)])
        self.assertEqual(report.changes[0].detail, "requestBody application/xml")

    def test_added_media_type_is_non_breaking(self):
        base = self.body_op({"content": {"application/json": {}}})
        cand = self.body_op({"content": {"application/json": {}, "application/xml": {}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("POST /pets", "media_type.added", False)])


class TestResponses(unittest.TestCase):
    def resp_op(self, responses):
        return op_doc({"responses": responses})

    def test_removed_status_code_is_breaking(self):
        base = self.resp_op({"200": {"description": "ok"}, "404": {"description": "nf"}})
        cand = self.resp_op({"200": {"description": "ok"}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("GET /items", "response.removed", True)])
        self.assertEqual(report.changes[0].detail, "response 404")
        self.assertTrue(report.has_breaking_changes)

    def test_added_status_code_is_non_breaking(self):
        base = self.resp_op({"200": {"description": "ok"}})
        cand = self.resp_op({"200": {"description": "ok"}, "201": {"description": "c"}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("GET /items", "response.added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_response_without_content_is_unchanged(self):
        base = self.resp_op({"200": {"description": "ok"}})
        cand = self.resp_op({"200": {"description": "fine"}})
        self.assertEqual(compare_openapi(base, cand), DiffReport((), False))


class TestSchemas(unittest.TestCase):
    def response_schema(self, schema):
        return op_doc(
            {"responses": {"200": {"description": "ok", "content": {"application/json": {"schema": schema}}}}}
        )

    def request_schema(self, schema):
        return op_doc(
            {
                "requestBody": {"content": {"application/json": {"schema": schema}}},
                "responses": {"200": {"description": "ok"}},
            },
            method="post",
        )

    def test_removed_response_property_is_breaking(self):
        base = self.response_schema({"type": "object", "properties": {"id": {"type": "integer"}, "name": {"type": "string"}}})
        cand = self.response_schema({"type": "object", "properties": {"id": {"type": "integer"}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("GET /items", "property.removed", True)])
        self.assertEqual(report.changes[0].detail, "response 200 application/json.name")
        self.assertTrue(report.has_breaking_changes)

    def test_added_response_property_is_non_breaking(self):
        base = self.response_schema({"type": "object", "properties": {"id": {"type": "integer"}}})
        cand = self.response_schema({"type": "object", "properties": {"id": {"type": "integer"}, "tag": {"type": "string"}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("GET /items", "property.added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_newly_required_request_field_is_breaking(self):
        base = self.request_schema({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = self.request_schema({"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("POST /items", "property.became_required", True)])
        self.assertEqual(report.changes[0].detail, "requestBody application/json.name")
        self.assertTrue(report.has_breaking_changes)

    def test_new_required_request_field_is_breaking(self):
        base = self.request_schema({"type": "object", "properties": {}})
        cand = self.request_schema({"type": "object", "properties": {"sku": {"type": "string"}}, "required": ["sku"]})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("POST /items", "property.required_added", True)])

    def test_new_optional_request_field_is_non_breaking(self):
        base = self.request_schema({"type": "object", "properties": {}})
        cand = self.request_schema({"type": "object", "properties": {"sku": {"type": "string"}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("POST /items", "property.added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_request_field_is_non_breaking(self):
        base = self.request_schema({"type": "object", "properties": {"sku": {"type": "string"}}})
        cand = self.request_schema({"type": "object", "properties": {}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("POST /items", "property.removed", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_type_change_is_breaking(self):
        base = self.response_schema({"type": "object", "properties": {"id": {"type": "integer"}}})
        cand = self.response_schema({"type": "object", "properties": {"id": {"type": "string"}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("GET /items", "schema.type_changed", True)])
        self.assertEqual(report.changes[0].detail, "response 200 application/json.id")

    def test_narrowed_enum_is_breaking(self):
        base = self.response_schema({"type": "string", "enum": ["a", "b", "c"]})
        cand = self.response_schema({"type": "string", "enum": ["a", "b"]})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("GET /items", "schema.enum_narrowed", True)])

    def test_widened_enum_is_non_breaking(self):
        base = self.response_schema({"type": "string", "enum": ["a"]})
        cand = self.response_schema({"type": "string", "enum": ["a", "z"]})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("GET /items", "schema.enum_widened", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_nested_object_field_diff_is_recursive(self):
        base = self.response_schema({
            "type": "object",
            "properties": {
                "owner": {
                    "type": "object",
                    "properties": {"email": {"type": "string"}, "age": {"type": "integer"}},
                }
            },
        })
        cand = self.response_schema({
            "type": "object",
            "properties": {
                "owner": {
                    "type": "object",
                    "properties": {"email": {"type": "string"}},
                }
            },
        })
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("GET /items", "property.removed", True)])
        self.assertEqual(report.changes[0].detail, "response 200 application/json.owner.age")

    def test_nested_array_items_diff_is_recursive(self):
        base = self.response_schema({"type": "array", "items": {"type": "object", "properties": {"id": {"type": "integer"}}}})
        cand = self.response_schema({"type": "array", "items": {"type": "object", "properties": {"id": {"type": "integer"}, "tag": {"type": "string"}}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("GET /items", "property.added", False)])
        self.assertEqual(report.changes[0].detail, "response 200 application/json[].tag")

    def test_nested_required_field_under_request_object(self):
        base = self.request_schema({
            "type": "object",
            "properties": {"address": {"type": "object", "properties": {"zip": {"type": "string"}}}},
        })
        cand = self.request_schema({
            "type": "object",
            "properties": {"address": {"type": "object", "properties": {"zip": {"type": "string"}}, "required": ["zip"]}},
        })
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("POST /items", "property.became_required", True)])
        self.assertEqual(report.changes[0].detail, "requestBody application/json.address.zip")
        self.assertTrue(report.has_breaking_changes)


class TestValidation(unittest.TestCase):
    def test_non_mapping_document_raises_type_error(self):
        with self.assertRaises(TypeError):
            compare_openapi([], doc())
        with self.assertRaises(TypeError):
            compare_openapi(doc(), None)

    def test_non_mapping_paths_raises(self):
        with self.assertRaises(ValueError):
            compare_openapi({"paths": []}, doc())

    def test_non_mapping_operation_raises(self):
        base = doc({"/a": {"get": "nope"}})
        with self.assertRaises(ValueError):
            compare_openapi(base, doc())

    def test_missing_paths_are_treated_as_empty(self):
        report = compare_openapi({"openapi": "3.0.0"}, doc())
        self.assertEqual(report, DiffReport((), False))

    def test_enum_must_be_list(self):
        base = op_doc({"responses": {"200": {"description": "ok", "content": {"application/json": {"schema": {"enum": "a"}}}}}})
        cand = op_doc({"responses": {"200": {"description": "ok", "content": {"application/json": {"schema": {"enum": ["a"]}}}}}})
        with self.assertRaises(ValueError):
            compare_openapi(base, cand)

    def test_change_record_is_frozen_and_comparable(self):
        change = Change("GET /a", "path.removed", True, "/a")
        with self.assertRaises(Exception):
            change.breaking = False  # type: ignore[misc]
        self.assertLess(Change("A", "x", False, ""), Change("B", "x", False, ""))


if __name__ == "__main__":
    unittest.main()
