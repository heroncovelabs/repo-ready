import copy
import unittest

from repo_ready.openapi_diff_d27o10c_027 import (
    HTTP_METHODS,
    OpenApiChange,
    OpenApiDiffReport,
    compare_openapi,
)


def _doc(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _body_op(schema, required=None, responses=None):
    body = {"required": required} if required is not None else {}
    body["content"] = {"application/json": {"schema": schema}}
    return {
        "requestBody": body,
        "responses": responses or {"200": {"description": "ok"}},
    }


def _resp_op(schema, status="200"):
    return {"get": {
        "responses": {
            status: {"description": "ok", "content": {"application/json": {"schema": schema}}}
        }
    }}


def _kinds(report, breaking=None):
    return [
        c.kind for c in report.changes if breaking is None or c.breaking == breaking
    ]


def _one(report):
    if len(report.changes) != 1:
        raise AssertionError(f"expected one change, got {report.changes}")
    return report.changes[0]


class BreakingRemovalTests(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        base = _doc({"/a": {"get": {}}, "/b": {"get": {}}})
        report = compare_openapi(base, _doc({"/a": {"get": {}}}))
        change = _one(report)
        self.assertEqual(change.kind, "path_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.path, "/b")
        self.assertTrue(report.has_breaking_changes)

    def test_removed_operation_is_breaking(self):
        base = _doc({"/a": {"get": {}, "delete": {}}})
        report = compare_openapi(base, _doc({"/a": {"get": {}}}))
        change = _one(report)
        self.assertEqual(change.kind, "operation_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.method, "delete")

    def test_removed_response_status_is_breaking(self):
        base = _doc({"/a": {"get": {"responses": {"200": {"description": "ok"},
                                                  "404": {"description": "nf"}}}}})
        cand = _doc({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual(change.kind, "response_status_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.status, "404")

    def test_removed_response_property_is_breaking(self):
        base = _doc({"/a": _resp_op({"type": "object", "properties": {
            "id": {"type": "string"}, "name": {"type": "string"}}})})
        cand = _doc({"/a": _resp_op({"type": "object", "properties": {
            "id": {"type": "string"}}})})
        change = _one(compare_openapi(base, cand))
        self.assertEqual(change.kind, "response_property_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "name")

    def test_removed_parameter_is_breaking(self):
        base = _doc({"/a": {"get": {"parameters": [{"name": "q", "in": "query"}]}}})
        cand = _doc({"/a": {"get": {}}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual(change.kind, "parameter_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "query:q")

    def test_removed_request_field_is_breaking(self):
        base = _doc({"/a": {"post": _body_op({"type": "object", "properties": {
            "a": {"type": "string"}, "b": {"type": "string"}}})}})
        cand = _doc({"/a": {"post": _body_op({"type": "object", "properties": {
            "a": {"type": "string"}}})}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_field_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "b")

    def test_removed_media_type_is_breaking(self):
        base = _doc({"/a": {"get": {"responses": {"200": {"description": "ok", "content": {
            "application/json": {"schema": {"type": "object"}},
            "text/csv": {"schema": {"type": "string"}}}}}}}})
        cand = _doc({"/a": {"get": {"responses": {"200": {"description": "ok", "content": {
            "application/json": {"schema": {"type": "object"}}}}}}}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual(change.kind, "response_media_type_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "text/csv")

    def test_request_body_removed_is_breaking(self):
        base = _doc({"/a": {"post": _body_op({"type": "object"})}})
        cand = _doc({"/a": {"post": {"responses": {"200": {"description": "ok"}}}}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_body_removed")
        self.assertTrue(change.breaking)


class NewlyRequiredParameterTests(unittest.TestCase):
    def test_new_required_query_parameter_is_breaking(self):
        base = _doc({"/a": {"get": {}}})
        cand = _doc({"/a": {"get": {"parameters": [
            {"name": "page", "in": "query", "required": True}]}}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual(change.kind, "parameter_added")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "query:page")

    def test_optional_parameter_that_became_required_is_breaking(self):
        base = _doc({"/a": {"get": {"parameters": [{"name": "q", "in": "query"}]}}})
        cand = _doc({"/a": {"get": {"parameters": [
            {"name": "q", "in": "query", "required": True}]}}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual(change.kind, "parameter_required")
        self.assertTrue(change.breaking)

    def test_new_optional_parameter_is_not_breaking(self):
        base = _doc({"/a": {"get": {}}})
        cand = _doc({"/a": {"get": {"parameters": [{"name": "q", "in": "query"}]}}})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), ["parameter_added"])
        self.assertFalse(report.has_breaking_changes)

    def test_path_parameter_is_always_required(self):
        base = _doc({"/a/{id}": {"get": {}}})
        cand = _doc({"/a/{id}": {"get": {"parameters": [{"name": "id", "in": "path"}]}}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual(change.kind, "parameter_added")
        self.assertTrue(change.breaking)

    def test_path_level_parameter_is_merged_into_operations(self):
        base = _doc({"/a/{id}": {"parameters": [{"name": "id", "in": "path", "required": True}],
                                 "get": {}}})
        cand = copy.deepcopy(base)
        cand["paths"]["/a/{id}"]["get"]["parameters"] = [
            {"name": "id", "in": "path", "required": True}]
        self.assertEqual(compare_openapi(base, cand).changes, ())


class AdditiveOptionalFieldTests(unittest.TestCase):
    def test_added_optional_request_field_is_not_breaking(self):
        base = _doc({"/a": {"post": _body_op({"type": "object", "properties": {
            "a": {"type": "string"}}})}})
        cand = _doc({"/a": {"post": _body_op({"type": "object", "properties": {
            "a": {"type": "string"}, "b": {"type": "integer"}}})}})
        report = compare_openapi(base, cand)
        change = _one(report)
        self.assertEqual(change.kind, "request_field_added")
        self.assertFalse(change.breaking)
        self.assertFalse(report.has_breaking_changes)

    def test_added_optional_response_property_is_not_breaking(self):
        base = _doc({"/a": _resp_op({"type": "object", "properties": {
            "id": {"type": "string"}}})})
        cand = _doc({"/a": _resp_op({"type": "object", "properties": {
            "id": {"type": "string"}, "extra": {"type": "string"}}})})
        change = _one(compare_openapi(base, cand))
        self.assertEqual(change.kind, "response_property_added")
        self.assertFalse(change.breaking)

    def test_added_required_response_property_is_not_breaking(self):
        base = _doc({"/a": _resp_op({"type": "object", "properties": {}})})
        cand = _doc({"/a": _resp_op({"type": "object", "properties": {
            "id": {"type": "string"}}, "required": ["id"]})})
        change = _one(compare_openapi(base, cand))
        self.assertEqual(change.kind, "response_property_added")
        self.assertFalse(change.breaking)

    def test_newly_required_request_field_is_breaking(self):
        base = _doc({"/a": {"post": _body_op({"type": "object", "properties": {
            "a": {"type": "string"}}})}})
        cand = _doc({"/a": {"post": _body_op({"type": "object", "properties": {
            "a": {"type": "string"}, "b": {"type": "string"}}, "required": ["b"]})}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_field_added")
        self.assertTrue(change.breaking)

    def test_optional_request_field_that_became_required_is_breaking(self):
        base = _doc({"/a": {"post": _body_op({"type": "object", "properties": {
            "a": {"type": "string"}}})}})
        cand = _doc({"/a": {"post": _body_op({"type": "object", "properties": {
            "a": {"type": "string"}}, "required": ["a"]})}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_field_required")
        self.assertTrue(change.breaking)


class NestedSchemaTests(unittest.TestCase):
    def test_nested_required_field_is_breaking_with_dotted_target(self):
        base = _doc({"/a": {"post": _body_op({"type": "object", "properties": {
            "address": {"type": "object", "properties": {"zip": {"type": "string"}}}}})}})
        cand = _doc({"/a": {"post": _body_op({"type": "object", "properties": {
            "address": {"type": "object", "properties": {"zip": {"type": "string"}},
                        "required": ["zip"]}}})}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_field_required")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "address.zip")

    def test_nested_enum_narrowing_in_array_items_is_breaking(self):
        base = _doc({"/a": _resp_op({"type": "object", "properties": {"tags": {
            "type": "array", "items": {"type": "string", "enum": ["a", "b", "c"]}}}})})
        cand = _doc({"/a": _resp_op({"type": "object", "properties": {"tags": {
            "type": "array", "items": {"type": "string", "enum": ["a", "b"]}}}})})
        change = _one(compare_openapi(base, cand))
        self.assertEqual(change.kind, "response_property_enum_narrowed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "tags[]")

    def test_ref_resolved_schema_matches_inline_schema(self):
        inline = {"type": "object", "properties": {"zip": {"type": "string"}}}
        base = _doc({"/a": {"post": _body_op(inline)}})
        cand_schema = {"type": "object", "properties": {"zip": {"type": "string"}},
                       "required": ["zip"]}
        cand = _doc({"/a": {"post": _body_op({"$ref": "#/components/schemas/Addr"})}},
                    components={"schemas": {"Addr": cand_schema}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_field_required")
        self.assertEqual(change.target, "zip")

    def test_recursive_schema_terminates(self):
        node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        base = _doc({"/a": {"post": _body_op({"$ref": "#/components/schemas/Node"})}},
                    components={"schemas": {"Node": node}})
        cand = copy.deepcopy(base)
        self.assertEqual(compare_openapi(base, cand).changes, ())


class EdgeClassTests(unittest.TestCase):
    def test_request_enum_gained_value_is_not_breaking(self):
        base = _doc({"/a": {"post": _body_op({"type": "string", "enum": ["a"]})}})
        cand = _doc({"/a": {"post": _body_op({"type": "string", "enum": ["a", "b"]})}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_field_enum_widened")
        self.assertFalse(change.breaking)

    def test_request_enum_removed_altogether_is_not_breaking(self):
        base = _doc({"/a": {"post": _body_op({"type": "string", "enum": ["a"]})}})
        cand = _doc({"/a": {"post": _body_op({"type": "string"})}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_field_enum_widened")
        self.assertFalse(change.breaking)

    def test_request_enum_value_removed_is_breaking(self):
        base = _doc({"/a": {"post": _body_op({"type": "string", "enum": ["a", "b"]})}})
        cand = _doc({"/a": {"post": _body_op({"type": "string", "enum": ["a"]})}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_field_enum_narrowed")
        self.assertTrue(change.breaking)

    def test_enum_added_to_request_field_without_enum_is_breaking(self):
        base = _doc({"/a": {"post": _body_op({"type": "object", "properties": {
            "color": {"type": "string"}}})}})
        cand = _doc({"/a": {"post": _body_op({"type": "object", "properties": {
            "color": {"type": "string", "enum": ["red"]}}})}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_field_enum_narrowed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "color")

    def test_enum_added_to_parameter_without_enum_is_breaking(self):
        base = _doc({"/a": {"get": {"parameters": [
            {"name": "sort", "in": "query", "schema": {"type": "string"}}]}}})
        cand = _doc({"/a": {"get": {"parameters": [
            {"name": "sort", "in": "query", "schema": {"type": "string",
                                                       "enum": ["asc"]}}]}}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual(change.kind, "parameter_enum_narrowed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "query:sort")

    def test_parameter_that_became_optional_is_not_breaking(self):
        base = _doc({"/a": {"get": {"parameters": [
            {"name": "q", "in": "query", "required": True}]}}})
        cand = _doc({"/a": {"get": {"parameters": [{"name": "q", "in": "query"}]}}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual(change.kind, "parameter_optional")
        self.assertFalse(change.breaking)

    def test_request_field_that_became_optional_is_not_breaking(self):
        base = _doc({"/a": {"post": _body_op({"type": "object", "properties": {
            "a": {"type": "string"}}, "required": ["a"]})}})
        cand = _doc({"/a": {"post": _body_op({"type": "object", "properties": {
            "a": {"type": "string"}}})}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_field_optional")
        self.assertFalse(change.breaking)

    def test_request_body_that_became_required_is_breaking(self):
        base = _doc({"/a": {"post": _body_op({"type": "object"}, required=False)}})
        cand = _doc({"/a": {"post": _body_op({"type": "object"}, required=True)}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_body_required")
        self.assertTrue(change.breaking)

    def test_request_body_that_became_optional_is_not_breaking(self):
        base = _doc({"/a": {"post": _body_op({"type": "object"}, required=True)}})
        cand = _doc({"/a": {"post": _body_op({"type": "object"}, required=False)}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_body_optional")
        self.assertFalse(change.breaking)

    def test_added_optional_request_body_is_not_breaking(self):
        base = _doc({"/a": {"post": {"responses": {"200": {"description": "ok"}}}}})
        cand = _doc({"/a": {"post": _body_op({"type": "object"}, required=False)}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_body_added")
        self.assertFalse(change.breaking)

    def test_added_path_is_not_breaking(self):
        report = compare_openapi(_doc({}), _doc({"/new": {"get": {}}}))
        change = _one(report)
        self.assertEqual(change.kind, "path_added")
        self.assertFalse(change.breaking)
        self.assertFalse(report.has_breaking_changes)

    def test_added_method_is_not_breaking(self):
        base = _doc({"/a": {"get": {}}})
        cand = _doc({"/a": {"get": {}, "put": {}}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual(change.kind, "operation_added")
        self.assertFalse(change.breaking)
        self.assertEqual(change.method, "put")

    def test_added_status_code_is_not_breaking(self):
        base = _doc({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        cand = _doc({"/a": {"get": {"responses": {"200": {"description": "ok"},
                                                  "201": {"description": "created"}}}}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual(change.kind, "response_status_added")
        self.assertFalse(change.breaking)
        self.assertEqual(change.status, "201")

    def test_changed_request_field_type_is_breaking(self):
        base = _doc({"/a": {"post": _body_op({"type": "object", "properties": {
            "n": {"type": "integer"}}})}})
        cand = _doc({"/a": {"post": _body_op({"type": "object", "properties": {
            "n": {"type": "string"}}})}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual(change.kind, "request_field_type_changed")
        self.assertTrue(change.breaking)

    def test_changed_response_property_type_is_breaking(self):
        base = _doc({"/a": _resp_op({"type": "object", "properties": {
            "n": {"type": "integer"}}})})
        cand = _doc({"/a": _resp_op({"type": "object", "properties": {
            "n": {"type": "number"}}})})
        change = _one(compare_openapi(base, cand))
        self.assertEqual(change.kind, "response_property_type_changed")
        self.assertTrue(change.breaking)

    def test_changed_parameter_type_is_breaking(self):
        base = _doc({"/a": {"get": {"parameters": [
            {"name": "n", "in": "query", "schema": {"type": "integer"}}]}}})
        cand = _doc({"/a": {"get": {"parameters": [
            {"name": "n", "in": "query", "schema": {"type": "string"}}]}}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual(change.kind, "parameter_type_changed")
        self.assertTrue(change.breaking)

    def test_response_enum_narrowed_is_breaking(self):
        base = _doc({"/a": _resp_op({"type": "string", "enum": ["a", "b"]})})
        cand = _doc({"/a": _resp_op({"type": "string", "enum": ["a"]})})
        change = _one(compare_openapi(base, cand))
        self.assertEqual(change.kind, "response_property_enum_narrowed")
        self.assertTrue(change.breaking)

    def test_response_enum_added_where_none_is_breaking(self):
        base = _doc({"/a": _resp_op({"type": "string"})})
        cand = _doc({"/a": _resp_op({"type": "string", "enum": ["a"]})})
        change = _one(compare_openapi(base, cand))
        self.assertEqual(change.kind, "response_property_enum_narrowed")
        self.assertTrue(change.breaking)

    def test_response_enum_widened_is_not_breaking(self):
        base = _doc({"/a": _resp_op({"type": "string", "enum": ["a"]})})
        cand = _doc({"/a": _resp_op({"type": "string", "enum": ["a", "b"]})})
        change = _one(compare_openapi(base, cand))
        self.assertEqual(change.kind, "response_property_enum_widened")
        self.assertFalse(change.breaking)

    def test_response_enum_removed_altogether_is_not_breaking(self):
        base = _doc({"/a": _resp_op({"type": "string", "enum": ["a"]})})
        cand = _doc({"/a": _resp_op({"type": "string"})})
        change = _one(compare_openapi(base, cand))
        self.assertEqual(change.kind, "response_property_enum_widened")
        self.assertFalse(change.breaking)

    def test_response_property_became_optional_is_breaking(self):
        base = _doc({"/a": _resp_op({"type": "object", "properties": {
            "id": {"type": "string"}}, "required": ["id"]})})
        cand = _doc({"/a": _resp_op({"type": "object", "properties": {
            "id": {"type": "string"}}})})
        change = _one(compare_openapi(base, cand))
        self.assertEqual(change.kind, "response_property_optional")
        self.assertTrue(change.breaking)

    def test_response_property_became_required_is_not_breaking(self):
        base = _doc({"/a": _resp_op({"type": "object", "properties": {
            "id": {"type": "string"}}})})
        cand = _doc({"/a": _resp_op({"type": "object", "properties": {
            "id": {"type": "string"}}, "required": ["id"]})})
        change = _one(compare_openapi(base, cand))
        self.assertEqual(change.kind, "response_property_required")
        self.assertFalse(change.breaking)


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.base = _doc({
            "/z": {"get": {"parameters": [{"name": "q", "in": "query"}]}, "delete": {}},
            "/a": {"post": _body_op({"type": "object", "properties": {
                "x": {"type": "string"}, "y": {"type": "string"}}})},
        })
        self.cand = _doc({
            "/a": {"post": _body_op({"type": "object", "properties": {
                "x": {"type": "integer"}, "z": {"type": "string"}}})},
            "/z": {"get": {"parameters": [{"name": "q", "in": "query", "required": True}]}},
        })

    def test_changes_are_sorted_by_path_then_method(self):
        report = compare_openapi(self.base, self.cand)
        keys = [(c.path, c.method or "", c.kind, c.target) for c in report.changes]
        self.assertEqual(keys, sorted(keys, key=lambda k: (k[0], HTTP_METHODS.index(k[1]) if k[1] else -1, k[2], k[3])))
        self.assertEqual(report.changes[0].path, "/a")

    def test_result_does_not_depend_on_dict_ordering(self):
        reordered_base = dict(reversed(list(self.base.items())))
        reordered_base["paths"] = dict(reversed(list(self.base["paths"].items())))
        first = compare_openapi(self.base, self.cand)
        second = compare_openapi(reordered_base, self.cand)
        self.assertEqual(first, second)
        self.assertIsInstance(first.changes, tuple)
        self.assertTrue(all(isinstance(c, OpenApiChange) for c in first.changes))

    def test_has_breaking_changes_is_true_when_any_change_is_breaking(self):
        self.assertTrue(compare_openapi(self.base, self.cand).has_breaking_changes)

    def test_identical_documents_have_no_changes(self):
        report = compare_openapi(self.base, copy.deepcopy(self.base))
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_to_dict_exposes_gate_verdict_and_changes(self):
        data = compare_openapi(self.base, self.cand).to_dict()
        self.assertTrue(data["has_breaking_changes"])
        self.assertEqual(data["changes"][0]["path"], "/a")

    def test_unresolvable_ref_raises(self):
        base = _doc({"/a": {"post": _body_op({"$ref": "#/components/schemas/Missing"})}})
        with self.assertRaises(ValueError):
            compare_openapi(base, copy.deepcopy(base))

    def test_non_mapping_document_raises(self):
        with self.assertRaises(TypeError):
            compare_openapi("{}", {})


if __name__ == "__main__":
    unittest.main()
