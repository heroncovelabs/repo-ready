import json
import unittest

from repo_ready.openapi_diff_d25o1_118 import (
    BREAKING,
    NON_BREAKING,
    CompareResult,
    compare_openapi,
)


def doc(paths, **extra):
    base = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths}
    base.update(extra)
    return base


def body(schema):
    return {"requestBody": {"content": {"application/json": {"schema": schema}}}}


def reply(schema):
    return {"200": {"description": "ok", "content": {"application/json": {"schema": schema}}}}


def kinds(result: CompareResult):
    return [(c.severity, c.kind, c.subject) for c in result.changes]


class TestRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        before = doc({"/a": {"get": {"responses": {}}}, "/b": {"get": {"responses": {}}}})
        after = doc({"/a": {"get": {"responses": {}}}})
        result = compare_openapi(before, after)
        self.assertEqual(kinds(result), [(BREAKING, "path_removed", None)])
        self.assertEqual(result.changes[0].path, "/b")
        self.assertTrue(result.has_breaking_changes)

    def test_removed_operation_is_breaking(self):
        before = doc({"/a": {"get": {"responses": {}}, "delete": {"responses": {}}}})
        after = doc({"/a": {"get": {"responses": {}}}})
        result = compare_openapi(before, after)
        self.assertEqual(kinds(result), [(BREAKING, "operation_removed", None)])
        self.assertEqual(result.changes[0].method, "delete")

    def test_removed_response_status_is_breaking(self):
        before = doc({"/a": {"get": {"responses": {"200": {"description": "ok"}, "404": {"description": "nf"}}}}})
        after = doc({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        result = compare_openapi(before, after)
        self.assertEqual(kinds(result), [(BREAKING, "response_removed", "404")])

    def test_added_response_status_is_non_breaking(self):
        before = doc({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        after = doc({"/a": {"get": {"responses": {"200": {"description": "ok"}, "404": {"description": "nf"}}}}})
        result = compare_openapi(before, after)
        self.assertEqual(kinds(result), [(NON_BREAKING, "response_added", "404")])
        self.assertFalse(result.has_breaking_changes)

    def test_added_path_and_operation_are_non_breaking(self):
        before = doc({"/a": {"get": {"responses": {}}}})
        after = doc({"/a": {"get": {"responses": {}}, "post": {"responses": {}}}, "/b": {"get": {"responses": {}}}})
        result = compare_openapi(before, after)
        # Sorted by path: "/a" (operation added) before "/b" (path added).
        self.assertEqual(
            kinds(result),
            [(NON_BREAKING, "operation_added", None), (NON_BREAKING, "path_added", None)],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_identical_documents_have_no_changes(self):
        spec = doc({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        result = compare_openapi(spec, json.loads(json.dumps(spec)))
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)


class TestParameters(unittest.TestCase):
    def test_new_required_query_param_is_breaking(self):
        before = doc({"/a": {"get": {"responses": {}}}})
        after = doc({"/a": {"get": {"parameters": [{"name": "q", "in": "query", "required": True}], "responses": {}}}})
        result = compare_openapi(before, after)
        self.assertEqual(kinds(result), [(BREAKING, "parameter_required_added", "q")])
        self.assertEqual(result.changes[0].message, "operation GET /a now requires query parameter 'q'")

    def test_optional_param_becoming_required_is_breaking(self):
        before = doc({"/a": {"get": {"parameters": [{"name": "q", "in": "query"}], "responses": {}}}})
        after = doc({"/a": {"get": {"parameters": [{"name": "q", "in": "query", "required": True}], "responses": {}}}})
        result = compare_openapi(before, after)
        self.assertEqual(kinds(result), [(BREAKING, "parameter_required_added", "q")])

    def test_new_optional_param_is_non_breaking(self):
        before = doc({"/a": {"get": {"responses": {}}}})
        after = doc({"/a": {"get": {"parameters": [{"name": "q", "in": "query"}], "responses": {}}}})
        result = compare_openapi(before, after)
        self.assertEqual(kinds(result), [(NON_BREAKING, "parameter_added", "q")])
        self.assertFalse(result.has_breaking_changes)

    def test_path_parameter_is_always_required(self):
        before = doc({"/a/{id}": {"get": {"responses": {}}}})
        after = doc({"/a/{id}": {"get": {"parameters": [{"name": "id", "in": "path"}], "responses": {}}}})
        result = compare_openapi(before, after)
        self.assertEqual(kinds(result), [(BREAKING, "parameter_required_added", "id")])

    def test_path_level_parameter_is_shared_by_operations(self):
        before = doc({"/a": {"parameters": [], "get": {"responses": {}}}})
        after = doc({"/a": {"parameters": [{"name": "k", "in": "header", "required": True}], "get": {"responses": {}}}})
        result = compare_openapi(before, after)
        self.assertEqual(kinds(result), [(BREAKING, "parameter_required_added", "k")])

    def test_ref_parameter_is_resolved(self):
        before = doc({"/a": {"get": {"responses": {}}}}, components={"parameters": {"Lim": {"name": "limit", "in": "query", "required": True}}})
        after = doc(
            {"/a": {"get": {"parameters": [{"$ref": "#/components/parameters/Lim"}], "responses": {}}}},
            components={"parameters": {"Lim": {"name": "limit", "in": "query", "required": True}}},
        )
        result = compare_openapi(before, after)
        self.assertEqual(kinds(result), [(BREAKING, "parameter_required_added", "limit")])

    def test_removed_parameter_is_non_breaking(self):
        before = doc({"/a": {"get": {"parameters": [{"name": "q", "in": "query"}], "responses": {}}}})
        after = doc({"/a": {"get": {"responses": {}}}})
        result = compare_openapi(before, after)
        self.assertEqual(kinds(result), [(NON_BREAKING, "parameter_removed", "q")])


class TestSchemas(unittest.TestCase):
    def test_new_required_request_field_is_breaking(self):
        before = doc({"/u": {"post": dict(body({"type": "object", "properties": {"name": {"type": "string"}}}), responses={})}})
        after = doc({"/u": {"post": dict(body({
            "type": "object",
            "properties": {"name": {"type": "string"}, "email": {"type": "string"}},
            "required": ["email"],
        }), responses={})}})
        result = compare_openapi(before, after)
        self.assertEqual(kinds(result), [(BREAKING, "request_field_required", "email")])

    def test_additive_optional_request_field_is_non_breaking(self):
        before = doc({"/u": {"post": dict(body({"type": "object", "properties": {"name": {"type": "string"}}}), responses={})}})
        after = doc({"/u": {"post": dict(body({
            "type": "object",
            "properties": {"name": {"type": "string"}, "nick": {"type": "string"}},
        }), responses={})}})
        result = compare_openapi(before, after)
        self.assertEqual(kinds(result), [(NON_BREAKING, "optional_field_added", "nick")])
        self.assertFalse(result.has_breaking_changes)

    def test_existing_field_becoming_required_is_breaking(self):
        before = doc({"/u": {"post": dict(body({"type": "object", "properties": {"name": {"type": "string"}}}), responses={})}})
        after = doc({"/u": {"post": dict(body({
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        }), responses={})}})
        result = compare_openapi(before, after)
        self.assertEqual(kinds(result), [(BREAKING, "request_field_required", "name")])

    def test_narrowed_enum_is_breaking(self):
        before = doc({"/u": {"post": dict(body({"type": "object", "properties": {"color": {"enum": ["red", "green", "blue"]}}}), responses={})}})
        after = doc({"/u": {"post": dict(body({"type": "object", "properties": {"color": {"enum": ["red", "green"]}}}), responses={})}})
        result = compare_openapi(before, after)
        self.assertEqual(kinds(result), [(BREAKING, "enum_narrowed", "color")])
        self.assertIn('["blue"]', result.changes[0].message)

    def test_widened_enum_is_not_reported(self):
        before = doc({"/u": {"post": dict(body({"enum": ["red"]}), responses={})}})
        after = doc({"/u": {"post": dict(body({"enum": ["red", "blue"]}), responses={})}})
        self.assertEqual(compare_openapi(before, after).changes, ())

    def test_removed_response_property_is_breaking(self):
        before = doc({"/u": {"get": {"responses": reply({"type": "object", "properties": {"id": {"type": "integer"}, "name": {"type": "string"}}})}}})
        after = doc({"/u": {"get": {"responses": reply({"type": "object", "properties": {"id": {"type": "integer"}}})}}})
        result = compare_openapi(before, after)
        self.assertEqual(kinds(result), [(BREAKING, "response_property_removed", "name")])

    def test_added_response_property_is_non_breaking(self):
        before = doc({"/u": {"get": {"responses": reply({"type": "object", "properties": {"id": {"type": "integer"}}})}}})
        after = doc({"/u": {"get": {"responses": reply({"type": "object", "properties": {"id": {"type": "integer"}, "tag": {"type": "string"}}})}}})
        result = compare_openapi(before, after)
        self.assertEqual(kinds(result), [(NON_BREAKING, "optional_field_added", "tag")])

    def test_nested_removed_field_reports_dotted_path(self):
        old = {"type": "object", "properties": {"address": {"type": "object", "properties": {"zip": {"type": "string"}, "city": {"type": "string"}}}}}
        new = {"type": "object", "properties": {"address": {"type": "object", "properties": {"city": {"type": "string"}}}}}
        before = doc({"/u": {"get": {"responses": reply(old)}}})
        after = doc({"/u": {"get": {"responses": reply(new)}}})
        result = compare_openapi(before, after)
        self.assertEqual(kinds(result), [(BREAKING, "response_property_removed", "address.zip")])

    def test_nested_new_required_request_field_reports_dotted_path(self):
        old = {"type": "object", "properties": {"address": {"type": "object", "properties": {"city": {"type": "string"}}}}}
        new = {"type": "object", "properties": {"address": {"type": "object", "properties": {"city": {"type": "string"}, "zip": {"type": "string"}}, "required": ["zip"]}}}
        before = doc({"/u": {"post": dict(body(old), responses={})}})
        after = doc({"/u": {"post": dict(body(new), responses={})}})
        result = compare_openapi(before, after)
        self.assertEqual(kinds(result), [(BREAKING, "request_field_required", "address.zip")])

    def test_array_item_schema_diff_keeps_prefix(self):
        old = {"type": "array", "items": {"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}}}}
        new = {"type": "array", "items": {"type": "object", "properties": {"a": {"type": "string"}}}}
        before = doc({"/u": {"get": {"responses": reply(old)}}})
        after = doc({"/u": {"get": {"responses": reply(new)}}})
        result = compare_openapi(before, after)
        self.assertEqual(kinds(result), [(BREAKING, "response_property_removed", "b")])


class TestOrderingAndErrors(unittest.TestCase):
    def test_changes_are_sorted_deterministically(self):
        before = doc({
            "/z": {"get": {"responses": {}}},
            "/a": {"get": {"responses": {}}, "post": {"responses": {}}},
        })
        after = doc({"/a": {"get": {"responses": {}}}})
        result = compare_openapi(before, after)
        self.assertEqual([c.path for c in result.changes], ["/a", "/z"])
        self.assertEqual(result, compare_openapi(before, after))

    def test_to_dict_has_all_fields(self):
        before = doc({"/a": {"get": {"responses": {}}}})
        after = doc({})
        change = compare_openapi(before, after).changes[0]
        self.assertEqual(
            change.to_dict(),
            {
                "severity": BREAKING,
                "kind": "path_removed",
                "path": "/a",
                "method": None,
                "subject": None,
                "message": "path /a was removed",
            },
        )

    def test_accepts_json_text(self):
        before = json.dumps(doc({"/a": {"get": {"responses": {}}}}))
        after = json.dumps(doc({}))
        self.assertTrue(compare_openapi(before, after).has_breaking_changes)

    def test_invalid_json_text_raises(self):
        with self.assertRaises(ValueError):
            compare_openapi("{not json", "{}")

    def test_non_object_document_raises(self):
        with self.assertRaises(TypeError):
            compare_openapi([], {})

    def test_non_object_paths_raises(self):
        with self.assertRaises(ValueError):
            compare_openapi({"paths": []}, {})

    def test_non_object_path_item_raises(self):
        with self.assertRaises(ValueError):
            compare_openapi({"paths": {"/a": 1}}, {"paths": {}})

    def test_non_local_ref_raises(self):
        before = doc({"/a": {"get": {"parameters": [{"$ref": "http://x/y.json"}], "responses": {}}}})
        after = doc({"/a": {"get": {"responses": {}}}})
        with self.assertRaises(ValueError):
            compare_openapi(before, after)

    def test_unresolved_ref_raises(self):
        before = doc({"/a": {"get": {"parameters": [{"$ref": "#/components/parameters/Nope"}], "responses": {}}}})
        with self.assertRaises(ValueError):
            compare_openapi(before, before)


if __name__ == "__main__":
    unittest.main()
