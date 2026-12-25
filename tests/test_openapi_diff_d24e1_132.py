import copy
import json
import unittest

from repo_ready.openapi_diff_d24e1_132 import (
    ChangeRecord,
    DiffResult,
    compare_openapi,
)


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _body(schema):
    return {"content": {"application/json": {"schema": schema}}}


BASE = _spec(
    {
        "/users": {
            "get": {"parameters": [{"name": "limit", "in": "query"}], "responses": {"200": _body({"type": "object"})}},
            "post": {"responses": {"201": {"description": "created"}}},
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": {"description": "ok"}}},
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
        "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
    }
)


def _kinds(result):
    return [(c.severity, c.kind, c.path, c.method, c.location) for c in result.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents_have_no_changes(self) -> None:
        result = compare_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_empty_documents(self) -> None:
        self.assertEqual(compare_openapi({}, {}).changes, ())
        self.assertFalse(compare_openapi(_spec({}), {"openapi": "3.0.3"}).has_breaking_changes)

    def test_json_text_inputs_are_accepted(self) -> None:
        result = compare_openapi(json.dumps(BASE), json.dumps(_spec({})))
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(len(result.breaking), 3)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/health"]
        result = compare_openapi(BASE, after)
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(
            _kinds(result), [("breaking", "path_removed", "/health", None, None)]
        )
        self.assertEqual(result.changes[0].message, "path /health was removed")

    def test_removed_method_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/users/{id}"]["delete"]
        result = compare_openapi(BASE, after)
        self.assertEqual(
            _kinds(result),
            [("breaking", "operation_removed", "/users/{id}", "delete", None)],
        )

    def test_removed_status_code_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/health"]["get"]["responses"]["200"]
        result = compare_openapi(BASE, after)
        self.assertEqual(
            _kinds(result), [("breaking", "status_removed", "/health", "get", "status 200")]
        )


class TestAdditiveNonBreaking(unittest.TestCase):
    def test_added_path_and_method_are_non_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/orders"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        result = compare_openapi(BASE, after)
        self.assertFalse(result.has_breaking_changes)
        self.assertEqual(_kinds(result), [("non-breaking", "path_added", "/orders", None, None)])

    def test_added_optional_parameter_is_non_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        self.assertEqual(compare_openapi(BASE, after).changes, ())

    def test_added_status_code_is_non_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/health"]["get"]["responses"]["503"] = {"description": "down"}
        result = compare_openapi(BASE, after)
        self.assertFalse(result.has_breaking_changes)
        self.assertEqual(
            _kinds(result), [("non-breaking", "status_added", "/health", "get", "status 503")]
        )

    def test_parameter_becoming_optional_is_not_breaking(self) -> None:
        before = _spec({"/a": {"get": {"parameters": [{"name": "x", "in": "query", "required": True}]}}})
        after = _spec({"/a": {"get": {"parameters": [{"name": "x", "in": "query"}]}}})
        self.assertEqual(compare_openapi(before, after).changes, ())


class TestNewlyRequiredParameters(unittest.TestCase):
    def test_new_required_query_parameter_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "query", "required": True}
        )
        result = compare_openapi(BASE, after)
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(
            _kinds(result),
            [("breaking", "parameter_required", "/users", "get", "query:tenant")],
        )

    def test_optional_parameter_becoming_required_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        result = compare_openapi(BASE, after)
        self.assertEqual(
            _kinds(result),
            [("breaking", "parameter_required", "/users", "get", "query:limit")],
        )

    def test_path_level_parameter_is_inherited_by_operations(self) -> None:
        before = _spec({"/a/{id}": {"parameters": [{"name": "id", "in": "path"}], "get": {}}})
        after = _spec({"/a/{id}": {"parameters": [{"name": "id", "in": "path"}], "get": {}}})
        self.assertEqual(compare_openapi(before, after).changes, ())

    def test_ref_parameter_is_resolved(self) -> None:
        before = _spec({"/a": {"get": {"parameters": [{"$ref": "#/components/parameters/P"}]}}},
                       components={"parameters": {"P": {"name": "p", "in": "query"}}})
        after = _spec({"/a": {"get": {"parameters": [{"$ref": "#/components/parameters/P"}]}}},
                      components={"parameters": {"P": {"name": "p", "in": "query", "required": True}}})
        result = compare_openapi(before, after)
        self.assertEqual(
            _kinds(result), [("breaking", "parameter_required", "/a", "get", "query:p")]
        )


class TestRequestSchemaChanges(unittest.TestCase):
    def _pair(self, before_schema, after_schema):
        before = _spec({"/u": {"post": {"requestBody": _body(before_schema)}}})
        after = _spec({"/u": {"post": {"requestBody": _body(after_schema)}}})
        return compare_openapi(before, after)

    def test_new_required_field_is_breaking(self) -> None:
        result = self._pair(
            {"type": "object", "properties": {"name": {"type": "string"}}},
            {"type": "object", "properties": {"name": {"type": "string"}, "email": {"type": "string"}},
             "required": ["email"]},
        )
        self.assertEqual(
            _kinds(result),
            [("breaking", "request_field_required", "/u", "post", "body.email")],
        )

    def test_new_optional_field_is_non_breaking(self) -> None:
        result = self._pair(
            {"type": "object", "properties": {"name": {"type": "string"}}},
            {"type": "object", "properties": {"name": {"type": "string"}, "nick": {"type": "string"}}},
        )
        self.assertFalse(result.has_breaking_changes)
        self.assertEqual(_kinds(result), [("non-breaking", "field_added", "/u", "post", "body.nick")])

    def test_narrowed_enum_is_breaking(self) -> None:
        result = self._pair(
            {"type": "string", "enum": ["a", "b", "c"]},
            {"type": "string", "enum": ["a", "b"]},
        )
        self.assertEqual(
            _kinds(result), [("breaking", "enum_narrowed", "/u", "post", "body")]
        )
        self.assertEqual(result.changes[0].message, "body enum narrowed, removed values ['c']")

    def test_widened_enum_is_not_breaking(self) -> None:
        result = self._pair(
            {"type": "string", "enum": ["a"]},
            {"type": "string", "enum": ["a", "b"]},
        )
        self.assertEqual(result.changes, ())

    def test_nested_object_required_field_is_breaking(self) -> None:
        before = {"type": "object", "properties": {"address": {
            "type": "object", "properties": {"city": {"type": "string"}}}}}
        after = {"type": "object", "properties": {"address": {
            "type": "object", "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
            "required": ["zip"]}}}
        result = self._pair(before, after)
        self.assertEqual(
            _kinds(result),
            [("breaking", "request_field_required", "/u", "post", "body.address.zip")],
        )

    def test_nested_array_items_enum_narrowed_is_breaking(self) -> None:
        before = {"type": "object", "properties": {"tags": {
            "type": "array", "items": {"type": "string", "enum": ["x", "y"]}}}}
        after = {"type": "object", "properties": {"tags": {
            "type": "array", "items": {"type": "string", "enum": ["x"]}}}}
        result = self._pair(before, after)
        self.assertEqual(
            _kinds(result), [("breaking", "enum_narrowed", "/u", "post", "body.tags[]")]
        )

    def test_new_request_body_that_is_required_is_breaking(self) -> None:
        before = _spec({"/u": {"post": {}}})
        after = _spec({"/u": {"post": {"requestBody": {"required": True, **_body({"type": "object"})}}}})
        result = compare_openapi(before, after)
        self.assertEqual(
            _kinds(result), [("breaking", "request_body_required", "/u", "post", None)]
        )


class TestResponseSchemaChanges(unittest.TestCase):
    def _pair(self, before_schema, after_schema):
        before = _spec({"/u": {"get": {"responses": {"200": _body(before_schema)}}}})
        after = _spec({"/u": {"get": {"responses": {"200": _body(after_schema)}}}})
        return compare_openapi(before, after)

    def test_removed_response_property_is_breaking(self) -> None:
        result = self._pair(
            {"type": "object", "properties": {"id": {"type": "integer"}, "name": {"type": "string"}}},
            {"type": "object", "properties": {"id": {"type": "integer"}}},
        )
        self.assertEqual(
            _kinds(result),
            [("breaking", "response_property_removed", "/u", "get", "response 200.name")],
        )

    def test_added_response_property_is_non_breaking(self) -> None:
        result = self._pair(
            {"type": "object", "properties": {"id": {"type": "integer"}}},
            {"type": "object", "properties": {"id": {"type": "integer"}, "age": {"type": "integer"}}},
        )
        self.assertEqual(
            _kinds(result), [("non-breaking", "field_added", "/u", "get", "response 200.age")]
        )

    def test_nested_response_property_removed_is_breaking(self) -> None:
        before = {"type": "object", "properties": {"owner": {
            "type": "object", "properties": {"id": {"type": "integer"}, "email": {"type": "string"}}}}}
        after = {"type": "object", "properties": {"owner": {
            "type": "object", "properties": {"id": {"type": "integer"}}}}}
        result = self._pair(before, after)
        self.assertEqual(
            _kinds(result),
            [("breaking", "response_property_removed", "/u", "get", "response 200.owner.email")],
        )

    def test_ref_schema_is_resolved(self) -> None:
        before = _spec(
            {"/u": {"get": {"responses": {"200": _body({"$ref": "#/components/schemas/U"})}}}},
            components={"schemas": {"U": {"type": "object", "properties": {"a": {"type": "string"}}}}},
        )
        after = _spec(
            {"/u": {"get": {"responses": {"200": _body({"$ref": "#/components/schemas/U"})}}}},
            components={"schemas": {"U": {"type": "object", "properties": {}}}},
        )
        result = compare_openapi(before, after)
        self.assertEqual(
            _kinds(result),
            [("breaking", "response_property_removed", "/u", "get", "response 200.a")],
        )


class TestDeterminismAndValidation(unittest.TestCase):
    def test_changes_are_sorted_and_stable(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/health"]
        del after["paths"]["/users/{id}"]["delete"]
        after["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        result = compare_openapi(BASE, after)
        self.assertEqual(
            _kinds(result),
            [
                ("breaking", "path_removed", "/health", None, None),
                ("breaking", "parameter_required", "/users", "get", "query:limit"),
                ("breaking", "operation_removed", "/users/{id}", "delete", None),
            ],
        )
        self.assertEqual(result, compare_openapi(BASE, after))

    def test_result_shape(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/health"]
        result = compare_openapi(BASE, after)
        self.assertIsInstance(result, DiffResult)
        self.assertIsInstance(result.changes, tuple)
        self.assertIsInstance(result.changes[0], ChangeRecord)
        self.assertEqual(
            result.changes[0].to_dict(),
            {
                "severity": "breaking",
                "kind": "path_removed",
                "path": "/health",
                "method": None,
                "location": None,
                "message": "path /health was removed",
            },
        )
        self.assertTrue(result.to_dict()["has_breaking_changes"])

    def test_non_object_document_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi([], {})
        with self.assertRaises(TypeError):
            compare_openapi({}, 3)

    def test_invalid_json_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            compare_openapi("{not json", {})

    def test_malformed_paths_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            compare_openapi({"paths": []}, {})
        with self.assertRaises(ValueError):
            compare_openapi({"paths": {"/a": "x"}}, {})

    def test_malformed_parameter_raises_value_error(self) -> None:
        bad = _spec({"/a": {"get": {"parameters": [{"name": "x"}]}}})
        with self.assertRaises(ValueError):
            compare_openapi(bad, copy.deepcopy(bad))

    def test_remote_ref_raises_value_error(self) -> None:
        bad = _spec({"/a": {"get": {"parameters": [{"$ref": "other.yaml#/P"}]}}})
        with self.assertRaises(ValueError):
            compare_openapi(bad, bad)

    def test_unresolved_ref_raises_value_error(self) -> None:
        bad = _spec({"/a": {"get": {"parameters": [{"$ref": "#/components/parameters/Missing"}]}}})
        with self.assertRaises(ValueError):
            compare_openapi(bad, bad)


class TestGateVerdict(unittest.TestCase):
    def test_non_breaking_only_gate_is_false(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/orders"] = {"get": {}}
        result = compare_openapi(BASE, after)
        self.assertIs(result.has_breaking_changes, False)
        self.assertEqual(result.breaking, ())
        self.assertEqual(len(result.non_breaking), 1)

    def test_breaking_change_sets_gate_and_splits_records(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/health"]
        after["paths"]["/orders"] = {"get": {}}
        result = compare_openapi(BASE, after)
        self.assertIs(result.has_breaking_changes, True)
        self.assertEqual([c.kind for c in result.breaking], ["path_removed"])
        self.assertEqual([c.kind for c in result.non_breaking], ["path_added"])


if __name__ == "__main__":
    unittest.main()
