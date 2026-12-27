import copy
import json
import unittest

from repo_ready.openapi_diff_d27o10c_112 import (
    BREAKING,
    NON_BREAKING,
    ChangeRecord,
    CompareResult,
    compare_openapi,
)


def spec(paths: dict, components: dict | None = None) -> dict:
    doc = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths}
    if components is not None:
        doc["components"] = components
    return doc


def body(properties: dict, required: list | None = None) -> dict:
    schema: dict = {"type": "object", "properties": properties}
    if required is not None:
        schema["required"] = required
    return {"content": {"application/json": {"schema": schema}}}


def response(properties: dict) -> dict:
    return {"description": "ok", **body(properties)}


def kinds(result: CompareResult) -> list[tuple[str, str, str]]:
    return [(c.severity, c.kind, c.location) for c in result.changes]


USERS_GET = {"get": {"responses": {"200": {"description": "ok"}}}}


class TestPathsAndOperations(unittest.TestCase):
    def test_identical_documents_have_no_changes(self) -> None:
        doc = spec({"/users": USERS_GET})
        result = compare_openapi(doc, copy.deepcopy(doc))
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_empty_documents_have_no_changes(self) -> None:
        result = compare_openapi({}, {"paths": {}})
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_removed_path_is_breaking(self) -> None:
        base = spec({"/users": USERS_GET, "/items": USERS_GET})
        candidate = spec({"/items": USERS_GET})
        result = compare_openapi(base, candidate)
        self.assertEqual(len(result.changes), 1)
        change = result.changes[0]
        self.assertEqual(change.severity, BREAKING)
        self.assertEqual(change.kind, "path_removed")
        self.assertEqual(change.path, "/users")
        self.assertIsNone(change.method)
        self.assertEqual(change.location, "")
        self.assertTrue(result.has_breaking_changes)

    def test_removed_operation_is_breaking(self) -> None:
        base = spec({"/users": {"get": USERS_GET["get"], "delete": {"responses": {}}}})
        candidate = spec({"/users": USERS_GET})
        result = compare_openapi(base, candidate)
        self.assertEqual(
            [(c.severity, c.kind, c.method) for c in result.changes],
            [(BREAKING, "operation_removed", "delete")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_added_path_and_operation_are_non_breaking(self) -> None:
        base = spec({"/users": USERS_GET})
        candidate = spec({"/users": {**USERS_GET, "post": {"responses": {}}}, "/x": USERS_GET})
        result = compare_openapi(base, candidate)
        self.assertEqual(
            [(c.severity, c.kind, c.path, c.method) for c in result.changes],
            [
                (NON_BREAKING, "operation_added", "/users", "post"),
                (NON_BREAKING, "path_added", "/x", None),
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_removed_response_status_is_breaking(self) -> None:
        base = spec({"/users": {"get": {"responses": {
            "200": {"description": "ok"}, "404": {"description": "missing"}}}}})
        candidate = spec({"/users": USERS_GET})
        result = compare_openapi(base, candidate)
        self.assertEqual(kinds(result), [(BREAKING, "response_removed", "responses.404")])

    def test_added_response_status_is_non_breaking(self) -> None:
        base = spec({"/users": USERS_GET})
        candidate = spec({"/users": {"get": {"responses": {
            "200": {"description": "ok"}, "404": {"description": "missing"}}}}})
        result = compare_openapi(base, candidate)
        self.assertEqual(kinds(result), [(NON_BREAKING, "response_added", "responses.404")])
        self.assertFalse(result.has_breaking_changes)


class TestParameters(unittest.TestCase):
    def _get(self, *params: dict) -> dict:
        return spec({"/users": {"get": {"parameters": list(params),
                                        "responses": {"200": {"description": "ok"}}}}})

    def test_new_required_query_parameter_is_breaking(self) -> None:
        base = self._get()
        candidate = self._get({"name": "limit", "in": "query", "required": True})
        result = compare_openapi(base, candidate)
        self.assertEqual(
            kinds(result),
            [(BREAKING, "parameter_added_required", "parameters.query.limit")],
        )
        self.assertEqual(result.changes[0].method, "get")
        self.assertTrue(result.has_breaking_changes)

    def test_new_optional_parameter_is_non_breaking(self) -> None:
        base = self._get()
        candidate = self._get({"name": "limit", "in": "query"})
        result = compare_openapi(base, candidate)
        self.assertEqual(kinds(result), [(NON_BREAKING, "parameter_added", "parameters.query.limit")])
        self.assertFalse(result.has_breaking_changes)

    def test_optional_parameter_becoming_required_is_breaking(self) -> None:
        base = self._get({"name": "q", "in": "query"})
        candidate = self._get({"name": "q", "in": "query", "required": True})
        result = compare_openapi(base, candidate)
        self.assertEqual(kinds(result), [(BREAKING, "parameter_became_required", "parameters.query.q")])

    def test_required_parameter_becoming_optional_is_non_breaking(self) -> None:
        base = self._get({"name": "q", "in": "query", "required": True})
        candidate = self._get({"name": "q", "in": "query"})
        result = compare_openapi(base, candidate)
        self.assertEqual(kinds(result), [(NON_BREAKING, "parameter_became_optional", "parameters.query.q")])

    def test_removed_required_parameter_is_breaking(self) -> None:
        base = self._get({"name": "id", "in": "query", "required": True})
        result = compare_openapi(base, self._get())
        self.assertEqual(kinds(result), [(BREAKING, "parameter_removed", "parameters.query.id")])

    def test_removed_optional_parameter_is_non_breaking(self) -> None:
        base = self._get({"name": "q", "in": "query"})
        result = compare_openapi(base, self._get())
        self.assertEqual(kinds(result), [(NON_BREAKING, "parameter_removed", "parameters.query.q")])
        self.assertFalse(result.has_breaking_changes)

    def test_path_parameter_is_always_required(self) -> None:
        base = self._get()
        candidate = self._get({"name": "id", "in": "path"})
        result = compare_openapi(base, candidate)
        self.assertEqual(kinds(result), [(BREAKING, "parameter_added_required", "parameters.path.id")])

    def test_parameter_identity_uses_location_and_name(self) -> None:
        base = self._get({"name": "id", "in": "query", "required": True})
        candidate = self._get({"name": "id", "in": "header", "required": True})
        result = compare_openapi(base, candidate)
        self.assertEqual(
            kinds(result),
            [
                (BREAKING, "parameter_added_required", "parameters.header.id"),
                (BREAKING, "parameter_removed", "parameters.query.id"),
            ],
        )

    def test_parameter_ref_is_resolved(self) -> None:
        components = {"parameters": {"Limit": {"name": "limit", "in": "query", "required": True}}}
        base = spec({"/users": USERS_GET}, components)
        candidate = spec(
            {"/users": {"get": {
                "parameters": [{"$ref": "#/components/parameters/Limit"}],
                "responses": {"200": {"description": "ok"}},
            }}},
            components,
        )
        result = compare_openapi(base, candidate)
        self.assertEqual(kinds(result), [(BREAKING, "parameter_added_required", "parameters.query.limit")])

    def test_path_level_parameters_are_inherited(self) -> None:
        base = spec({"/users/{id}": {
            "parameters": [{"name": "id", "in": "path"}],
            "get": {"responses": {"200": {"description": "ok"}}},
        }})
        candidate = spec({"/users/{id}": {
            "parameters": [{"name": "id", "in": "path"}],
            "get": {"responses": {"200": {"description": "ok"}}},
        }})
        self.assertEqual(compare_openapi(base, candidate).changes, ())


class TestRequestSchemas(unittest.TestCase):
    def _post(self, schema_body: dict) -> dict:
        return spec({"/users": {"post": {"requestBody": schema_body,
                                         "responses": {"201": {"description": "ok"}}}}})

    def test_new_required_request_field_is_breaking(self) -> None:
        base = self._post(body({"name": {"type": "string"}}, ["name"]))
        candidate = self._post(body(
            {"name": {"type": "string"}, "email": {"type": "string"}}, ["name", "email"]))
        result = compare_openapi(base, candidate)
        self.assertEqual(kinds(result), [(BREAKING, "request_field_added_required", "requestBody.email")])
        self.assertTrue(result.has_breaking_changes)

    def test_additive_optional_request_field_is_non_breaking(self) -> None:
        base = self._post(body({"name": {"type": "string"}}, ["name"]))
        candidate = self._post(body(
            {"name": {"type": "string"}, "nickname": {"type": "string"}}, ["name"]))
        result = compare_openapi(base, candidate)
        self.assertEqual(kinds(result), [(NON_BREAKING, "field_added", "requestBody.nickname")])
        self.assertFalse(result.has_breaking_changes)

    def test_existing_field_becoming_required_is_breaking(self) -> None:
        base = self._post(body({"name": {"type": "string"}}))
        candidate = self._post(body({"name": {"type": "string"}}, ["name"]))
        result = compare_openapi(base, candidate)
        self.assertEqual(kinds(result), [(BREAKING, "request_field_became_required", "requestBody.name")])

    def test_enum_narrowing_is_breaking(self) -> None:
        base = self._post(body({"status": {"type": "string", "enum": ["a", "b", "c"]}}))
        candidate = self._post(body({"status": {"type": "string", "enum": ["a", "b"]}}))
        result = compare_openapi(base, candidate)
        self.assertEqual(kinds(result), [(BREAKING, "enum_narrowed", "requestBody.status")])
        self.assertIn("'c'", result.changes[0].message)

    def test_field_that_becomes_required_and_narrows_enum_reports_both(self) -> None:
        base = self._post(body({"status": {"type": "string", "enum": ["a", "b"]}}))
        candidate = self._post(body(
            {"status": {"type": "string", "enum": ["a"]}}, ["status"]))
        result = compare_openapi(base, candidate)
        self.assertEqual(
            kinds(result),
            [
                (BREAKING, "enum_narrowed", "requestBody.status"),
                (BREAKING, "request_field_became_required", "requestBody.status"),
            ],
        )

    def test_enum_widening_is_non_breaking(self) -> None:
        base = self._post(body({"status": {"type": "string", "enum": ["a"]}}))
        candidate = self._post(body({"status": {"type": "string", "enum": ["a", "b"]}}))
        self.assertEqual(compare_openapi(base, candidate).changes, ())

    def test_nested_object_field_diffs_are_reported_with_full_location(self) -> None:
        address_base = {"type": "object", "properties": {"zip": {"type": "string"}}}
        address_new = {
            "type": "object",
            "properties": {"zip": {"type": "integer"}, "city": {"type": "string"}},
            "required": ["city"],
        }
        base = self._post(body({"address": address_base}))
        candidate = self._post(body({"address": address_new}))
        result = compare_openapi(base, candidate)
        self.assertEqual(
            kinds(result),
            [
                (BREAKING, "request_field_added_required", "requestBody.address.city"),
                (BREAKING, "type_changed", "requestBody.address.zip"),
            ],
        )

    def test_nested_array_item_required_field_is_breaking(self) -> None:
        base = self._post(body({"tags": {"type": "array", "items": {
            "type": "object", "properties": {"id": {"type": "string"}}}}}))
        candidate = self._post(body({"tags": {"type": "array", "items": {
            "type": "object", "properties": {"id": {"type": "string"}},
            "required": ["id"]}}}))
        result = compare_openapi(base, candidate)
        self.assertEqual(kinds(result), [(BREAKING, "request_field_became_required", "requestBody.tags[].id")])


class TestResponseSchemas(unittest.TestCase):
    def _get(self, schema_body: dict) -> dict:
        return spec({"/users": {"get": {"responses": {"200": schema_body}}}})

    def test_removed_response_property_is_breaking(self) -> None:
        base = self._get(response({"id": {"type": "string"}, "name": {"type": "string"}}))
        candidate = self._get(response({"id": {"type": "string"}}))
        result = compare_openapi(base, candidate)
        self.assertEqual(kinds(result), [(BREAKING, "response_property_removed", "responses.200.name")])
        self.assertTrue(result.has_breaking_changes)

    def test_added_response_property_is_non_breaking(self) -> None:
        base = self._get(response({"id": {"type": "string"}}))
        candidate = self._get(response({"id": {"type": "string"}, "name": {"type": "string"}}))
        result = compare_openapi(base, candidate)
        self.assertEqual(kinds(result), [(NON_BREAKING, "field_added", "responses.200.name")])
        self.assertFalse(result.has_breaking_changes)

    def test_nested_removed_response_property_is_breaking(self) -> None:
        base = self._get(response({"user": {"type": "object", "properties": {
            "id": {"type": "string"}, "email": {"type": "string"}}}}))
        candidate = self._get(response({"user": {"type": "object", "properties": {
            "id": {"type": "string"}}}}))
        result = compare_openapi(base, candidate)
        self.assertEqual(kinds(result), [(BREAKING, "response_property_removed", "responses.200.user.email")])


class TestInputHandling(unittest.TestCase):
    def test_json_text_inputs_are_accepted(self) -> None:
        base = json.dumps(spec({"/users": USERS_GET}))
        candidate = json.dumps(spec({}))
        result = compare_openapi(base, candidate)
        self.assertEqual(kinds(result), [(BREAKING, "path_removed", "")])

    def test_invalid_json_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            compare_openapi("{not json", {})

    def test_non_object_document_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi([], {})

    def test_malformed_paths_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            compare_openapi({"paths": []}, {})

    def test_non_local_ref_raises_value_error(self) -> None:
        doc = spec({"/users": {"get": {"parameters": [{"$ref": "other.json#/x"}]}}})
        with self.assertRaises(ValueError):
            compare_openapi(doc, doc)

    def test_unresolved_ref_raises_value_error(self) -> None:
        doc = spec({"/users": {"get": {"parameters": [{"$ref": "#/components/parameters/Nope"}]}}})
        with self.assertRaises(ValueError):
            compare_openapi(doc, doc)

    def test_circular_ref_raises_value_error(self) -> None:
        components = {"parameters": {"A": {"$ref": "#/components/parameters/A"}}}
        doc = spec({"/users": {"get": {"parameters": [{"$ref": "#/components/parameters/A"}]}}},
                   components)
        with self.assertRaises(ValueError):
            compare_openapi(doc, doc)

    def test_parameter_without_name_raises_value_error(self) -> None:
        doc = spec({"/users": {"get": {"parameters": [{"in": "query"}]}}})
        with self.assertRaises(ValueError):
            compare_openapi(doc, doc)


class TestResultShape(unittest.TestCase):
    def test_changes_are_sorted_deterministically(self) -> None:
        base = spec({
            "/b": {"get": USERS_GET["get"]},
            "/a": {"get": USERS_GET["get"], "put": {"responses": {}}},
        })
        candidate = spec({"/a": {"get": USERS_GET["get"]}})
        result = compare_openapi(base, candidate)
        self.assertEqual(
            [(c.path, c.method, c.kind) for c in result.changes],
            [
                ("/a", "put", "operation_removed"),
                ("/b", None, "path_removed"),
            ],
        )
        self.assertEqual(result, compare_openapi(base, candidate))

    def test_breaking_and_non_breaking_partitions(self) -> None:
        base = spec({"/users": USERS_GET, "/old": USERS_GET})
        candidate = spec({"/users": USERS_GET, "/new": USERS_GET})
        result = compare_openapi(base, candidate)
        self.assertEqual([c.path for c in result.breaking], ["/old"])
        self.assertEqual([c.path for c in result.non_breaking], ["/new"])

    def test_to_dict_contains_gate_and_records(self) -> None:
        base = spec({"/users": USERS_GET})
        candidate = spec({})
        data = compare_openapi(base, candidate).to_dict()
        self.assertTrue(data["has_breaking_changes"])
        self.assertEqual(data["changes"][0]["kind"], "path_removed")
        self.assertIsInstance(compare_openapi(base, candidate).changes[0], ChangeRecord)


if __name__ == "__main__":
    unittest.main()
