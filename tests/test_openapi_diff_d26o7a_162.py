import copy
import json
import unittest

from repo_ready.openapi_diff_d26o7a_162 import (
    CHANGE_KINDS,
    ChangeRecord,
    compare_openapi,
)


def _spec(paths, components=None):
    spec = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths}
    if components is not None:
        spec["components"] = components
    return spec


def _json_body(schema, required=None):
    body = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        body["required"] = required
    return body


def _response(schema):
    return {"description": "ok", "content": {"application/json": {"schema": schema}}}


def _kinds(report, breaking=None):
    return [
        change.kind
        for change in report.changes
        if breaking is None or change.breaking == breaking
    ]


def _one(report):
    """Return the only change in ``report``, asserting there is exactly one."""
    changes = report.changes
    assert len(changes) == 1, [c.kind for c in changes]
    return changes[0]


class TestEndpointChanges(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        spec = _spec({"/pets": {"get": {"responses": {"200": _response({"type": "object"})}}}})
        report = compare_openapi(spec, copy.deepcopy(spec))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_path_is_breaking(self):
        base = _spec({"/a": {"get": {}}, "/b": {"get": {}}})
        candidate = _spec({"/a": {"get": {}}})
        report = compare_openapi(base, candidate)
        change = _one(report)
        self.assertEqual((change.kind, change.path, change.breaking), ("path_removed", "/b", True))
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method_is_breaking(self):
        base = _spec({"/a": {"get": {}, "delete": {}}})
        candidate = _spec({"/a": {"get": {}}})
        change = _one(compare_openapi(base, candidate))
        self.assertEqual(
            (change.kind, change.path, change.method, change.breaking),
            ("operation_removed", "/a", "delete", True),
        )

    def test_added_path_is_non_breaking(self):
        base = _spec({"/a": {"get": {}}})
        candidate = _spec({"/a": {"get": {}}, "/b": {"get": {}}})
        report = compare_openapi(base, candidate)
        change = _one(report)
        self.assertEqual((change.kind, change.path, change.breaking), ("path_added", "/b", False))
        self.assertFalse(report.has_breaking_changes)

    def test_added_method_is_non_breaking(self):
        base = _spec({"/a": {"get": {}}})
        candidate = _spec({"/a": {"get": {}, "put": {}}})
        change = _one(compare_openapi(base, candidate))
        self.assertEqual(
            (change.kind, change.method, change.breaking), ("operation_added", "put", False)
        )

    def test_removed_response_status_is_breaking(self):
        base = _spec({"/a": {"get": {"responses": {"200": {"description": "ok"}, "404": {"description": "no"}}}}})
        candidate = _spec({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        change = _one(compare_openapi(base, candidate))
        self.assertEqual(
            (change.kind, change.status, change.breaking), ("response_status_removed", "404", True)
        )

    def test_added_response_status_is_non_breaking(self):
        base = _spec({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        candidate = _spec({"/a": {"get": {"responses": {"200": {"description": "ok"}, "202": {"description": "later"}}}}})
        change = _one(compare_openapi(base, candidate))
        self.assertEqual(
            (change.kind, change.status, change.breaking), ("response_status_added", "202", False)
        )


class TestParameterChanges(unittest.TestCase):
    def _get(self, parameters):
        return _spec({"/a": {"get": {"parameters": parameters, "responses": {"200": {"description": "ok"}}}}})

    def test_new_required_parameter_is_breaking(self):
        base = self._get([])
        candidate = self._get([{"name": "limit", "in": "query", "required": True, "schema": {"type": "integer"}}])
        change = _one(compare_openapi(base, candidate))
        self.assertEqual(
            (change.kind, change.location, change.name, change.breaking),
            ("parameter_added_required", "query", "limit", True),
        )

    def test_optional_parameter_became_required_is_breaking(self):
        base = self._get([{"name": "limit", "in": "query"}])
        candidate = self._get([{"name": "limit", "in": "query", "required": True}])
        change = _one(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("parameter_made_required", True))

    def test_parameter_became_optional_is_non_breaking(self):
        base = self._get([{"name": "limit", "in": "query", "required": True}])
        candidate = self._get([{"name": "limit", "in": "query"}])
        change = _one(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("parameter_made_optional", False))

    def test_added_optional_parameter_is_non_breaking(self):
        base = self._get([])
        candidate = self._get([{"name": "limit", "in": "query"}])
        change = _one(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("parameter_added_optional", False))

    def test_removed_parameter_is_non_breaking(self):
        base = self._get([{"name": "limit", "in": "query"}])
        candidate = self._get([])
        change = _one(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("parameter_removed", False))

    def test_parameter_enum_added_where_none_is_breaking(self):
        base = self._get([{"name": "sort", "in": "query", "schema": {"type": "string"}}])
        candidate = self._get([{"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc", "desc"]}}])
        change = _one(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.name, change.breaking), ("parameter_enum_narrowed", "sort", True))

    def test_parameter_enum_value_removed_is_breaking(self):
        base = self._get([{"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc", "desc"]}}])
        candidate = self._get([{"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc"]}}])
        change = _one(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("parameter_enum_narrowed", True))

    def test_parameter_enum_value_added_is_non_breaking(self):
        base = self._get([{"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc"]}}])
        candidate = self._get([{"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc", "desc"]}}])
        change = _one(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("parameter_enum_widened", False))

    def test_parameter_type_change_is_breaking(self):
        base = self._get([{"name": "limit", "in": "query", "schema": {"type": "integer"}}])
        candidate = self._get([{"name": "limit", "in": "query", "schema": {"type": "string"}}])
        change = _one(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("parameter_type_changed", True))

    def test_path_level_parameter_is_inherited_by_operations(self):
        base = _spec({"/u/{id}": {"parameters": [{"name": "id", "in": "path"}], "get": {}}})
        candidate = _spec({"/u/{id}": {"parameters": [{"name": "id", "in": "path"}], "get": {}}})
        self.assertEqual(compare_openapi(base, candidate).changes, ())

    def test_parameter_ref_is_resolved(self):
        components = {"parameters": {"Limit": {"name": "limit", "in": "query"}}}
        base = _spec({"/a": {"get": {"parameters": [{"$ref": "#/components/parameters/Limit"}]}}}, components)
        candidate = _spec(
            {"/a": {"get": {"parameters": [{"$ref": "#/components/parameters/Limit"}, {"name": "x", "in": "query", "required": True}]}}},
            components,
        )
        change = _one(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.name, change.breaking), ("parameter_added_required", "x", True))


class TestRequestBodyChanges(unittest.TestCase):
    def _post(self, body):
        return _spec({"/a": {"post": {"requestBody": body, "responses": {"200": {"description": "ok"}}}}})

    def test_request_body_became_required_is_breaking(self):
        schema = {"type": "object"}
        base = self._post(_json_body(schema, False))
        candidate = self._post(_json_body(schema, True))
        change = _one(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("request_body_made_required", True))

    def test_added_required_request_body_is_breaking(self):
        base = _spec({"/a": {"post": {"responses": {"200": {"description": "ok"}}}}})
        candidate = self._post(_json_body({"type": "object"}, True))
        change = _one(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("request_body_added_required", True))

    def test_request_body_became_optional_is_non_breaking(self):
        schema = {"type": "object"}
        base = self._post(_json_body(schema, True))
        candidate = self._post(_json_body(schema, False))
        change = _one(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("request_body_made_optional", False))

    def test_removed_request_body_is_non_breaking(self):
        base = self._post(_json_body({"type": "object"}, False))
        candidate = _spec({"/a": {"post": {"responses": {"200": {"description": "ok"}}}}})
        change = _one(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("request_body_removed", False))

    def test_removed_request_media_type_is_breaking(self):
        schema = {"type": "object"}
        base = self._post({"content": {"application/json": {"schema": schema}, "text/plain": {}}})
        candidate = self._post({"content": {"application/json": {"schema": schema}}})
        change = _one(compare_openapi(base, candidate))
        self.assertEqual(
            (change.kind, change.name, change.breaking), ("request_media_type_removed", "text/plain", True)
        )


class TestRequestSchemaChanges(unittest.TestCase):
    def _post(self, schema):
        return _spec({"/a": {"post": {"requestBody": _json_body(schema, True), "responses": {"200": {"description": "ok"}}}}})

    def test_newly_required_request_field_is_breaking(self):
        base = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        candidate = self._post({"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]})
        change = _one(compare_openapi(base, candidate))
        self.assertEqual(
            (change.kind, change.field, change.breaking), ("request_field_made_required", "name", True)
        )

    def test_added_required_request_field_is_breaking(self):
        base = self._post({"type": "object", "properties": {}})
        candidate = self._post({"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]})
        change = _one(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("request_field_added_required", True))

    def test_request_field_became_optional_is_non_breaking(self):
        base = self._post({"type": "object", "required": ["name"], "properties": {"name": {"type": "string"}}})
        candidate = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        change = _one(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("request_field_made_optional", False))

    def test_added_optional_request_field_is_non_breaking(self):
        base = self._post({"type": "object", "properties": {}})
        candidate = self._post({"type": "object", "properties": {"nick": {"type": "string"}}})
        change = _one(compare_openapi(base, candidate))
        self.assertEqual(
            (change.kind, change.field, change.breaking), ("request_field_added_optional", "nick", False)
        )

    def test_removed_request_field_is_non_breaking(self):
        base = self._post({"type": "object", "properties": {"nick": {"type": "string"}}})
        candidate = self._post({"type": "object", "properties": {}})
        change = _one(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("request_field_removed", False))

    def test_request_field_enum_added_where_none_is_breaking(self):
        base = self._post({"type": "object", "properties": {"color": {"type": "string"}}})
        candidate = self._post({"type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}}})
        change = _one(compare_openapi(base, candidate))
        self.assertEqual(
            (change.kind, change.field, change.breaking), ("request_field_enum_narrowed", "color", True)
        )

    def test_request_field_enum_value_removed_is_breaking(self):
        base = self._post({"type": "object", "properties": {"color": {"type": "string", "enum": ["red", "blue"]}}})
        candidate = self._post({"type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}}})
        change = _one(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("request_field_enum_narrowed", True))

    def test_request_field_enum_value_added_is_non_breaking(self):
        base = self._post({"type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}}})
        candidate = self._post({"type": "object", "properties": {"color": {"type": "string", "enum": ["red", "blue"]}}})
        change = _one(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("request_field_enum_widened", False))

    def test_request_field_enum_removed_altogether_is_non_breaking(self):
        base = self._post({"type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}}})
        candidate = self._post({"type": "object", "properties": {"color": {"type": "string"}}})
        change = _one(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("request_field_enum_widened", False))

    def test_request_field_type_change_is_breaking(self):
        base = self._post({"type": "object", "properties": {"age": {"type": "integer"}}})
        candidate = self._post({"type": "object", "properties": {"age": {"type": "string"}}})
        change = _one(compare_openapi(base, candidate))
        self.assertEqual(
            (change.kind, change.field, change.breaking), ("request_field_type_changed", "age", True)
        )


class TestResponseChanges(unittest.TestCase):
    def _get(self, schema):
        return _spec({"/a": {"get": {"responses": {"200": _response(schema)}}}})

    def test_removed_response_property_is_breaking(self):
        base = self._get({"type": "object", "properties": {"id": {"type": "integer"}, "name": {"type": "string"}}})
        candidate = self._get({"type": "object", "properties": {"id": {"type": "integer"}}})
        change = _one(compare_openapi(base, candidate))
        self.assertEqual(
            (change.kind, change.field, change.breaking), ("response_property_removed", "name", True)
        )

    def test_added_response_property_is_non_breaking(self):
        base = self._get({"type": "object", "properties": {"id": {"type": "integer"}}})
        candidate = self._get({"type": "object", "properties": {"id": {"type": "integer"}, "name": {"type": "string"}}})
        change = _one(compare_openapi(base, candidate))
        self.assertEqual(
            (change.kind, change.field, change.breaking), ("response_property_added_optional", "name", False)
        )

    def test_added_required_response_property_is_non_breaking(self):
        base = self._get({"type": "object", "properties": {}})
        candidate = self._get({"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]})
        change = _one(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("response_property_added_required", False))

    def test_response_property_became_optional_is_breaking(self):
        base = self._get({"type": "object", "required": ["id"], "properties": {"id": {"type": "integer"}}})
        candidate = self._get({"type": "object", "properties": {"id": {"type": "integer"}}})
        change = _one(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("response_property_made_optional", True))

    def test_response_property_became_required_is_non_breaking(self):
        base = self._get({"type": "object", "properties": {"id": {"type": "integer"}}})
        candidate = self._get({"type": "object", "required": ["id"], "properties": {"id": {"type": "integer"}}})
        change = _one(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("response_property_made_required", False))

    def test_response_enum_value_removed_is_breaking(self):
        base = self._get({"type": "object", "properties": {"state": {"type": "string", "enum": ["on", "off"]}}})
        candidate = self._get({"type": "object", "properties": {"state": {"type": "string", "enum": ["on"]}}})
        change = _one(compare_openapi(base, candidate))
        self.assertEqual(
            (change.kind, change.field, change.breaking), ("response_property_enum_narrowed", "state", True)
        )

    def test_response_enum_added_where_none_is_breaking(self):
        base = self._get({"type": "object", "properties": {"state": {"type": "string"}}})
        candidate = self._get({"type": "object", "properties": {"state": {"type": "string", "enum": ["on"]}}})
        change = _one(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("response_property_enum_narrowed", True))

    def test_response_enum_value_added_is_non_breaking(self):
        base = self._get({"type": "object", "properties": {"state": {"type": "string", "enum": ["on"]}}})
        candidate = self._get({"type": "object", "properties": {"state": {"type": "string", "enum": ["on", "off"]}}})
        change = _one(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("response_property_enum_widened", False))

    def test_response_property_type_change_is_breaking(self):
        base = self._get({"type": "object", "properties": {"id": {"type": "integer"}}})
        candidate = self._get({"type": "object", "properties": {"id": {"type": "string"}}})
        change = _one(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("response_property_type_changed", True))

    def test_removed_response_media_type_is_breaking(self):
        schema = {"type": "object"}
        base = _spec({"/a": {"get": {"responses": {"200": {"description": "ok", "content": {
            "application/json": {"schema": schema}, "application/xml": {"schema": schema}}}}}}})
        candidate = self._get(schema)
        change = _one(compare_openapi(base, candidate))
        self.assertEqual(
            (change.kind, change.status, change.name, change.breaking),
            ("response_media_type_removed", "200", "application/xml", True),
        )


class TestNestedSchemas(unittest.TestCase):
    def _response_spec(self, schema):
        return _spec({"/a": {"get": {"responses": {"200": _response(schema)}}}})

    def test_nested_object_field_removed_from_response_is_breaking(self):
        owner_before = {"type": "object", "properties": {
            "id": {"type": "integer"}, "email": {"type": "string"}}}
        owner_after = {"type": "object", "properties": {"id": {"type": "integer"}}}
        base = self._response_spec({"type": "object", "properties": {"owner": owner_before}})
        candidate = self._response_spec({"type": "object", "properties": {"owner": owner_after}})
        change = _one(compare_openapi(base, candidate))
        self.assertEqual(
            (change.kind, change.field, change.breaking), ("response_property_removed", "owner.email", True)
        )

    def test_nested_request_field_newly_required_is_breaking(self):
        def post(nested_required):
            owner = {"type": "object", "properties": {"email": {"type": "string"}}}
            if nested_required:
                owner["required"] = ["email"]
            return _spec({"/a": {"post": {"requestBody": _json_body(
                {"type": "object", "properties": {"owner": owner}}, True),
                "responses": {"200": {"description": "ok"}}}}})

        change = _one(compare_openapi(post(False), post(True)))
        self.assertEqual(
            (change.kind, change.field, change.breaking), ("request_field_made_required", "owner.email", True)
        )

    def test_array_item_field_type_change_is_breaking(self):
        def get(item_type):
            return _spec({"/a": {"get": {"responses": {"200": _response({
                "type": "array",
                "items": {"type": "object", "properties": {"id": {"type": item_type}}}})}}}})

        change = _one(compare_openapi(get("integer"), get("string")))
        self.assertEqual(
            (change.kind, change.field, change.breaking), ("response_property_type_changed", "[].id", True)
        )

    def test_nested_request_field_added_optional_is_non_breaking(self):
        def post(extra):
            owner = {"type": "object", "properties": {"email": {"type": "string"}}}
            if extra:
                owner["properties"]["nick"] = {"type": "string"}
            return _spec({"/a": {"post": {"requestBody": _json_body(
                {"type": "object", "properties": {"owner": owner}}, True),
                "responses": {"200": {"description": "ok"}}}}})

        change = _one(compare_openapi(post(False), post(True)))
        self.assertEqual(
            (change.kind, change.field, change.breaking), ("request_field_added_optional", "owner.nick", False)
        )

    def test_recursive_schema_terminates(self):
        components = {"schemas": {"Node": {"type": "object", "properties": {
            "child": {"$ref": "#/components/schemas/Node"}, "value": {"type": "integer"}}}}}
        base = _spec({"/a": {"get": {"responses": {"200": _response({"$ref": "#/components/schemas/Node"})}}}}, components)
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["value"] = {"type": "string"}
        change = _one(compare_openapi(base, candidate))
        self.assertEqual((change.kind, change.field, change.breaking), ("response_property_type_changed", "value", True))


class TestReportContract(unittest.TestCase):
    def test_changes_are_sorted_regardless_of_input_order(self):
        base = _spec({
            "/b": {"get": {}, "delete": {}},
            "/a": {"get": {}, "post": {}},
        })
        candidate = _spec({"/a": {"get": {}}, "/c": {"get": {}}})
        report = compare_openapi(base, candidate)
        self.assertEqual(
            [(c.path, c.method, c.kind) for c in report.changes],
            [
                ("/a", "post", "operation_removed"),
                ("/b", None, "path_removed"),
                ("/c", None, "path_added"),
            ],
        )
        reversed_base = _spec(dict(reversed(list(base["paths"].items()))))
        self.assertEqual(report.changes, compare_openapi(reversed_base, candidate).changes)

    def test_gate_is_false_when_only_non_breaking_changes(self):
        base = _spec({"/a": {"get": {}}})
        candidate = _spec({"/a": {"get": {}, "put": {}}, "/b": {"get": {}}})
        report = compare_openapi(base, candidate)
        self.assertEqual(len(report.changes), 2)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(report.breaking_changes, ())

    def test_gate_is_true_when_any_breaking_change(self):
        base = _spec({"/a": {"get": {}}, "/b": {"get": {}}})
        candidate = _spec({"/a": {"get": {}}, "/c": {"get": {}}})
        report = compare_openapi(base, candidate)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual([c.kind for c in report.breaking_changes], ["path_removed"])

    def test_accepts_json_text(self):
        base = json.dumps(_spec({"/a": {"get": {}, "delete": {}}}))
        candidate = json.dumps(_spec({"/a": {"get": {}}}))
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report, breaking=True), ["operation_removed"])

    def test_to_dict_is_json_serialisable(self):
        base = _spec({"/a": {"get": {}, "delete": {}}})
        candidate = _spec({"/a": {"get": {}}})
        data = compare_openapi(base, candidate).to_dict()
        self.assertTrue(data["has_breaking_changes"])
        self.assertEqual(json.loads(json.dumps(data)), data)
        self.assertIsInstance(data["changes"][0], dict)

    def test_every_reported_kind_is_catalogued(self):
        base = _spec({"/a": {"get": {"parameters": [{"name": "q", "in": "query"}]}}, "/b": {"get": {}}})
        candidate = _spec({"/a": {"post": {"parameters": [{"name": "q", "in": "query", "required": True}]}}, "/c": {"get": {}}})
        for change in compare_openapi(base, candidate).changes:
            self.assertIn(change.kind, CHANGE_KINDS)
            self.assertIs(change.breaking, CHANGE_KINDS[change.kind])
            self.assertIsInstance(change, ChangeRecord)

    def test_invalid_json_text_raises(self):
        with self.assertRaises(ValueError):
            compare_openapi("{not json", _spec({}))

    def test_non_object_document_raises(self):
        with self.assertRaises(TypeError):
            compare_openapi([], _spec({}))

    def test_external_ref_raises(self):
        base = _spec({"/a": {"get": {"responses": {"200": _response({"$ref": "other.yaml#/X"})}}}})
        with self.assertRaises(ValueError):
            compare_openapi(base, copy.deepcopy(base))

    def test_unresolved_ref_raises(self):
        base = _spec({"/a": {"get": {"parameters": [{"$ref": "#/components/parameters/Missing"}]}}})
        with self.assertRaises(ValueError):
            compare_openapi(base, copy.deepcopy(base))


if __name__ == "__main__":
    unittest.main()
