import unittest

from repo_ready.openapi_diff_d25o6b_062 import (
    BREAKING_KINDS,
    CHANGE_KINDS,
    compare_openapi,
)


def _doc(paths=None, schemas=None, **extra):
    doc = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths or {}}
    if schemas is not None:
        doc["components"] = {"schemas": schemas}
    doc.update(extra)
    return doc


def _op(method="get", parameters=None, body=None, responses=None):
    operation = {"responses": responses if responses is not None else {"200": {"description": "ok"}}}
    if parameters is not None:
        operation["parameters"] = parameters
    if body is not None:
        operation["requestBody"] = body
    return {method: operation}


def _json_body(schema, required=None):
    body = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        body["required"] = required
    return body


def _json_response(schema):
    return {"200": {"description": "ok", "content": {"application/json": {"schema": schema}}}}


def _kinds(base, candidate):
    return [change.kind for change in compare_openapi(base, candidate).changes]


def _single(base, candidate, kind):
    result = compare_openapi(base, candidate)
    matches = [change for change in result.changes if change.kind == kind]
    assert len(matches) == 1, [c.kind for c in result.changes]
    return matches[0], result


class TestEndpoints(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        base = _doc({"/a": _op()})
        change, result = _single(base, _doc({}), "endpoint_removed")
        self.assertTrue(change.breaking)
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(change.path, "/a")

    def test_added_path_is_not_breaking(self):
        change, result = _single(_doc({}), _doc({"/a": _op()}), "endpoint_added")
        self.assertFalse(change.breaking)
        self.assertFalse(result.has_breaking_changes)

    def test_removed_method_is_breaking(self):
        base = _doc({"/a": {**_op("get"), **_op("post")}})
        change, result = _single(base, _doc({"/a": _op("get")}), "method_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.method, "post")
        self.assertTrue(result.has_breaking_changes)

    def test_added_method_is_not_breaking(self):
        base = _doc({"/a": _op("get")})
        change, result = _single(base, _doc({"/a": {**_op("get"), **_op("post")}}), "method_added")
        self.assertFalse(change.breaking)
        self.assertEqual(change.method, "post")
        self.assertFalse(result.has_breaking_changes)


class TestParameters(unittest.TestCase):
    def test_newly_required_param_added_is_breaking(self):
        base = _doc({"/a": _op(parameters=[])})
        cand = _doc({"/a": _op(parameters=[{"name": "q", "in": "query", "required": True,
                                            "schema": {"type": "string"}}])})
        change, result = _single(base, cand, "parameter_added_required")
        self.assertTrue(change.breaking)
        self.assertEqual((change.location, change.name), ("query", "q"))
        self.assertTrue(result.has_breaking_changes)

    def test_new_path_param_is_required_by_default(self):
        base = _doc({"/a/{id}": _op(parameters=[])})
        cand = _doc({"/a/{id}": _op(parameters=[{"name": "id", "in": "path",
                                                 "schema": {"type": "string"}}])})
        _single(base, cand, "parameter_added_required")

    def test_optional_param_added_is_not_breaking(self):
        base = _doc({"/a": _op(parameters=[])})
        cand = _doc({"/a": _op(parameters=[{"name": "q", "in": "query", "schema": {"type": "string"}}])})
        change, result = _single(base, cand, "parameter_added_optional")
        self.assertFalse(change.breaking)
        self.assertFalse(result.has_breaking_changes)

    def test_optional_param_became_required_is_breaking(self):
        base = _doc({"/a": _op(parameters=[{"name": "q", "in": "query", "schema": {"type": "string"}}])})
        cand = _doc({"/a": _op(parameters=[{"name": "q", "in": "query", "required": True,
                                            "schema": {"type": "string"}}])})
        change, _ = _single(base, cand, "parameter_became_required")
        self.assertTrue(change.breaking)

    def test_required_param_became_optional_is_not_breaking(self):
        base = _doc({"/a": _op(parameters=[{"name": "q", "in": "query", "required": True,
                                            "schema": {"type": "string"}}])})
        cand = _doc({"/a": _op(parameters=[{"name": "q", "in": "query",
                                            "schema": {"type": "string"}}])})
        change, result = _single(base, cand, "parameter_became_optional")
        self.assertFalse(change.breaking)
        self.assertFalse(result.has_breaking_changes)

    def test_removed_param_is_not_breaking(self):
        base = _doc({"/a": _op(parameters=[{"name": "q", "in": "query", "schema": {"type": "string"}}])})
        change, result = _single(base, _doc({"/a": _op(parameters=[])}), "parameter_removed")
        self.assertFalse(change.breaking)
        self.assertFalse(result.has_breaking_changes)

    def test_param_type_change_is_breaking(self):
        base = _doc({"/a": _op(parameters=[{"name": "n", "in": "query", "schema": {"type": "integer"}}])})
        cand = _doc({"/a": _op(parameters=[{"name": "n", "in": "query", "schema": {"type": "string"}}])})
        change, _ = _single(base, cand, "parameter_type_changed")
        self.assertTrue(change.breaking)

    def test_param_enum_narrowed_is_breaking(self):
        base = _doc({"/a": _op(parameters=[{"name": "s", "in": "query",
                                            "schema": {"type": "string", "enum": ["a", "b"]}}])})
        cand = _doc({"/a": _op(parameters=[{"name": "s", "in": "query",
                                            "schema": {"type": "string", "enum": ["a"]}}])})
        change, _ = _single(base, cand, "parameter_enum_narrowed")
        self.assertTrue(change.breaking)

    def test_param_enum_introduced_is_breaking(self):
        base = _doc({"/a": _op(parameters=[{"name": "s", "in": "query", "schema": {"type": "string"}}])})
        cand = _doc({"/a": _op(parameters=[{"name": "s", "in": "query",
                                            "schema": {"type": "string", "enum": ["a"]}}])})
        change, _ = _single(base, cand, "parameter_enum_narrowed")
        self.assertTrue(change.breaking)

    def test_param_enum_widened_is_not_breaking(self):
        base = _doc({"/a": _op(parameters=[{"name": "s", "in": "query",
                                            "schema": {"type": "string", "enum": ["a"]}}])})
        cand = _doc({"/a": _op(parameters=[{"name": "s", "in": "query",
                                            "schema": {"type": "string", "enum": ["a", "b"]}}])})
        change, result = _single(base, cand, "parameter_enum_widened")
        self.assertFalse(change.breaking)
        self.assertFalse(result.has_breaking_changes)

    def test_path_level_params_are_inherited_and_compared(self):
        base = _doc({"/a": {"parameters": [{"name": "k", "in": "header", "schema": {"type": "string"}}],
                            **_op()}})
        cand = _doc({"/a": {"parameters": [{"name": "k", "in": "header", "required": True,
                                            "schema": {"type": "string"}}], **_op()}})
        _single(base, cand, "parameter_became_required")


class TestRequestBody(unittest.TestCase):
    def test_request_body_added_required_is_breaking(self):
        base = _doc({"/a": _op("post")})
        cand = _doc({"/a": _op("post", body=_json_body({"type": "object"}, required=True))})
        change, _ = _single(base, cand, "request_body_became_required")
        self.assertTrue(change.breaking)

    def test_request_body_became_required_is_breaking(self):
        base = _doc({"/a": _op("post", body=_json_body({"type": "object"}, required=False))})
        cand = _doc({"/a": _op("post", body=_json_body({"type": "object"}, required=True))})
        _single(base, cand, "request_body_became_required")

    def test_request_body_added_optional_is_not_breaking(self):
        base = _doc({"/a": _op("post")})
        cand = _doc({"/a": _op("post", body=_json_body({"type": "object"}))})
        change, result = _single(base, cand, "request_body_added")
        self.assertFalse(change.breaking)
        self.assertFalse(result.has_breaking_changes)

    def test_request_body_removed_is_not_breaking(self):
        base = _doc({"/a": _op("post", body=_json_body({"type": "object"}))})
        cand = _doc({"/a": _op("post")})
        change, result = _single(base, cand, "request_body_removed")
        self.assertFalse(change.breaking)
        self.assertFalse(result.has_breaking_changes)

    def test_request_body_became_optional_is_not_breaking(self):
        base = _doc({"/a": _op("post", body=_json_body({"type": "object"}, required=True))})
        cand = _doc({"/a": _op("post", body=_json_body({"type": "object"}, required=False))})
        change, result = _single(base, cand, "request_body_became_optional")
        self.assertFalse(change.breaking)
        self.assertFalse(result.has_breaking_changes)


class TestRequestFields(unittest.TestCase):
    def _post(self, schema):
        return _doc({"/a": _op("post", body=_json_body(schema))})

    def test_newly_required_request_field_added_is_breaking(self):
        base = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = self._post({"type": "object", "properties": {"name": {"type": "string"},
                                                            "email": {"type": "string"}},
                           "required": ["email"]})
        change, result = _single(base, cand, "request_field_added_required")
        self.assertTrue(change.breaking)
        self.assertEqual(change.name, "email")
        self.assertTrue(result.has_breaking_changes)

    def test_existing_field_became_required_is_breaking(self):
        base = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = self._post({"type": "object", "properties": {"name": {"type": "string"}},
                           "required": ["name"]})
        change, _ = _single(base, cand, "request_field_became_required")
        self.assertTrue(change.breaking)

    def test_optional_request_field_added_is_not_breaking(self):
        base = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = self._post({"type": "object", "properties": {"name": {"type": "string"},
                                                            "nick": {"type": "string"}}})
        change, result = _single(base, cand, "request_field_added_optional")
        self.assertFalse(change.breaking)
        self.assertEqual(change.name, "nick")
        self.assertFalse(result.has_breaking_changes)

    def test_request_field_became_optional_is_not_breaking(self):
        base = self._post({"type": "object", "properties": {"name": {"type": "string"}},
                           "required": ["name"]})
        cand = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        change, result = _single(base, cand, "request_field_became_optional")
        self.assertFalse(change.breaking)
        self.assertFalse(result.has_breaking_changes)

    def test_removed_request_field_is_not_breaking(self):
        base = self._post({"type": "object", "properties": {"name": {"type": "string"},
                                                            "nick": {"type": "string"}}})
        cand = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        change, result = _single(base, cand, "request_field_removed")
        self.assertFalse(change.breaking)
        self.assertFalse(result.has_breaking_changes)

    def test_request_field_type_changed_is_breaking(self):
        base = self._post({"type": "object", "properties": {"age": {"type": "integer"}}})
        cand = self._post({"type": "object", "properties": {"age": {"type": "string"}}})
        change, _ = _single(base, cand, "request_field_type_changed")
        self.assertTrue(change.breaking)

    def test_request_field_enum_narrowed_is_breaking(self):
        base = self._post({"type": "object", "properties": {"c": {"type": "string",
                                                                  "enum": ["r", "g", "b"]}}})
        cand = self._post({"type": "object", "properties": {"c": {"type": "string",
                                                                  "enum": ["r", "g"]}}})
        change, _ = _single(base, cand, "request_field_enum_narrowed")
        self.assertTrue(change.breaking)

    def test_request_field_enum_introduced_is_breaking(self):
        base = self._post({"type": "object", "properties": {"c": {"type": "string"}}})
        cand = self._post({"type": "object", "properties": {"c": {"type": "string",
                                                                  "enum": ["r"]}}})
        change, _ = _single(base, cand, "request_field_enum_narrowed")
        self.assertTrue(change.breaking)

    def test_request_field_enum_widened_is_not_breaking(self):
        base = self._post({"type": "object", "properties": {"c": {"type": "string", "enum": ["r"]}}})
        cand = self._post({"type": "object", "properties": {"c": {"type": "string",
                                                                  "enum": ["r", "g"]}}})
        change, result = _single(base, cand, "request_field_enum_widened")
        self.assertFalse(change.breaking)
        self.assertFalse(result.has_breaking_changes)

    def test_request_field_enum_removed_is_not_breaking(self):
        base = self._post({"type": "object", "properties": {"c": {"type": "string", "enum": ["r"]}}})
        cand = self._post({"type": "object", "properties": {"c": {"type": "string"}}})
        change, result = _single(base, cand, "request_field_enum_widened")
        self.assertFalse(change.breaking)
        self.assertFalse(result.has_breaking_changes)


class TestResponses(unittest.TestCase):
    def test_removed_status_code_is_breaking(self):
        base = _doc({"/a": _op(responses={"200": {"description": "ok"},
                                          "404": {"description": "missing"}})})
        cand = _doc({"/a": _op(responses={"200": {"description": "ok"}})})
        change, result = _single(base, cand, "response_status_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.name, "404")
        self.assertTrue(result.has_breaking_changes)

    def test_added_status_code_is_not_breaking(self):
        base = _doc({"/a": _op(responses={"200": {"description": "ok"}})})
        cand = _doc({"/a": _op(responses={"200": {"description": "ok"},
                                          "404": {"description": "missing"}})})
        change, result = _single(base, cand, "response_status_added")
        self.assertFalse(change.breaking)
        self.assertFalse(result.has_breaking_changes)

    def test_removed_response_property_is_breaking(self):
        base = _doc({"/a": _op(responses=_json_response({"type": "object", "properties": {
            "id": {"type": "string"}, "name": {"type": "string"}}}))})
        cand = _doc({"/a": _op(responses=_json_response({"type": "object", "properties": {
            "id": {"type": "string"}}}))})
        change, result = _single(base, cand, "response_field_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.name, "name")
        self.assertTrue(result.has_breaking_changes)

    def test_added_response_property_is_not_breaking(self):
        base = _doc({"/a": _op(responses=_json_response({"type": "object", "properties": {
            "id": {"type": "string"}}}))})
        cand = _doc({"/a": _op(responses=_json_response({"type": "object", "properties": {
            "id": {"type": "string"}, "created": {"type": "string"}}}))})
        change, result = _single(base, cand, "response_field_added")
        self.assertFalse(change.breaking)
        self.assertFalse(result.has_breaking_changes)

    def test_response_property_type_changed_is_breaking(self):
        base = _doc({"/a": _op(responses=_json_response({"type": "object", "properties": {
            "n": {"type": "integer"}}}))})
        cand = _doc({"/a": _op(responses=_json_response({"type": "object", "properties": {
            "n": {"type": "string"}}}))})
        change, _ = _single(base, cand, "response_field_type_changed")
        self.assertTrue(change.breaking)

    def test_response_enum_narrowed_is_breaking(self):
        base = _doc({"/a": _op(responses=_json_response({"type": "object", "properties": {
            "s": {"type": "string", "enum": ["a", "b"]}}}))})
        cand = _doc({"/a": _op(responses=_json_response({"type": "object", "properties": {
            "s": {"type": "string", "enum": ["a"]}}}))})
        change, _ = _single(base, cand, "response_field_enum_narrowed")
        self.assertTrue(change.breaking)

    def test_response_enum_introduced_is_breaking(self):
        base = _doc({"/a": _op(responses=_json_response({"type": "object", "properties": {
            "s": {"type": "string"}}}))})
        cand = _doc({"/a": _op(responses=_json_response({"type": "object", "properties": {
            "s": {"type": "string", "enum": ["a"]}}}))})
        change, _ = _single(base, cand, "response_field_enum_narrowed")
        self.assertTrue(change.breaking)

    def test_response_enum_widened_is_not_breaking(self):
        base = _doc({"/a": _op(responses=_json_response({"type": "object", "properties": {
            "s": {"type": "string", "enum": ["a"]}}}))})
        cand = _doc({"/a": _op(responses=_json_response({"type": "object", "properties": {
            "s": {"type": "string", "enum": ["a", "b"]}}}))})
        change, result = _single(base, cand, "response_field_enum_widened")
        self.assertFalse(change.breaking)
        self.assertFalse(result.has_breaking_changes)


class TestNestedSchemas(unittest.TestCase):
    def test_nested_object_field_required_is_breaking_with_dotted_name(self):
        base = _doc({"/a": _op("post", body=_json_body({"type": "object", "properties": {
            "address": {"type": "object", "properties": {"zip": {"type": "string"}}}}}))})
        cand = _doc({"/a": _op("post", body=_json_body({"type": "object", "properties": {
            "address": {"type": "object", "properties": {"zip": {"type": "string"}},
                        "required": ["zip"]}}}))})
        change, result = _single(base, cand, "request_field_became_required")
        self.assertEqual(change.name, "address.zip")
        self.assertTrue(result.has_breaking_changes)

    def test_nested_removed_response_property_through_ref(self):
        schemas = {"Address": {"type": "object", "properties": {
            "zip": {"type": "string"}, "city": {"type": "string"}}}}
        base = _doc({"/a": _op(responses=_json_response({"type": "object", "properties": {
            "address": {"$ref": "#/components/schemas/Address"}}}))}, schemas=schemas)
        cand_schemas = {"Address": {"type": "object", "properties": {"zip": {"type": "string"}}}}
        cand = _doc({"/a": _op(responses=_json_response({"type": "object", "properties": {
            "address": {"$ref": "#/components/schemas/Address"}}}))}, schemas=cand_schemas)
        change, _ = _single(base, cand, "response_field_removed")
        self.assertEqual(change.name, "address.city")
        self.assertTrue(change.breaking)

    def test_array_items_field_diff_uses_brackets(self):
        base = _doc({"/a": _op("post", body=_json_body({"type": "array", "items": {
            "type": "object", "properties": {"id": {"type": "integer"}}}}))})
        cand = _doc({"/a": _op("post", body=_json_body({"type": "array", "items": {
            "type": "object", "properties": {"id": {"type": "string"}}}}))})
        change, _ = _single(base, cand, "request_field_type_changed")
        self.assertEqual(change.name, "[].id")

    def test_additive_optional_nested_field_is_not_breaking(self):
        base = _doc({"/a": _op("post", body=_json_body({"type": "object", "properties": {
            "address": {"type": "object", "properties": {"zip": {"type": "string"}}}}}))})
        cand = _doc({"/a": _op("post", body=_json_body({"type": "object", "properties": {
            "address": {"type": "object", "properties": {"zip": {"type": "string"},
                                                         "geo": {"type": "string"}}}}}))})
        change, result = _single(base, cand, "request_field_added_optional")
        self.assertEqual(change.name, "address.geo")
        self.assertFalse(result.has_breaking_changes)

    def test_self_referencing_schema_terminates(self):
        schemas = {"Node": {"type": "object", "properties": {
            "next": {"$ref": "#/components/schemas/Node"}, "v": {"type": "string"}}}}
        base = _doc({"/a": _op("post", body=_json_body({"$ref": "#/components/schemas/Node"}))},
                    schemas=schemas)
        cand = _doc({"/a": _op("post", body=_json_body({"$ref": "#/components/schemas/Node"}))},
                    schemas=schemas)
        self.assertEqual(compare_openapi(base, cand).changes, ())


class TestGateAndOrdering(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        doc = _doc({"/a": _op("get", parameters=[])})
        result = compare_openapi(doc, doc)
        self.assertEqual(result.changes, ())
        self.assertIs(result.has_breaking_changes, False)

    def test_non_breaking_only_gate_is_false(self):
        result = compare_openapi(_doc({}), _doc({"/a": _op()}))
        self.assertIs(result.has_breaking_changes, False)
        self.assertEqual(result.breaking_changes, ())

    def test_changes_are_sorted_and_deterministic(self):
        base = _doc({"/b": _op("get"), "/a": {**_op("get"), **_op("delete")}})
        cand = _doc({"/c": _op("get"), "/a": _op("get")})
        first = compare_openapi(base, cand)
        second = compare_openapi(dict(reversed(list(base.items()))), cand)
        self.assertEqual(first, second)
        self.assertEqual([c.path for c in first.changes], ["/a", "/b", "/c"])
        self.assertTrue(all(isinstance(c.breaking, bool) for c in first.changes))

    def test_every_kind_has_a_documented_classification(self):
        self.assertEqual(list(CHANGE_KINDS), sorted(CHANGE_KINDS))
        self.assertTrue(BREAKING_KINDS <= set(CHANGE_KINDS))
        self.assertIn("endpoint_removed", BREAKING_KINDS)
        self.assertNotIn("endpoint_added", BREAKING_KINDS)

    def test_rejects_non_mapping_documents(self):
        with self.assertRaises(TypeError):
            compare_openapi("{}", {})


if __name__ == "__main__":
    unittest.main()
