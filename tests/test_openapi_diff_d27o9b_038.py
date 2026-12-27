import copy
import unittest

from repo_ready.openapi_diff_d27o9b_038 import BREAKING_KINDS, CHANGE_KINDS, diff_openapi


def _doc(paths=None, components=None):
    doc = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths or {}}
    if components is not None:
        doc["components"] = components
    return doc


def _op(**extra):
    return {"responses": {"200": {"description": "ok"}}, **extra}


def _body(schema, required=None):
    body = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        body["required"] = required
    return body


def _resp(schema):
    return {"description": "ok", "content": {"application/json": {"schema": schema}}}


def _kinds(result):
    return [(c.kind, c.breaking) for c in result.changes]


class _Base(unittest.TestCase):
    def assertSingle(self, base, cand, kind, breaking):
        result = diff_openapi(base, cand)
        self.assertEqual(_kinds(result), [(kind, breaking)])
        self.assertIs(result.has_breaking_changes, breaking)
        return result


class TestPathsAndOperations(_Base):
    def test_removed_path_is_breaking(self):
        base = _doc({"/a": {"get": _op()}, "/b": {"get": _op()}})
        cand = _doc({"/a": {"get": _op()}})
        r = self.assertSingle(base, cand, "path_removed", True)
        self.assertEqual(r.changes[0].path, "/b")

    def test_removed_method_is_breaking(self):
        base = _doc({"/a": {"get": _op(), "delete": _op()}})
        cand = _doc({"/a": {"get": _op()}})
        r = self.assertSingle(base, cand, "operation_removed", True)
        self.assertEqual(r.changes[0].method, "delete")

    def test_added_path_is_non_breaking(self):
        base = _doc({"/a": {"get": _op()}})
        cand = _doc({"/a": {"get": _op()}, "/b": {"get": _op()}})
        self.assertSingle(base, cand, "path_added", False)

    def test_added_method_is_non_breaking(self):
        base = _doc({"/a": {"get": _op()}})
        cand = _doc({"/a": {"get": _op(), "post": _op()}})
        self.assertSingle(base, cand, "operation_added", False)

    def test_added_status_code_is_non_breaking(self):
        base = _doc({"/a": {"get": _op()}})
        cand = copy.deepcopy(base)
        cand["paths"]["/a"]["get"]["responses"]["404"] = {"description": "nf"}
        self.assertSingle(base, cand, "response_added", False)

    def test_removed_status_code_is_breaking(self):
        base = _doc({"/a": {"get": _op()}})
        base["paths"]["/a"]["get"]["responses"]["404"] = {"description": "nf"}
        cand = _doc({"/a": {"get": _op()}})
        self.assertSingle(base, cand, "response_removed", True)

    def test_identical_documents_have_no_changes(self):
        base = _doc({"/a": {"get": _op(parameters=[{"name": "q", "in": "query"}])}})
        result = diff_openapi(base, copy.deepcopy(base))
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)


class TestParameters(_Base):
    def _with_param(self, **param):
        return _doc({"/users": {"get": _op(parameters=[dict(param)])}})

    def test_newly_required_param_is_breaking(self):
        base = _doc({"/users": {"get": _op(parameters=[{"name": "limit", "in": "query"}])}})
        cand = _doc({"/users": {"get": _op(parameters=[{"name": "limit", "in": "query", "required": True}])}})
        self.assertSingle(base, cand, "parameter_became_required", True)

    def test_added_required_param_is_breaking(self):
        base = _doc({"/users": {"get": _op()}})
        cand = self._with_param(name="key", **{"in": "header"}, required=True)
        self.assertSingle(base, cand, "parameter_added_required", True)

    def test_added_optional_param_is_non_breaking(self):
        base = _doc({"/users": {"get": _op()}})
        cand = self._with_param(name="key", **{"in": "header"})
        self.assertSingle(base, cand, "parameter_added", False)

    def test_removed_param_is_breaking(self):
        base = self._with_param(name="key", **{"in": "header"})
        cand = _doc({"/users": {"get": _op()}})
        self.assertSingle(base, cand, "parameter_removed", True)

    def test_param_became_optional_is_non_breaking(self):
        base = _doc({"/u": {"get": _op(parameters=[{"name": "q", "in": "query", "required": True}])}})
        cand = _doc({"/u": {"get": _op(parameters=[{"name": "q", "in": "query", "required": False}])}})
        self.assertSingle(base, cand, "parameter_became_optional", False)

    def test_path_level_parameters_are_merged(self):
        base = _doc({"/u/{id}": {"parameters": [{"name": "id", "in": "path"}], "get": _op()}})
        cand = copy.deepcopy(base)
        cand["paths"]["/u/{id}"]["parameters"][0]["schema"] = {"type": "integer"}
        self.assertSingle(base, cand, "type_changed", True)

    def test_enum_added_to_param_with_none_is_breaking(self):
        base = _doc({"/u": {"get": _op(parameters=[{"name": "s", "in": "query", "schema": {"type": "string"}}])}})
        cand = copy.deepcopy(base)
        cand["paths"]["/u"]["get"]["parameters"][0]["schema"]["enum"] = ["a", "b"]
        self.assertSingle(base, cand, "enum_added", True)

    def test_param_enum_value_removed_is_breaking(self):
        base = _doc({"/u": {"get": _op(parameters=[{"name": "s", "in": "query", "schema": {"enum": ["a", "b"]}}])}})
        cand = copy.deepcopy(base)
        cand["paths"]["/u"]["get"]["parameters"][0]["schema"]["enum"] = ["a"]
        self.assertSingle(base, cand, "enum_value_removed", True)


class TestRequestEnums(_Base):
    def _doc_with_enum(self, enum):
        schema = {"type": "string"}
        if enum is not None:
            schema["enum"] = enum
        return _doc({"/o": {"post": _op(requestBody=_body({"type": "object", "properties": {"state": schema}}))}})

    def test_request_enum_gained_value_is_non_breaking(self):
        base = self._doc_with_enum(["open", "closed"])
        cand = self._doc_with_enum(["open", "closed", "pending"])
        self.assertSingle(base, cand, "enum_value_added", False)

    def test_request_enum_removed_altogether_is_non_breaking(self):
        base = self._doc_with_enum(["open", "closed"])
        cand = self._doc_with_enum(None)
        self.assertSingle(base, cand, "enum_removed", False)

    def test_request_enum_value_removed_is_breaking(self):
        base = self._doc_with_enum(["open", "closed"])
        cand = self._doc_with_enum(["open"])
        self.assertSingle(base, cand, "enum_value_removed", True)

    def test_enum_added_to_request_field_with_none_is_breaking(self):
        base = self._doc_with_enum(None)
        cand = self._doc_with_enum(["open"])
        self.assertSingle(base, cand, "enum_added", True)


class TestResponseEnums(_Base):
    def _doc_with_enum(self, enum):
        schema = {"type": "string"}
        if enum is not None:
            schema["enum"] = enum
        return _doc({"/o": {"get": {"responses": {"200": _resp({"type": "object", "properties": {"s": schema}})}}}})

    def test_narrowed_response_enum_is_breaking(self):
        base = self._doc_with_enum(["open", "closed"])
        cand = self._doc_with_enum(["open"])
        self.assertSingle(base, cand, "enum_value_removed", True)

    def test_response_enum_introduced_is_breaking(self):
        base = self._doc_with_enum(None)
        cand = self._doc_with_enum(["open"])
        self.assertSingle(base, cand, "enum_added", True)

    def test_response_enum_widened_is_non_breaking(self):
        base = self._doc_with_enum(["open"])
        cand = self._doc_with_enum(["open", "closed"])
        self.assertSingle(base, cand, "enum_value_added", False)


class TestRequestBody(_Base):
    def test_request_body_became_required_is_breaking(self):
        base = _doc({"/o": {"post": _op(requestBody=_body({"type": "object"}, required=False))}})
        cand = _doc({"/o": {"post": _op(requestBody=_body({"type": "object"}, required=True))}})
        self.assertSingle(base, cand, "request_body_became_required", True)

    def test_request_body_became_optional_is_non_breaking(self):
        base = _doc({"/o": {"post": _op(requestBody=_body({"type": "object"}, required=True))}})
        cand = _doc({"/o": {"post": _op(requestBody=_body({"type": "object"}, required=False))}})
        self.assertSingle(base, cand, "request_body_became_optional", False)

    def test_added_required_request_body_is_breaking(self):
        base = _doc({"/o": {"post": _op()}})
        cand = _doc({"/o": {"post": _op(requestBody=_body({"type": "object"}, required=True))}})
        self.assertSingle(base, cand, "request_body_added_required", True)

    def test_added_optional_request_body_is_non_breaking(self):
        base = _doc({"/o": {"post": _op()}})
        cand = _doc({"/o": {"post": _op(requestBody=_body({"type": "object"}))}})
        self.assertSingle(base, cand, "request_body_added", False)

    def test_removed_request_body_is_breaking(self):
        base = _doc({"/o": {"post": _op(requestBody=_body({"type": "object"}))}})
        cand = _doc({"/o": {"post": _op()}})
        self.assertSingle(base, cand, "request_body_removed", True)

    def test_removed_request_media_type_is_breaking(self):
        base = _doc({"/o": {"post": _op(requestBody={"content": {
            "application/json": {"schema": {"type": "object"}},
            "application/xml": {"schema": {"type": "object"}},
        }})}})
        cand = _doc({"/o": {"post": _op(requestBody=_body({"type": "object"}))}})
        self.assertSingle(base, cand, "request_media_type_removed", True)

    def test_added_request_media_type_is_non_breaking(self):
        base = _doc({"/o": {"post": _op(requestBody=_body({"type": "object"}))}})
        cand = _doc({"/o": {"post": _op(requestBody={"content": {
            "application/json": {"schema": {"type": "object"}},
            "application/xml": {"schema": {"type": "object"}},
        }})}})
        self.assertSingle(base, cand, "request_media_type_added", False)


class TestSchemas(_Base):
    def _post(self, schema):
        return _doc({"/o": {"post": _op(requestBody=_body(schema))}})

    def _get(self, schema):
        return _doc({"/o": {"get": {"responses": {"200": _resp(schema)}}}})

    def test_newly_required_request_field_is_breaking(self):
        base = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = self._post({"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]})
        self.assertSingle(base, cand, "request_field_became_required", True)

    def test_added_required_request_field_is_breaking(self):
        base = self._post({"type": "object", "properties": {}})
        cand = self._post({"type": "object", "properties": {"n": {"type": "string"}}, "required": ["n"]})
        self.assertSingle(base, cand, "request_field_added_required", True)

    def test_additive_optional_request_field_is_non_breaking(self):
        base = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = self._post({"type": "object", "properties": {"name": {"type": "string"},
                                                              "nickname": {"type": "string"}}})
        self.assertSingle(base, cand, "request_field_added", False)

    def test_request_field_became_optional_is_non_breaking(self):
        base = self._post({"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]})
        cand = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        self.assertSingle(base, cand, "request_field_became_optional", False)

    def test_removed_request_field_is_breaking(self):
        base = self._post({"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}}})
        cand = self._post({"type": "object", "properties": {"a": {"type": "string"}}})
        self.assertSingle(base, cand, "request_field_removed", True)

    def test_removed_response_property_is_breaking(self):
        base = self._get({"type": "object", "properties": {"id": {"type": "integer"}, "email": {"type": "string"}}})
        cand = self._get({"type": "object", "properties": {"id": {"type": "integer"}}})
        self.assertSingle(base, cand, "response_property_removed", True)

    def test_added_response_property_is_non_breaking(self):
        base = self._get({"type": "object", "properties": {"id": {"type": "integer"}}})
        cand = self._get({"type": "object", "properties": {"id": {"type": "integer"}, "email": {"type": "string"}}})
        self.assertSingle(base, cand, "response_property_added", False)

    def test_type_change_is_breaking(self):
        base = self._get({"type": "object", "properties": {"id": {"type": "integer"}}})
        cand = self._get({"type": "object", "properties": {"id": {"type": "string"}}})
        self.assertSingle(base, cand, "type_changed", True)

    def test_nested_object_property_removal_is_breaking_with_location(self):
        def schema(address_props):
            return {"type": "object", "properties": {"address": {"type": "object", "properties": address_props}}}

        base = self._get(schema({"zip": {"type": "string"}, "city": {"type": "string"}}))
        cand = self._get(schema({"zip": {"type": "string"}}))
        r = self.assertSingle(base, cand, "response_property_removed", True)
        self.assertEqual(r.changes[0].location, "GET /o response 200 application/json.address.city")

    def test_nested_request_required_change_in_array_items(self):
        def schema(required):
            item = {"type": "object", "properties": {"sku": {"type": "string"}}}
            if required:
                item["required"] = ["sku"]
            return {"type": "object", "properties": {"lines": {"type": "array", "items": item}}}

        base = self._post(schema(False))
        cand = self._post(schema(True))
        r = self.assertSingle(base, cand, "request_field_became_required", True)
        self.assertEqual(r.changes[0].location, "POST /o requestBody application/json.lines[].sku")

    def test_local_ref_is_resolved(self):
        components = {"schemas": {"Pet": {"type": "object", "properties": {"id": {"type": "integer"}}}}}
        base = _doc({"/p": {"get": {"responses": {"200": _resp({"$ref": "#/components/schemas/Pet"})}}}}, components)
        cand_components = {"schemas": {"Pet": {"type": "object", "properties": {}}}}
        cand = _doc({"/p": {"get": {"responses": {"200": _resp({"$ref": "#/components/schemas/Pet"})}}}}, cand_components)
        self.assertSingle(base, cand, "response_property_removed", True)

    def test_recursive_schema_terminates_and_reports_nested_addition(self):
        node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        base = _doc({"/n": {"get": {"responses": {"200": _resp({"$ref": "#/components/schemas/Node"})}}}},
                    {"schemas": {"Node": copy.deepcopy(node)}})
        cand_node = copy.deepcopy(node)
        cand_node["properties"]["name"] = {"type": "string"}
        cand = _doc({"/n": {"get": {"responses": {"200": _resp({"$ref": "#/components/schemas/Node"})}}}},
                    {"schemas": {"Node": cand_node}})
        r = self.assertSingle(base, cand, "response_property_added", False)
        self.assertEqual(r.changes[0].location, "GET /n response 200 application/json.name")


class TestResultContract(_Base):
    def test_changes_are_sorted_and_deterministic(self):
        base = _doc({
            "/b": {"get": _op(), "delete": _op()},
            "/a": {"get": _op()},
        })
        cand = _doc({"/c": {"get": _op()}})
        first = diff_openapi(base, cand)
        second = diff_openapi(copy.deepcopy(base), copy.deepcopy(cand))
        self.assertEqual(first, second)
        keys = [c.sort_key() for c in first.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual([c.kind for c in first.changes], ["path_removed", "path_removed", "path_added"])

    def test_gate_is_false_when_only_non_breaking(self):
        base = _doc({"/a": {"get": _op()}})
        cand = _doc({"/a": {"get": _op()}, "/b": {"get": _op()}})
        result = diff_openapi(base, cand)
        self.assertIs(result.has_breaking_changes, False)
        self.assertEqual(result.breaking_changes, ())

    def test_gate_is_true_with_mixed_changes(self):
        base = _doc({"/a": {"get": _op()}, "/b": {"get": _op()}})
        cand = _doc({"/a": {"get": _op()}, "/c": {"get": _op()}})
        result = diff_openapi(base, cand)
        self.assertIs(result.has_breaking_changes, True)
        self.assertEqual([c.kind for c in result.breaking_changes], ["path_removed"])

    def test_invalid_input_raises(self):
        with self.assertRaises(TypeError):
            diff_openapi([], _doc())

    def test_kind_table_is_consistent(self):
        self.assertEqual(BREAKING_KINDS, {k for k, v in CHANGE_KINDS.items() if v})
        self.assertIn("enum_value_removed", BREAKING_KINDS)
        self.assertNotIn("path_added", BREAKING_KINDS)


if __name__ == "__main__":
    unittest.main()
