import copy
import unittest

from repo_ready.openapi_diff_d27o9b_002 import BREAKING, NON_BREAKING, diff_openapi


def _doc(paths=None, components=None):
    doc = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths or {}}
    if components is not None:
        doc["components"] = components
    return doc


def _op(**kwargs):
    return {"responses": {"200": {"description": "ok"}}, **kwargs}


def _json_body(schema, required=None):
    body = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        body["required"] = required
    return body


def _kinds(report, severity=None):
    return [
        c.kind
        for c in report.changes
        if severity is None or c.severity == severity
    ]


def _single(report):
    assert len(report.changes) == 1, report.changes
    return report.changes[0]


class TestEndpoints(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        base = _doc({"/pets": {"get": _op()}})
        report = diff_openapi(base, _doc())
        change = _single(report)
        self.assertEqual(change.kind, "endpoint_removed")
        self.assertEqual(change.severity, BREAKING)
        self.assertEqual((change.path, change.method), ("/pets", "get"))
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method_is_breaking(self):
        base = _doc({"/pets": {"get": _op(), "delete": _op()}})
        cand = _doc({"/pets": {"get": _op()}})
        change = _single(diff_openapi(base, cand))
        self.assertEqual(change.kind, "endpoint_removed")
        self.assertEqual(change.method, "delete")
        self.assertEqual(change.severity, BREAKING)

    def test_added_path_is_non_breaking(self):
        report = diff_openapi(_doc(), _doc({"/pets": {"get": _op()}}))
        change = _single(report)
        self.assertEqual(change.kind, "endpoint_added")
        self.assertEqual(change.severity, NON_BREAKING)
        self.assertFalse(report.has_breaking_changes)

    def test_added_method_is_non_breaking(self):
        base = _doc({"/pets": {"get": _op()}})
        cand = _doc({"/pets": {"get": _op(), "post": _op()}})
        change = _single(diff_openapi(base, cand))
        self.assertEqual(change.kind, "endpoint_added")
        self.assertEqual(change.method, "post")
        self.assertEqual(change.severity, NON_BREAKING)

    def test_added_status_code_is_non_breaking(self):
        base = _doc({"/pets": {"get": _op()}})
        cand = _doc({"/pets": {"get": {"responses": {"200": {}, "404": {}}}}})
        change = _single(diff_openapi(base, cand))
        self.assertEqual(change.kind, "response_status_added")
        self.assertEqual(change.location, "responses.404")
        self.assertEqual(change.severity, NON_BREAKING)

    def test_removed_status_code_is_breaking(self):
        base = _doc({"/pets": {"get": {"responses": {"200": {}, "404": {}}}}})
        cand = _doc({"/pets": {"get": _op()}})
        change = _single(diff_openapi(base, cand))
        self.assertEqual(change.kind, "response_status_removed")
        self.assertEqual(change.severity, BREAKING)

    def test_removed_media_type_is_breaking_and_added_is_not(self):
        base = _doc({"/p": {"get": {"responses": {"200": {"content": {
            "application/json": {}, "text/csv": {}}}}}}})
        cand = _doc({"/p": {"get": {"responses": {"200": {"content": {
            "application/json": {}, "application/xml": {}}}}}}})
        kinds = {(c.kind, c.severity) for c in diff_openapi(base, cand).changes}
        self.assertEqual(
            kinds,
            {("media_type_removed", BREAKING), ("media_type_added", NON_BREAKING)},
        )


class TestParameters(unittest.TestCase):
    def test_newly_required_param_is_breaking(self):
        base = _doc({"/pets": {"get": _op(parameters=[
            {"name": "limit", "in": "query", "schema": {"type": "integer"}}])}})
        cand = _doc({"/pets": {"get": _op(parameters=[
            {"name": "limit", "in": "query", "required": True, "schema": {"type": "integer"}}])}})
        change = _single(diff_openapi(base, cand))
        self.assertEqual(change.kind, "parameter_became_required")
        self.assertEqual(change.severity, BREAKING)
        self.assertEqual(change.location, "parameters.query:limit")

    def test_added_required_param_is_breaking(self):
        base = _doc({"/pets": {"get": _op()}})
        cand = _doc({"/pets": {"get": _op(parameters=[
            {"name": "owner", "in": "query", "required": True, "schema": {"type": "string"}}])}})
        change = _single(diff_openapi(base, cand))
        self.assertEqual(change.kind, "parameter_added_required")
        self.assertEqual(change.severity, BREAKING)

    def test_added_optional_param_is_non_breaking(self):
        base = _doc({"/pets": {"get": _op()}})
        cand = _doc({"/pets": {"get": _op(parameters=[
            {"name": "owner", "in": "query", "schema": {"type": "string"}}])}})
        change = _single(diff_openapi(base, cand))
        self.assertEqual(change.kind, "parameter_added")
        self.assertEqual(change.severity, NON_BREAKING)

    def test_path_param_is_always_required(self):
        base = _doc({"/pets/{id}": {"get": _op()}})
        cand = _doc({"/pets/{id}": {"get": _op(parameters=[
            {"name": "id", "in": "path", "schema": {"type": "string"}}])}})
        change = _single(diff_openapi(base, cand))
        self.assertEqual(change.kind, "parameter_added_required")
        self.assertEqual(change.severity, BREAKING)

    def test_param_became_optional_is_non_breaking(self):
        base = _doc({"/pets": {"get": _op(parameters=[
            {"name": "limit", "in": "query", "required": True, "schema": {"type": "integer"}}])}})
        cand = _doc({"/pets": {"get": _op(parameters=[
            {"name": "limit", "in": "query", "required": False, "schema": {"type": "integer"}}])}})
        change = _single(diff_openapi(base, cand))
        self.assertEqual(change.kind, "parameter_became_optional")
        self.assertEqual(change.severity, NON_BREAKING)

    def test_removed_param_is_non_breaking(self):
        base = _doc({"/pets": {"get": _op(parameters=[
            {"name": "limit", "in": "query", "schema": {"type": "integer"}}])}})
        change = _single(diff_openapi(base, _doc({"/pets": {"get": _op()}})))
        self.assertEqual(change.kind, "parameter_removed")
        self.assertEqual(change.severity, NON_BREAKING)

    def test_path_level_params_apply_to_operations(self):
        base = _doc({"/pets/{id}": {
            "parameters": [{"name": "id", "in": "path", "schema": {"type": "string"}}],
            "get": _op(),
        }})
        report = diff_openapi(base, copy.deepcopy(base))
        self.assertEqual(report.changes, ())

    def test_param_enum_added_is_breaking(self):
        base = _doc({"/pets": {"get": _op(parameters=[
            {"name": "sort", "in": "query", "schema": {"type": "string"}}])}})
        cand = _doc({"/pets": {"get": _op(parameters=[
            {"name": "sort", "in": "query", "schema": {
                "type": "string", "enum": ["asc", "desc"]}}])}})
        change = _single(diff_openapi(base, cand))
        self.assertEqual(change.kind, "enum_narrowed")
        self.assertEqual(change.severity, BREAKING)
        self.assertEqual(change.location, "parameters.query:sort.schema")


class TestRequestBody(unittest.TestCase):
    def test_request_body_became_required_is_breaking(self):
        schema = {"type": "object"}
        base = _doc({"/pets": {"post": _op(requestBody=_json_body(schema, required=False))}})
        cand = _doc({"/pets": {"post": _op(requestBody=_json_body(schema, required=True))}})
        change = _single(diff_openapi(base, cand))
        self.assertEqual(change.kind, "request_body_became_required")
        self.assertEqual(change.severity, BREAKING)

    def test_added_required_request_body_is_breaking(self):
        base = _doc({"/pets": {"post": _op()}})
        cand = _doc({"/pets": {"post": _op(requestBody=_json_body({"type": "object"}, True))}})
        change = _single(diff_openapi(base, cand))
        self.assertEqual(change.kind, "request_body_added_required")
        self.assertEqual(change.severity, BREAKING)

    def test_added_optional_request_body_is_non_breaking(self):
        base = _doc({"/pets": {"post": _op()}})
        cand = _doc({"/pets": {"post": _op(requestBody=_json_body({"type": "object"}))}})
        change = _single(diff_openapi(base, cand))
        self.assertEqual(change.kind, "request_body_added")
        self.assertEqual(change.severity, NON_BREAKING)

    def test_request_body_became_optional_is_non_breaking(self):
        schema = {"type": "object"}
        base = _doc({"/pets": {"post": _op(requestBody=_json_body(schema, required=True))}})
        cand = _doc({"/pets": {"post": _op(requestBody=_json_body(schema, required=False))}})
        change = _single(diff_openapi(base, cand))
        self.assertEqual(change.kind, "request_body_became_optional")
        self.assertEqual(change.severity, NON_BREAKING)

    def test_removed_request_body_is_non_breaking(self):
        base = _doc({"/pets": {"post": _op(requestBody=_json_body({"type": "object"}))}})
        change = _single(diff_openapi(base, _doc({"/pets": {"post": _op()}})))
        self.assertEqual(change.kind, "request_body_removed")
        self.assertEqual(change.severity, NON_BREAKING)


class TestRequestSchemaFields(unittest.TestCase):
    def _post(self, schema):
        return _doc({"/pets": {"post": _op(requestBody=_json_body(schema))}})

    def test_newly_required_request_field_is_breaking(self):
        base = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = self._post({
            "type": "object",
            "properties": {"name": {"type": "string"}, "tag": {"type": "string"}},
            "required": ["tag"],
        })
        change = _single(diff_openapi(base, cand))
        self.assertEqual(change.kind, "request_field_added_required")
        self.assertEqual(change.severity, BREAKING)
        self.assertEqual(change.location, "requestBody.content.application/json.schema.properties.tag")

    def test_existing_request_field_became_required_is_breaking(self):
        base = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = self._post({
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        })
        change = _single(diff_openapi(base, cand))
        self.assertEqual(change.kind, "request_field_became_required")
        self.assertEqual(change.severity, BREAKING)

    def test_request_field_became_optional_is_non_breaking(self):
        base = self._post({
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        })
        cand = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        change = _single(diff_openapi(base, cand))
        self.assertEqual(change.kind, "request_field_became_optional")
        self.assertEqual(change.severity, NON_BREAKING)

    def test_additive_optional_request_field_is_non_breaking(self):
        base = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = self._post({
            "type": "object",
            "properties": {"name": {"type": "string"}, "nickname": {"type": "string"}},
        })
        report = diff_openapi(base, cand)
        change = _single(report)
        self.assertEqual(change.kind, "request_field_added")
        self.assertEqual(change.severity, NON_BREAKING)
        self.assertFalse(report.has_breaking_changes)

    def test_removed_request_field_is_non_breaking(self):
        base = self._post({
            "type": "object",
            "properties": {"name": {"type": "string"}, "old": {"type": "string"}},
        })
        cand = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        change = _single(diff_openapi(base, cand))
        self.assertEqual(change.kind, "request_field_removed")
        self.assertEqual(change.severity, NON_BREAKING)

    def test_request_enum_gained_value_is_non_breaking(self):
        base = self._post({"type": "object", "properties": {
            "kind": {"type": "string", "enum": ["a", "b"]}}})
        cand = self._post({"type": "object", "properties": {
            "kind": {"type": "string", "enum": ["a", "b", "c"]}}})
        change = _single(diff_openapi(base, cand))
        self.assertEqual(change.kind, "enum_widened")
        self.assertEqual(change.severity, NON_BREAKING)

    def test_request_enum_removed_altogether_is_non_breaking(self):
        base = self._post({"type": "object", "properties": {
            "kind": {"type": "string", "enum": ["a", "b"]}}})
        cand = self._post({"type": "object", "properties": {"kind": {"type": "string"}}})
        change = _single(diff_openapi(base, cand))
        self.assertEqual(change.kind, "enum_removed")
        self.assertEqual(change.severity, NON_BREAKING)

    def test_request_field_enum_added_where_none_is_breaking(self):
        base = self._post({"type": "object", "properties": {"kind": {"type": "string"}}})
        cand = self._post({"type": "object", "properties": {
            "kind": {"type": "string", "enum": ["a"]}}})
        change = _single(diff_openapi(base, cand))
        self.assertEqual(change.kind, "enum_narrowed")
        self.assertEqual(change.severity, BREAKING)

    def test_request_enum_value_removed_is_breaking(self):
        base = self._post({"type": "object", "properties": {
            "kind": {"type": "string", "enum": ["a", "b"]}}})
        cand = self._post({"type": "object", "properties": {
            "kind": {"type": "string", "enum": ["a"]}}})
        change = _single(diff_openapi(base, cand))
        self.assertEqual(change.kind, "enum_narrowed")
        self.assertEqual(change.severity, BREAKING)

    def test_type_change_is_breaking(self):
        base = self._post({"type": "object", "properties": {"age": {"type": "integer"}}})
        cand = self._post({"type": "object", "properties": {"age": {"type": "string"}}})
        change = _single(diff_openapi(base, cand))
        self.assertEqual(change.kind, "type_changed")
        self.assertEqual(change.severity, BREAKING)


class TestResponses(unittest.TestCase):
    def _get(self, schema):
        return _doc({"/pets": {"get": {"responses": {"200": {"content": {
            "application/json": {"schema": schema}}}}}}})

    def test_removed_response_property_is_breaking(self):
        base = self._get({"type": "object", "properties": {
            "id": {"type": "integer"}, "name": {"type": "string"}}})
        cand = self._get({"type": "object", "properties": {"id": {"type": "integer"}}})
        change = _single(diff_openapi(base, cand))
        self.assertEqual(change.kind, "response_property_removed")
        self.assertEqual(change.severity, BREAKING)
        self.assertEqual(change.location.split(".")[-1], "name")

    def test_added_response_property_is_non_breaking(self):
        base = self._get({"type": "object", "properties": {"id": {"type": "integer"}}})
        cand = self._get({"type": "object", "properties": {
            "id": {"type": "integer"}, "name": {"type": "string"}}})
        change = _single(diff_openapi(base, cand))
        self.assertEqual(change.kind, "response_property_added")
        self.assertEqual(change.severity, NON_BREAKING)

    def test_response_property_became_optional_is_breaking(self):
        base = self._get({"type": "object", "properties": {"id": {"type": "integer"}},
                          "required": ["id"]})
        cand = self._get({"type": "object", "properties": {"id": {"type": "integer"}}})
        change = _single(diff_openapi(base, cand))
        self.assertEqual(change.kind, "response_property_became_optional")
        self.assertEqual(change.severity, BREAKING)

    def test_response_property_became_required_is_non_breaking(self):
        base = self._get({"type": "object", "properties": {"id": {"type": "integer"}}})
        cand = self._get({"type": "object", "properties": {"id": {"type": "integer"}},
                          "required": ["id"]})
        change = _single(diff_openapi(base, cand))
        self.assertEqual(change.kind, "response_property_became_required")
        self.assertEqual(change.severity, NON_BREAKING)

    def test_response_enum_narrowed_is_breaking(self):
        base = self._get({"type": "string", "enum": ["a", "b"]})
        cand = self._get({"type": "string", "enum": ["a"]})
        change = _single(diff_openapi(base, cand))
        self.assertEqual(change.kind, "enum_narrowed")
        self.assertEqual(change.severity, BREAKING)

    def test_response_enum_added_where_none_is_breaking(self):
        base = self._get({"type": "string"})
        cand = self._get({"type": "string", "enum": ["a"]})
        change = _single(diff_openapi(base, cand))
        self.assertEqual(change.kind, "enum_narrowed")
        self.assertEqual(change.severity, BREAKING)

    def test_response_enum_widened_is_non_breaking(self):
        base = self._get({"type": "string", "enum": ["a"]})
        cand = self._get({"type": "string", "enum": ["a", "b"]})
        change = _single(diff_openapi(base, cand))
        self.assertEqual(change.kind, "enum_widened")
        self.assertEqual(change.severity, NON_BREAKING)

    def test_response_enum_removed_altogether_is_non_breaking(self):
        base = self._get({"type": "string", "enum": ["a"]})
        cand = self._get({"type": "string"})
        change = _single(diff_openapi(base, cand))
        self.assertEqual(change.kind, "enum_removed")
        self.assertEqual(change.severity, NON_BREAKING)


class TestNestedSchemas(unittest.TestCase):
    def test_nested_object_and_array_diffs_are_located(self):
        def schema(item_props, required=()):
            return {"type": "object", "properties": {
                "items": {"type": "array", "items": {
                    "type": "object", "properties": item_props,
                    "required": list(required)}}}}

        base = _doc({"/o": {"post": _op(requestBody=_json_body(schema({
            "sku": {"type": "string"},
            "qty": {"type": "integer"},
        })))}})
        cand = _doc({"/o": {"post": _op(requestBody=_json_body(schema({
            "sku": {"type": "string"},
            "qty": {"type": "string"},
            "note": {"type": "string"},
        }, required=["note"])))}})
        report = diff_openapi(base, cand)
        self.assertEqual(
            [(c.kind, c.severity) for c in report.changes],
            [
                ("request_field_added_required", BREAKING),
                ("type_changed", BREAKING),
            ],
        )
        self.assertTrue(all(".items.properties." in c.location for c in report.changes))

    def test_ref_resolution_reports_nested_change(self):
        comps = {"schemas": {"Pet": {"type": "object", "properties": {
            "id": {"type": "integer"}}}}}
        base = _doc({"/p": {"get": {"responses": {"200": {"content": {
            "application/json": {"schema": {"$ref": "#/components/schemas/Pet"}}}}}}}},
            components=comps)
        comps2 = copy.deepcopy(comps)
        comps2["schemas"]["Pet"]["properties"]["name"] = {"type": "string"}
        cand = _doc({"/p": {"get": {"responses": {"200": {"content": {
            "application/json": {"schema": {"$ref": "#/components/schemas/Pet"}}}}}}}},
            components=comps2)
        change = _single(diff_openapi(base, cand))
        self.assertEqual(change.kind, "response_property_added")
        self.assertEqual(change.severity, NON_BREAKING)

    def test_cyclic_refs_terminate(self):
        comps = {"schemas": {"Node": {"type": "object", "properties": {
            "child": {"$ref": "#/components/schemas/Node"},
            "value": {"type": "string"},
        }}}}
        base = _doc({"/n": {"get": _op()}}, components=comps)
        cand = copy.deepcopy(base)
        cand["components"]["schemas"]["Node"]["properties"]["value"] = {"type": "integer"}
        report = diff_openapi(base, cand)
        self.assertEqual(_kinds(report), [])  # no operation-level schema, cycle is inert
        body = _doc({"/n": {"post": _op(requestBody=_json_body(
            {"$ref": "#/components/schemas/Node"}))}}, components=comps)
        cand_body = copy.deepcopy(body)
        cand_body["components"]["schemas"]["Node"]["properties"]["value"] = {"type": "integer"}
        report = diff_openapi(body, cand_body)
        self.assertEqual([(c.kind, c.severity) for c in report.changes],
                         [("type_changed", BREAKING)])


class TestGateAndDeterminism(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        doc = _doc({"/pets": {"get": _op(parameters=[
            {"name": "limit", "in": "query", "schema": {"type": "integer"}}])}})
        report = diff_openapi(doc, copy.deepcopy(doc))
        self.assertEqual(report.changes, ())
        self.assertIs(report.has_breaking_changes, False)

    def test_gate_is_boolean_and_split_lists_are_consistent(self):
        base = _doc({"/a": {"get": _op()}, "/b": {"get": _op()}})
        cand = _doc({"/b": {"get": _op()}, "/c": {"get": _op()}})
        report = diff_openapi(base, cand)
        self.assertIs(report.has_breaking_changes, True)
        self.assertEqual(len(report.breaking_changes), 1)
        self.assertEqual(len(report.non_breaking_changes), 1)

    def test_output_is_sorted_and_deterministic(self):
        base = _doc({"/z": {"get": _op(), "put": _op()}, "/a": {"get": _op()}})
        cand = _doc({"/m": {"get": _op()}, "/b": {"post": _op()}})
        first = diff_openapi(base, cand)
        second = diff_openapi(copy.deepcopy(base), copy.deepcopy(cand))
        self.assertEqual(first.to_dict(), second.to_dict())
        keys = [(c.path, c.method, c.location, c.kind, c.detail, c.severity) for c in first.changes]
        self.assertEqual(keys, sorted(keys))

    def test_inputs_are_not_mutated(self):
        base = _doc({"/p": {"get": _op(parameters=[
            {"name": "a", "in": "query", "schema": {"type": "string", "enum": ["x", "y"]}}])}})
        cand = _doc({"/p": {"get": _op()}})
        base_copy, cand_copy = copy.deepcopy(base), copy.deepcopy(cand)
        diff_openapi(base, cand)
        self.assertEqual(base, base_copy)
        self.assertEqual(cand, cand_copy)

    def test_non_mapping_input_is_rejected(self):
        with self.assertRaises(TypeError):
            diff_openapi([], _doc())
        with self.assertRaises(TypeError):
            diff_openapi(_doc(), None)

    def test_to_dict_shape(self):
        report = diff_openapi(_doc({"/a": {"get": _op()}}), _doc())
        data = report.to_dict()
        self.assertEqual(data["has_breaking_changes"], True)
        self.assertEqual(data["changes"][0]["kind"], "endpoint_removed")
        self.assertEqual(
            set(data["changes"][0]),
            {"severity", "kind", "path", "method", "location", "detail"},
        )


if __name__ == "__main__":
    unittest.main()
