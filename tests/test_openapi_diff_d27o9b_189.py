import copy
import json
import unittest

from repo_ready.openapi_diff_d27o9b_189 import ApiChange, DiffReport, compare_openapi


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


def _post(schema, required=None, responses=None):
    operation = {"requestBody": _json_body(schema, required)}
    operation["responses"] = responses or {"201": {"description": "created"}}
    return _spec({"/items": {"post": operation}})


def _response(schema, status="200"):
    return _spec({"/items": {"get": {"responses": {status: {
        "description": "ok",
        "content": {"application/json": {"schema": schema}},
    }}}}})


def _kinds(report: DiffReport) -> list[str]:
    return [change.kind for change in report.changes]


class _Base(unittest.TestCase):
    def assertOnlyChange(self, report, kind, breaking):
        self.assertEqual(_kinds(report), [kind])
        self.assertEqual(report.changes[0].breaking, breaking)
        self.assertEqual(report.has_breaking_changes, breaking)


class TestBreakingRemovals(_Base):
    def test_removed_path_is_breaking(self):
        base = _spec({"/a": {"get": {}}, "/b": {"get": {}}})
        cand = _spec({"/a": {"get": {}}})
        report = compare_openapi(base, cand)
        self.assertOnlyChange(report, "path_removed", True)
        self.assertEqual(report.changes[0].path, "/b")
        self.assertIsNone(report.changes[0].method)

    def test_removed_operation_is_breaking(self):
        base = _spec({"/a": {"get": {}, "delete": {}}})
        cand = _spec({"/a": {"get": {}}})
        report = compare_openapi(base, cand)
        self.assertOnlyChange(report, "operation_removed", True)
        self.assertEqual(report.changes[0].method, "delete")

    def test_removed_response_status_is_breaking(self):
        base = _spec({"/a": {"get": {"responses": {
            "200": {"description": "ok"}, "404": {"description": "missing"}}}}})
        cand = _spec({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        report = compare_openapi(base, cand)
        self.assertOnlyChange(report, "status_removed", True)
        self.assertEqual(report.changes[0].target, "response:404")

    def test_removed_response_property_is_breaking(self):
        base = _response({"type": "object", "properties": {
            "id": {"type": "string"}, "name": {"type": "string"}}})
        cand = _response({"type": "object", "properties": {"id": {"type": "string"}}})
        report = compare_openapi(base, cand)
        self.assertOnlyChange(report, "removed", True)
        self.assertEqual(report.changes[0].target, "response:200[application/json].name")


class TestRequiredParameters(_Base):
    def _op(self, params):
        return _spec({"/a": {"get": {"parameters": params, "responses": {"200": {"description": "ok"}}}}})

    def test_newly_added_required_parameter_is_breaking(self):
        base = self._op([])
        cand = self._op([{"name": "key", "in": "query", "required": True, "schema": {"type": "string"}}])
        self.assertOnlyChange(compare_openapi(base, cand), "required_added", True)

    def test_optional_parameter_becoming_required_is_breaking(self):
        base = self._op([{"name": "limit", "in": "query", "schema": {"type": "integer"}}])
        cand = self._op([{"name": "limit", "in": "query", "required": True, "schema": {"type": "integer"}}])
        self.assertOnlyChange(compare_openapi(base, cand), "became_required", True)

    def test_new_optional_parameter_is_not_breaking(self):
        base = self._op([])
        cand = self._op([{"name": "limit", "in": "query", "schema": {"type": "integer"}}])
        self.assertOnlyChange(compare_openapi(base, cand), "optional_added", False)

    def test_path_parameter_is_always_required(self):
        base = _spec({"/users/{id}": {"get": {"parameters": [{"name": "id", "in": "path"}]}}})
        cand = _spec({"/users/{id}": {"get": {"parameters": [{"name": "id", "in": "path", "required": True}]}}})
        self.assertEqual(compare_openapi(base, cand).changes, ())


class TestAdditiveNonBreaking(_Base):
    def test_additive_optional_request_field_is_not_breaking(self):
        base = _post({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = _post({"type": "object", "properties": {
            "name": {"type": "string"}, "nickname": {"type": "string"}}})
        report = compare_openapi(base, cand)
        self.assertOnlyChange(report, "optional_added", False)
        self.assertEqual(report.changes[0].target, "requestBody[application/json].nickname")

    def test_newly_required_request_field_is_breaking(self):
        base = _post({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = _post({"type": "object", "properties": {
            "name": {"type": "string"}, "owner": {"type": "string"}},
            "required": ["owner"]})
        self.assertOnlyChange(compare_openapi(base, cand), "required_added", True)

    def test_additive_response_property_is_not_breaking(self):
        base = _response({"type": "object", "properties": {"id": {"type": "string"}}})
        cand = _response({"type": "object", "properties": {
            "id": {"type": "string"}, "created": {"type": "string"}}})
        self.assertOnlyChange(compare_openapi(base, cand), "optional_added", False)

    def test_identical_documents_have_no_changes(self):
        base = _post({"type": "object", "properties": {"name": {"type": "string"}}},
                     required=True)
        report = compare_openapi(base, copy.deepcopy(base))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)


class TestNestedSchemaDiffs(_Base):
    def test_nested_object_field_required_is_breaking(self):
        before = {"type": "object", "properties": {"address": {
            "type": "object", "properties": {"zip": {"type": "string"}}}}}
        after = {"type": "object", "properties": {"address": {
            "type": "object", "properties": {"zip": {"type": "string"}}, "required": ["zip"]}}}
        report = compare_openapi(_post(before), _post(after))
        self.assertOnlyChange(report, "became_required", True)
        self.assertEqual(report.changes[0].target, "requestBody[application/json].address.zip")

    def test_array_item_field_type_change_is_breaking(self):
        before = {"type": "object", "properties": {"tags": {
            "type": "array", "items": {"type": "object", "properties": {"n": {"type": "integer"}}}}}}
        after = {"type": "object", "properties": {"tags": {
            "type": "array", "items": {"type": "object", "properties": {"n": {"type": "string"}}}}}}
        report = compare_openapi(_post(before), _post(after))
        self.assertOnlyChange(report, "type_changed", True)
        self.assertEqual(report.changes[0].target, "requestBody[application/json].tags[].n")

    def test_nested_ref_schema_is_resolved(self):
        components = {"schemas": {"Owner": {"type": "object", "properties": {"name": {"type": "string"}}}}}
        before = _spec(_post({"type": "object", "properties": {
            "owner": {"$ref": "#/components/schemas/Owner"}}})["paths"], components)
        after_components = copy.deepcopy(components)
        after_components["schemas"]["Owner"]["properties"]["name"] = {"type": "integer"}
        after = _spec(before["paths"], after_components)
        report = compare_openapi(before, after)
        self.assertOnlyChange(report, "type_changed", True)
        self.assertEqual(report.changes[0].target, "requestBody[application/json].owner.name")

    def test_recursive_schema_terminates(self):
        components = {"schemas": {"Node": {"type": "object", "properties": {
            "children": {"type": "array", "items": {"$ref": "#/components/schemas/Node"}},
            "label": {"type": "string"}}}}}
        spec = _spec(_post({"$ref": "#/components/schemas/Node"})["paths"], components)
        changed = copy.deepcopy(spec)
        changed["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "integer"}
        report = compare_openapi(spec, changed)
        self.assertOnlyChange(report, "type_changed", True)


class TestEnums(_Base):
    def _param_enum(self, values):
        schema = {"type": "string"}
        if values is not None:
            schema["enum"] = values
        return _spec({"/a": {"get": {"parameters": [
            {"name": "sort", "in": "query", "schema": schema}], "responses": {"200": {"description": "ok"}}}}})

    def test_request_enum_gained_value_is_not_breaking(self):
        base = _post({"type": "object", "properties": {"color": {"type": "string", "enum": ["red", "blue"]}}})
        cand = _post({"type": "object", "properties": {"color": {"type": "string", "enum": ["red", "blue", "green"]}}})
        report = compare_openapi(base, cand)
        self.assertOnlyChange(report, "enum_widened", False)

    def test_request_enum_removed_altogether_is_not_breaking(self):
        base = _post({"type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}}})
        cand = _post({"type": "object", "properties": {"color": {"type": "string"}}})
        self.assertOnlyChange(compare_openapi(base, cand), "enum_widened", False)

    def test_request_enum_value_removed_is_breaking(self):
        base = _post({"type": "object", "properties": {"color": {"type": "string", "enum": ["red", "blue"]}}})
        cand = _post({"type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}}})
        report = compare_openapi(base, cand)
        self.assertOnlyChange(report, "enum_narrowed", True)

    def test_enum_added_to_parameter_that_had_none_is_breaking(self):
        report = compare_openapi(self._param_enum(None), self._param_enum(["asc", "desc"]))
        self.assertOnlyChange(report, "enum_narrowed", True)
        self.assertEqual(report.changes[0].target, "parameter:query:sort")

    def test_enum_added_to_request_field_that_had_none_is_breaking(self):
        base = _post({"type": "object", "properties": {"color": {"type": "string"}}})
        cand = _post({"type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}}})
        self.assertOnlyChange(compare_openapi(base, cand), "enum_narrowed", True)

    def test_response_enum_narrowed_is_breaking(self):
        base = _response({"type": "object", "properties": {"state": {"type": "string", "enum": ["on", "off", "auto"]}}})
        cand = _response({"type": "object", "properties": {"state": {"type": "string", "enum": ["on", "off"]}}})
        self.assertOnlyChange(compare_openapi(base, cand), "enum_narrowed", True)

    def test_response_enum_gained_value_is_not_breaking(self):
        base = _response({"type": "object", "properties": {"state": {"type": "string", "enum": ["on"]}}})
        cand = _response({"type": "object", "properties": {"state": {"type": "string", "enum": ["on", "off"]}}})
        self.assertOnlyChange(compare_openapi(base, cand), "enum_widened", False)

    def test_response_enum_removed_altogether_is_not_breaking(self):
        base = _response({"type": "object", "properties": {"state": {"type": "string", "enum": ["on"]}}})
        cand = _response({"type": "object", "properties": {"state": {"type": "string"}}})
        self.assertOnlyChange(compare_openapi(base, cand), "enum_widened", False)


class TestOptionalityAndBodies(_Base):
    def test_parameter_became_optional_is_not_breaking(self):
        base = _spec({"/a": {"get": {"parameters": [
            {"name": "q", "in": "query", "required": True, "schema": {"type": "string"}}]}}})
        cand = _spec({"/a": {"get": {"parameters": [
            {"name": "q", "in": "query", "required": False, "schema": {"type": "string"}}]}}})
        self.assertOnlyChange(compare_openapi(base, cand), "became_optional", False)

    def test_request_field_became_optional_is_not_breaking(self):
        base = _post({"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]})
        cand = _post({"type": "object", "properties": {"name": {"type": "string"}}})
        self.assertOnlyChange(compare_openapi(base, cand), "became_optional", False)

    def test_request_body_became_optional_is_not_breaking(self):
        base = _post({"type": "object"}, required=True)
        cand = _post({"type": "object"}, required=False)
        self.assertOnlyChange(compare_openapi(base, cand), "became_optional", False)

    def test_request_body_became_required_is_breaking(self):
        base = _post({"type": "object"}, required=False)
        cand = _post({"type": "object"}, required=True)
        self.assertOnlyChange(compare_openapi(base, cand), "became_required", True)

    def test_required_request_body_added_is_breaking(self):
        base = _spec({"/items": {"post": {"responses": {"201": {"description": "ok"}}}}})
        cand = _post({"type": "object"}, required=True)
        self.assertOnlyChange(compare_openapi(base, cand), "required_added", True)

    def test_removed_request_body_is_not_breaking(self):
        base = _post({"type": "object"}, required=True)
        cand = _spec({"/items": {"post": {"responses": {"201": {"description": "ok"}}}}})
        self.assertOnlyChange(compare_openapi(base, cand), "removed", False)

    def test_request_type_change_is_breaking(self):
        base = _post({"type": "object", "properties": {"age": {"type": "integer"}}})
        cand = _post({"type": "object", "properties": {"age": {"type": "string"}}})
        self.assertOnlyChange(compare_openapi(base, cand), "type_changed", True)

    def test_parameter_type_change_is_breaking(self):
        base = _spec({"/a": {"get": {"parameters": [{"name": "n", "in": "query", "schema": {"type": "integer"}}]}}})
        cand = _spec({"/a": {"get": {"parameters": [{"name": "n", "in": "query", "schema": {"type": "string"}}]}}})
        self.assertOnlyChange(compare_openapi(base, cand), "type_changed", True)


class TestAdditiveEndpointsAndResponses(_Base):
    def test_added_path_is_not_breaking(self):
        base = _spec({"/a": {"get": {}}})
        cand = _spec({"/a": {"get": {}}, "/b": {"get": {}}})
        report = compare_openapi(base, cand)
        self.assertOnlyChange(report, "path_added", False)
        self.assertEqual(report.changes[0].path, "/b")

    def test_added_method_is_not_breaking(self):
        base = _spec({"/a": {"get": {}}})
        cand = _spec({"/a": {"get": {}, "put": {}}})
        report = compare_openapi(base, cand)
        self.assertOnlyChange(report, "operation_added", False)
        self.assertEqual(report.changes[0].method, "put")

    def test_added_status_code_is_not_breaking(self):
        base = _spec({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        cand = _spec({"/a": {"get": {"responses": {
            "200": {"description": "ok"}, "503": {"description": "down"}}}}})
        report = compare_openapi(base, cand)
        self.assertOnlyChange(report, "status_added", False)
        self.assertEqual(report.changes[0].target, "response:503")

    def test_added_response_property_is_not_breaking(self):
        base = _response({"type": "object", "properties": {"id": {"type": "string"}}})
        cand = _response({"type": "object", "properties": {
            "id": {"type": "string"}, "extra": {"type": "boolean"}}})
        self.assertOnlyChange(compare_openapi(base, cand), "optional_added", False)

    def test_response_property_became_optional_is_breaking(self):
        base = _response({"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]})
        cand = _response({"type": "object", "properties": {"id": {"type": "string"}}})
        self.assertOnlyChange(compare_openapi(base, cand), "became_optional", True)

    def test_response_property_became_required_is_not_breaking(self):
        base = _response({"type": "object", "properties": {"id": {"type": "string"}}})
        cand = _response({"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]})
        self.assertOnlyChange(compare_openapi(base, cand), "became_required", False)


class TestReportContract(_Base):
    def test_output_is_deterministic_and_sorted(self):
        base = _spec({
            "/b": {"get": {}, "delete": {}},
            "/a": {"get": {}, "post": {}},
        })
        cand = _spec({"/a": {"get": {}}})
        report = compare_openapi(base, cand)
        keys = [change.sort_key() for change in report.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(
            [(c.path, c.method, c.kind) for c in report.changes],
            [("/a", "post", "operation_removed"), ("/b", None, "path_removed")],
        )
        reordered = compare_openapi(json.dumps(base), json.dumps(cand))
        self.assertEqual(report, reordered)

    def test_mapping_order_does_not_change_output(self):
        base = _spec({"/a": {"get": {}}, "/b": {"get": {}}, "/c": {"post": {}}})
        cand = _spec({"/c": {}})
        forward = compare_openapi(base, cand)
        backward_base = _spec(dict(reversed(list(base["paths"].items()))))
        self.assertEqual(compare_openapi(backward_base, cand), forward)

    def test_has_breaking_changes_is_false_for_only_additive_changes(self):
        base = _spec({"/a": {"get": {}}})
        cand = _spec({"/a": {"get": {}}, "/b": {"get": {}}})
        report = compare_openapi(base, cand)
        self.assertFalse(report.has_breaking_changes)
        self.assertIs(report.has_breaking_changes, False)
        self.assertEqual(report.breaking_changes, ())

    def test_to_dict_carries_verdict_and_records(self):
        report = compare_openapi(_spec({"/a": {"get": {}}}), _spec({}))
        data = report.to_dict()
        self.assertIs(data["has_breaking_changes"], True)
        self.assertEqual(data["changes"][0]["kind"], "path_removed")
        self.assertIsInstance(report.changes[0], ApiChange)

    def test_accepts_json_text(self):
        base = _spec({"/a": {"get": {}}})
        report = compare_openapi(json.dumps(base), json.dumps(_spec({})))
        self.assertTrue(report.has_breaking_changes)

    def test_rejects_non_object_document(self):
        with self.assertRaises(TypeError):
            compare_openapi([], _spec({}))

    def test_rejects_invalid_json(self):
        with self.assertRaises(ValueError):
            compare_openapi("{not json", _spec({}))

    def test_rejects_non_local_ref(self):
        base = _post({"$ref": "https://example.com/schema.json"})
        with self.assertRaises(ValueError):
            compare_openapi(base, _post({"type": "object"}))


if __name__ == "__main__":
    unittest.main()
