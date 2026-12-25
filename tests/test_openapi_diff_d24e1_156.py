import copy
import unittest

from repo_ready.openapi_diff_d24e1_156 import (
    ChangeRecord,
    DiffResult,
    compare_openapi_specs,
)


def _doc(paths=None, components=None):
    doc = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths or {}}
    if components is not None:
        doc["components"] = components
    return doc


def _get(params=None, responses=None, method="get", path="/items", extra=None):
    op = {"responses": responses or {"200": {"description": "ok"}}}
    if params is not None:
        op["parameters"] = params
    if extra:
        op.update(extra)
    return {"paths": {path: {method: op}}}


def _body_op(schema, required=False, path="/items", method="post"):
    return _doc({path: {method: {
        "requestBody": {"required": required,
                        "content": {"application/json": {"schema": schema}}},
        "responses": {"200": {"description": "ok"}},
    }}})


def _resp_op(schema, path="/items", method="get", status="200"):
    return _doc({path: {method: {
        "responses": {status: {"description": "ok",
                               "content": {"application/json": {"schema": schema}}}},
    }}})


def _kinds(result: DiffResult):
    return [(c.kind, c.breaking) for c in result.changes]


class OpenApiDiffTest(unittest.TestCase):
    def assertOnly(self, result, kind, breaking):
        self.assertEqual(_kinds(result), [(kind, breaking)], result.changes)
        self.assertIs(result.has_breaking_changes, breaking)

    def assertNoChanges(self, result):
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    # --- C1/C2: paths, methods, responses -------------------------------
    def test_removed_endpoint_is_breaking(self):
        base = _get()
        cand = _doc()
        self.assertOnly(compare_openapi_specs(base, cand), "path_removed", True)

    def test_removed_method_is_breaking(self):
        ok = {"200": {"description": "ok"}}
        base = _doc({"/items": {"get": {"responses": ok}, "delete": {"responses": ok}}})
        cand = _get()
        self.assertOnly(compare_openapi_specs(base, cand), "method_removed", True)

    def test_added_path_is_non_breaking(self):
        self.assertOnly(compare_openapi_specs(_doc(), _get()), "path_added", False)

    def test_added_method_is_non_breaking(self):
        base = _get()
        cand = _doc({"/items": {"get": base["paths"]["/items"]["get"],
                                "delete": {"responses": {}}}})
        self.assertOnly(compare_openapi_specs(base, cand), "method_added", False)

    def test_removed_status_code_is_breaking(self):
        base = _get(responses={"200": {"description": "ok"}, "404": {"description": "no"}})
        cand = _get(responses={"200": {"description": "ok"}})
        self.assertOnly(compare_openapi_specs(base, cand), "status_removed", True)

    def test_added_status_code_is_non_breaking(self):
        base = _get(responses={"200": {"description": "ok"}})
        cand = _get(responses={"200": {"description": "ok"}, "404": {"description": "no"}})
        self.assertOnly(compare_openapi_specs(base, cand), "status_added", False)

    def test_removed_response_media_type_is_breaking(self):
        base = _resp_op({"type": "object"})
        cand = _doc({"/items": {"get": {"responses": {"200": {
            "description": "ok", "content": {"text/plain": {"schema": {"type": "string"}}}}}}}})
        result = compare_openapi_specs(base, cand)
        self.assertIn(("media_type_removed", True), _kinds(result))
        self.assertTrue(result.has_breaking_changes)

    # --- C1/C2: parameters ----------------------------------------------
    def test_new_required_parameter_is_breaking(self):
        base = _get(params=[])
        cand = _get(params=[{"name": "q", "in": "query", "required": True,
                             "schema": {"type": "string"}}])
        self.assertOnly(compare_openapi_specs(base, cand), "parameter_added", True)

    def test_new_optional_parameter_is_non_breaking(self):
        base = _get(params=[])
        cand = _get(params=[{"name": "q", "in": "query", "schema": {"type": "string"}}])
        self.assertOnly(compare_openapi_specs(base, cand), "parameter_added", False)

    def test_optional_parameter_became_required_is_breaking(self):
        base = _get(params=[{"name": "q", "in": "query", "schema": {"type": "string"}}])
        cand = _get(params=[{"name": "q", "in": "query", "required": True,
                             "schema": {"type": "string"}}])
        self.assertOnly(compare_openapi_specs(base, cand), "parameter_required", True)

    def test_parameter_became_optional_is_non_breaking(self):
        base = _get(params=[{"name": "q", "in": "query", "required": True,
                             "schema": {"type": "string"}}])
        cand = _get(params=[{"name": "q", "in": "query", "schema": {"type": "string"}}])
        self.assertOnly(compare_openapi_specs(base, cand), "parameter_optional", False)

    def test_removed_parameter_is_non_breaking(self):
        base = _get(params=[{"name": "q", "in": "query", "schema": {"type": "string"}}])
        cand = _get(params=[])
        self.assertOnly(compare_openapi_specs(base, cand), "parameter_removed", False)

    def test_parameter_type_change_is_breaking(self):
        base = _get(params=[{"name": "n", "in": "query", "schema": {"type": "string"}}])
        cand = _get(params=[{"name": "n", "in": "query", "schema": {"type": "integer"}}])
        self.assertOnly(compare_openapi_specs(base, cand), "type_changed", True)

    def test_enum_added_to_parameter_without_enum_is_breaking(self):
        base = _get(params=[{"name": "s", "in": "query", "schema": {"type": "string"}}])
        cand = _get(params=[{"name": "s", "in": "query",
                             "schema": {"type": "string", "enum": ["a", "b"]}}])
        self.assertOnly(compare_openapi_specs(base, cand), "enum_narrowed", True)

    def test_request_parameter_enum_gained_value_is_non_breaking(self):
        base = _get(params=[{"name": "s", "in": "query",
                             "schema": {"type": "string", "enum": ["a"]}}])
        cand = _get(params=[{"name": "s", "in": "query",
                             "schema": {"type": "string", "enum": ["a", "b"]}}])
        self.assertOnly(compare_openapi_specs(base, cand), "enum_widened", False)

    def test_path_level_parameters_are_inherited_and_overridable(self):
        shared = [{"name": "tenant", "in": "header", "schema": {"type": "string"}}]
        base = _doc({"/items": {"parameters": shared, "get": {"responses": {}}}})
        cand = _doc({"/items": {"parameters": [
            {"name": "tenant", "in": "header", "required": True, "schema": {"type": "string"}}],
            "get": {"responses": {}}}})
        self.assertOnly(compare_openapi_specs(base, cand), "parameter_required", True)

    def test_parameter_ref_is_resolved(self):
        components = {"parameters": {"Limit": {"name": "limit", "in": "query",
                                               "schema": {"type": "integer"}}}}
        base = _doc({"/items": {"get": {"parameters": [{"$ref": "#/components/parameters/Limit"}],
                                        "responses": {}}}}, components)
        cand = copy.deepcopy(base)
        cand["components"]["parameters"]["Limit"]["required"] = True
        self.assertOnly(compare_openapi_specs(base, cand), "parameter_required", True)

    # --- C2: request bodies and request schema fields -------------------
    def test_newly_required_request_field_is_breaking(self):
        base = _body_op({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = _body_op({"type": "object", "properties": {"name": {"type": "string"}},
                         "required": ["name"]})
        self.assertOnly(compare_openapi_specs(base, cand), "field_required", True)

    def test_request_field_became_optional_is_non_breaking(self):
        base = _body_op({"type": "object", "properties": {"name": {"type": "string"}},
                         "required": ["name"]})
        cand = _body_op({"type": "object", "properties": {"name": {"type": "string"}}})
        self.assertOnly(compare_openapi_specs(base, cand), "field_optional", False)

    def test_added_optional_request_field_is_non_breaking(self):
        base = _body_op({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = _body_op({"type": "object", "properties": {
            "name": {"type": "string"}, "note": {"type": "string"}}})
        self.assertOnly(compare_openapi_specs(base, cand), "field_added", False)

    def test_added_required_request_field_is_breaking(self):
        base = _body_op({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = _body_op({"type": "object", "properties": {
            "name": {"type": "string"}, "note": {"type": "string"}}, "required": ["note"]})
        self.assertOnly(compare_openapi_specs(base, cand), "field_added", True)

    def test_removed_request_field_is_non_breaking(self):
        base = _body_op({"type": "object", "properties": {
            "name": {"type": "string"}, "note": {"type": "string"}}})
        cand = _body_op({"type": "object", "properties": {"name": {"type": "string"}}})
        self.assertOnly(compare_openapi_specs(base, cand), "field_removed", False)

    def test_request_field_enum_narrowed_is_breaking(self):
        base = _body_op({"type": "object", "properties": {
            "color": {"type": "string", "enum": ["red", "green", "blue"]}}})
        cand = _body_op({"type": "object", "properties": {
            "color": {"type": "string", "enum": ["red", "green"]}}})
        self.assertOnly(compare_openapi_specs(base, cand), "enum_narrowed", True)

    def test_request_field_enum_added_where_none_is_breaking(self):
        base = _body_op({"type": "object", "properties": {"color": {"type": "string"}}})
        cand = _body_op({"type": "object", "properties": {
            "color": {"type": "string", "enum": ["red"]}}})
        self.assertOnly(compare_openapi_specs(base, cand), "enum_narrowed", True)

    def test_request_field_enum_gained_value_is_non_breaking(self):
        base = _body_op({"type": "object", "properties": {
            "color": {"type": "string", "enum": ["red"]}}})
        cand = _body_op({"type": "object", "properties": {
            "color": {"type": "string", "enum": ["red", "blue"]}}})
        self.assertOnly(compare_openapi_specs(base, cand), "enum_widened", False)

    def test_request_field_enum_removed_is_non_breaking(self):
        base = _body_op({"type": "object", "properties": {
            "color": {"type": "string", "enum": ["red"]}}})
        cand = _body_op({"type": "object", "properties": {"color": {"type": "string"}}})
        self.assertOnly(compare_openapi_specs(base, cand), "enum_widened", False)

    def test_request_field_type_change_is_breaking(self):
        base = _body_op({"type": "object", "properties": {"qty": {"type": "integer"}}})
        cand = _body_op({"type": "object", "properties": {"qty": {"type": "string"}}})
        self.assertOnly(compare_openapi_specs(base, cand), "type_changed", True)

    def test_newly_added_request_body_required_is_breaking(self):
        base = _doc({"/items": {"post": {"responses": {"200": {"description": "ok"}}}}})
        cand = _body_op({"type": "object"}, required=True)
        self.assertOnly(compare_openapi_specs(base, cand), "request_body_added", True)

    def test_request_body_became_optional_is_non_breaking(self):
        base = _body_op({"type": "object"}, required=True)
        cand = _body_op({"type": "object"}, required=False)
        self.assertOnly(compare_openapi_specs(base, cand), "request_body_optional", False)

    def test_request_media_type_removed_is_breaking(self):
        base = _body_op({"type": "object"})
        cand = copy.deepcopy(base)
        cand["paths"]["/items"]["post"]["requestBody"]["content"] = {
            "text/plain": {"schema": {"type": "string"}}}
        result = compare_openapi_specs(base, cand)
        self.assertIn(("media_type_removed", True), _kinds(result))
        self.assertIn(("media_type_added", False), _kinds(result))

    # --- C2: response schema fields -------------------------------------
    def test_removed_response_property_is_breaking(self):
        base = _resp_op({"type": "object", "properties": {
            "id": {"type": "string"}, "name": {"type": "string"}}})
        cand = _resp_op({"type": "object", "properties": {"id": {"type": "string"}}})
        self.assertOnly(compare_openapi_specs(base, cand), "field_removed", True)

    def test_added_response_property_is_non_breaking(self):
        base = _resp_op({"type": "object", "properties": {"id": {"type": "string"}}})
        cand = _resp_op({"type": "object", "properties": {
            "id": {"type": "string"}, "name": {"type": "string"}}})
        self.assertOnly(compare_openapi_specs(base, cand), "field_added", False)

    def test_response_property_became_optional_is_breaking(self):
        base = _resp_op({"type": "object", "properties": {"id": {"type": "string"}},
                         "required": ["id"]})
        cand = _resp_op({"type": "object", "properties": {"id": {"type": "string"}}})
        self.assertOnly(compare_openapi_specs(base, cand), "field_optional", True)

    def test_response_property_became_required_is_non_breaking(self):
        base = _resp_op({"type": "object", "properties": {"id": {"type": "string"}}})
        cand = _resp_op({"type": "object", "properties": {"id": {"type": "string"}},
                         "required": ["id"]})
        self.assertOnly(compare_openapi_specs(base, cand), "field_required", False)

    def test_response_enum_narrowed_is_breaking(self):
        base = _resp_op({"type": "string", "enum": ["a", "b"]})
        cand = _resp_op({"type": "string", "enum": ["a"]})
        self.assertOnly(compare_openapi_specs(base, cand), "enum_narrowed", True)

    def test_response_enum_added_where_none_is_breaking(self):
        base = _resp_op({"type": "string"})
        cand = _resp_op({"type": "string", "enum": ["a"]})
        self.assertOnly(compare_openapi_specs(base, cand), "enum_narrowed", True)

    def test_response_enum_gained_value_is_non_breaking(self):
        base = _resp_op({"type": "string", "enum": ["a"]})
        cand = _resp_op({"type": "string", "enum": ["a", "b"]})
        self.assertOnly(compare_openapi_specs(base, cand), "enum_widened", False)

    def test_response_type_change_is_breaking(self):
        base = _resp_op({"type": "object", "properties": {"n": {"type": "integer"}}})
        cand = _resp_op({"type": "object", "properties": {"n": {"type": "string"}}})
        self.assertOnly(compare_openapi_specs(base, cand), "type_changed", True)

    # --- C1/C4: nested schema diffs -------------------------------------
    def test_nested_object_field_removed_reports_dotted_name(self):
        base = _resp_op({"type": "object", "properties": {"owner": {
            "type": "object", "properties": {"id": {"type": "string"},
                                              "email": {"type": "string"}}}}})
        cand = _resp_op({"type": "object", "properties": {"owner": {
            "type": "object", "properties": {"id": {"type": "string"}}}}})
        result = compare_openapi_specs(base, cand)
        self.assertEqual(len(result.changes), 1)
        self.assertEqual(result.changes[0].name, "owner.email")
        self.assertEqual(result.changes[0].location, "response 200")
        self.assertTrue(result.has_breaking_changes)

    def test_nested_array_item_field_required_reports_array_path(self):
        base = _body_op({"type": "object", "properties": {"tags": {
            "type": "array", "items": {"type": "object",
                                       "properties": {"label": {"type": "string"}}}}}})
        cand = _body_op({"type": "object", "properties": {"tags": {
            "type": "array", "items": {"type": "object",
                                       "properties": {"label": {"type": "string"}},
                                       "required": ["label"]}}}})
        result = compare_openapi_specs(base, cand)
        self.assertEqual([(c.kind, c.name) for c in result.changes],
                         [("field_required", "tags[].label")])
        self.assertTrue(result.has_breaking_changes)

    def test_nested_enum_narrowed_inside_ref_schema(self):
        components = {"schemas": {"Color": {"type": "string", "enum": ["red", "blue"]}}}
        base = _body_op({"type": "object", "properties": {
            "paint": {"$ref": "#/components/schemas/Color"}}})
        base["components"] = components
        cand = copy.deepcopy(base)
        cand["components"]["schemas"]["Color"]["enum"] = ["red"]
        result = compare_openapi_specs(base, cand)
        self.assertEqual([(c.kind, c.name) for c in result.changes],
                         [("enum_narrowed", "paint")])

    def test_recursive_schema_terminates(self):
        components = {"schemas": {"Node": {"type": "object", "properties": {
            "child": {"$ref": "#/components/schemas/Node"},
            "id": {"type": "string"}}}}}
        base = _resp_op({"$ref": "#/components/schemas/Node"})
        base["components"] = components
        cand = copy.deepcopy(base)
        cand["components"]["schemas"]["Node"]["properties"]["id"]["type"] = "integer"
        result = compare_openapi_specs(base, cand)
        self.assertEqual([(c.kind, c.name) for c in result.changes],
                         [("type_changed", "id")])

    # --- C3: ordering, gate, and input handling -------------------------
    def test_no_change_is_clean(self):
        base = _body_op({"type": "object", "properties": {"a": {"type": "string"}}})
        self.assertNoChanges(compare_openapi_specs(base, copy.deepcopy(base)))

    def test_changes_are_sorted_and_deterministic(self):
        base = _doc({
            "/b": {"get": {"responses": {"200": {"description": "ok"}}}},
            "/a": {"post": {"responses": {}}, "get": {"responses": {}}},
        })
        cand = _doc({
            "/c": {"get": {"responses": {}}},
            "/a": {"get": {"responses": {}}},
        })
        first = compare_openapi_specs(base, cand)
        second = compare_openapi_specs(copy.deepcopy(base), copy.deepcopy(cand))
        self.assertEqual(first, second)
        keys = [(c.path, c.method or "") for c in first.changes]
        self.assertEqual(keys, sorted(keys, key=lambda k: (k[0], k[1])))
        self.assertEqual([c.kind for c in first.changes],
                         ["method_removed", "path_removed", "path_added"])
        self.assertTrue(first.has_breaking_changes)
        self.assertEqual(len(first.breaking_changes), 2)

    def test_gate_is_false_when_only_non_breaking(self):
        result = compare_openapi_specs(_doc(), _get())
        self.assertIsInstance(result.changes[0], ChangeRecord)
        self.assertIs(result.has_breaking_changes, False)

    def test_record_to_dict(self):
        result = compare_openapi_specs(_get(), _doc())
        self.assertEqual(result.changes[0].to_dict(), {
            "kind": "path_removed", "breaking": True, "path": "/items", "method": None,
            "location": None, "name": None, "detail": "path /items was removed"})

    def test_rejects_non_mapping(self):
        with self.assertRaises(TypeError):
            compare_openapi_specs("{}", _doc())

    def test_rejects_unresolvable_ref(self):
        base = _resp_op({"$ref": "#/components/schemas/Missing"})
        with self.assertRaises(ValueError):
            compare_openapi_specs(base, _resp_op({"type": "object"}))

    def test_rejects_remote_ref(self):
        base = _resp_op({"$ref": "other.yaml#/Thing"})
        with self.assertRaises(ValueError):
            compare_openapi_specs(base, _resp_op({"type": "object"}))


if __name__ == "__main__":
    unittest.main()
