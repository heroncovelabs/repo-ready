import copy
import unittest

from repo_ready.openapi_diff_d26o7a_062 import (
    BREAKING_KINDS,
    ChangeRecord,
    ComparisonResult,
    compare_openapi,
)


def _json_body(schema):
    return {"content": {"application/json": {"schema": schema}}}


def _doc(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _get(params=None, responses=None, post=None):
    op = {"responses": responses or {"200": {"description": "ok"}}}
    if params is not None:
        op["parameters"] = params
    return {"get": op}


def _kinds(result):
    return [change.kind for change in result.changes]


def _only(result, kind):
    matches = [change for change in result.changes if change.kind == kind]
    assert len(matches) == 1, [change.kind for change in result.changes]
    return matches[0]


def _body_doc(schema, required=None):
    body = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        body["required"] = required
    return _doc({"/items": {"post": {"requestBody": body, "responses": {"200": {"description": "ok"}}}}})


def _resp_doc(schema):
    return _doc({"/items": {"get": {"responses": {"200": _json_body(schema)}}}})


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        base = _doc({"/a": _get(), "/b": _get()})
        cand = _doc({"/a": _get()})
        result = compare_openapi(base, cand)
        change = _only(result, "path_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.path, "/b")
        self.assertIsNone(change.method)
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method_is_breaking(self):
        base = _doc({"/a": {"get": _get()["get"], "delete": {"responses": {"204": {"description": "x"}}}}})
        cand = _doc({"/a": _get()})
        result = compare_openapi(base, cand)
        change = _only(result, "operation_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.method, "delete")

    def test_removed_status_code_is_breaking(self):
        base = _doc({"/a": _get(responses={"200": {"description": "ok"}, "404": {"description": "no"}})})
        cand = _doc({"/a": _get(responses={"200": {"description": "ok"}})})
        result = compare_openapi(base, cand)
        change = _only(result, "response_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.location, "responses.404")

    def test_removed_response_property_is_breaking(self):
        base = _resp_doc({"type": "object", "properties": {"id": {"type": "string"}, "name": {"type": "string"}}})
        cand = _resp_doc({"type": "object", "properties": {"id": {"type": "string"}}})
        result = compare_openapi(base, cand)
        change = _only(result, "response_property_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.location, "responses.200.application/json.name")

    def test_removed_media_type_is_breaking(self):
        base = _doc({"/a": _get(responses={"200": {"description": "ok", "content": {
            "application/json": {"schema": {"type": "string"}},
            "text/plain": {"schema": {"type": "string"}},
        }}})})
        cand = _doc({"/a": _get(responses={"200": {"description": "ok", "content": {
            "application/json": {"schema": {"type": "string"}},
        }}})})
        result = compare_openapi(base, cand)
        change = _only(result, "media_type_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.location, "responses.200.text/plain")


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        base = _doc({"/a": _get(params=[])})
        cand = _doc({"/a": _get(params=[{"name": "q", "in": "query", "required": True, "schema": {"type": "string"}}])})
        result = compare_openapi(base, cand)
        change = _only(result, "required_parameter_added")
        self.assertTrue(change.breaking)
        self.assertEqual(change.location, "parameter.query.q")

    def test_optional_parameter_that_became_required_is_breaking(self):
        p = {"name": "q", "in": "query", "schema": {"type": "string"}}
        base = _doc({"/a": _get(params=[p])})
        cand = _doc({"/a": _get(params=[dict(p, required=True)])})
        result = compare_openapi(base, cand)
        change = _only(result, "parameter_became_required")
        self.assertTrue(change.breaking)

    def test_required_parameter_that_became_optional_is_not_breaking(self):
        p = {"name": "q", "in": "query", "required": True, "schema": {"type": "string"}}
        base = _doc({"/a": _get(params=[p])})
        cand = _doc({"/a": _get(params=[dict(p, required=False)])})
        result = compare_openapi(base, cand)
        change = _only(result, "parameter_became_optional")
        self.assertFalse(change.breaking)
        self.assertFalse(result.has_breaking_changes)

    def test_new_optional_parameter_is_additive(self):
        base = _doc({"/a": _get(params=[])})
        cand = _doc({"/a": _get(params=[{"name": "q", "in": "query", "schema": {"type": "string"}}])})
        result = compare_openapi(base, cand)
        self.assertFalse(_only(result, "parameter_added").breaking)
        self.assertFalse(result.has_breaking_changes)

    def test_removed_parameter_is_not_breaking(self):
        p = {"name": "q", "in": "query", "schema": {"type": "string"}}
        result = compare_openapi(_doc({"/a": _get(params=[p])}), _doc({"/a": _get(params=[])}))
        self.assertFalse(_only(result, "parameter_removed").breaking)

    def test_path_level_parameter_is_inherited_and_compared(self):
        base = _doc({"/a/{id}": {"parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
                                 "get": {"responses": {"200": {"description": "ok"}}}}})
        cand = _doc({"/a/{id}": {"parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
                                 "get": {"responses": {"200": {"description": "ok"}}}}})
        self.assertEqual(compare_openapi(base, cand).changes, ())

    def test_parameter_ref_is_resolved(self):
        comp = {"components": {"parameters": {"Limit": {"name": "limit", "in": "query", "schema": {"type": "integer"}}}}}
        base = _doc({"/a": _get(params=[{"$ref": "#/components/parameters/Limit"}])}, **comp)
        cand = _doc({"/a": _get(params=[{"$ref": "#/components/parameters/Limit"}])}, **copy.deepcopy(comp))
        cand["components"]["parameters"]["Limit"] = dict(cand["components"]["parameters"]["Limit"], schema={"type": "string"})
        result = compare_openapi(base, cand)
        self.assertEqual(_kinds(result), ["type_changed"])
        self.assertEqual(result.changes[0].location, "parameter.query.limit")


class TestRequestBodyAndFields(unittest.TestCase):
    def test_new_required_request_body_is_breaking(self):
        base = _doc({"/items": {"post": {"responses": {"200": {"description": "ok"}}}}})
        cand = _body_doc({"type": "object"}, required=True)
        result = compare_openapi(base, cand)
        self.assertTrue(_only(result, "request_body_added_required").breaking)

    def test_request_body_that_became_required_is_breaking(self):
        base = _body_doc({"type": "object"}, required=False)
        cand = _body_doc({"type": "object"}, required=True)
        result = compare_openapi(base, cand)
        self.assertTrue(_only(result, "request_body_became_required").breaking)

    def test_request_body_that_became_optional_is_not_breaking(self):
        result = compare_openapi(_body_doc({"type": "object"}, required=True),
                                 _body_doc({"type": "object"}, required=False))
        self.assertFalse(_only(result, "request_body_became_optional").breaking)
        self.assertFalse(result.has_breaking_changes)

    def test_new_optional_request_body_is_additive(self):
        base = _doc({"/items": {"post": {"responses": {"200": {"description": "ok"}}}}})
        result = compare_openapi(base, _body_doc({"type": "object"}, required=False))
        self.assertFalse(_only(result, "request_body_added").breaking)

    def test_newly_required_request_field_is_breaking(self):
        base = _body_doc({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = _body_doc({"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]})
        result = compare_openapi(base, cand)
        change = _only(result, "field_became_required")
        self.assertTrue(change.breaking)
        self.assertEqual(change.location, "requestBody.application/json.name")

    def test_new_required_request_field_is_breaking(self):
        base = _body_doc({"type": "object", "properties": {}})
        cand = _body_doc({"type": "object", "properties": {"age": {"type": "integer"}}, "required": ["age"]})
        self.assertTrue(_only(compare_openapi(base, cand), "required_field_added").breaking)

    def test_request_field_that_became_optional_is_not_breaking(self):
        base = _body_doc({"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]})
        cand = _body_doc({"type": "object", "properties": {"name": {"type": "string"}}})
        result = compare_openapi(base, cand)
        self.assertFalse(_only(result, "field_became_optional").breaking)
        self.assertFalse(result.has_breaking_changes)

    def test_removed_request_field_is_not_breaking(self):
        base = _body_doc({"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}}})
        cand = _body_doc({"type": "object", "properties": {"a": {"type": "string"}}})
        result = compare_openapi(base, cand)
        self.assertFalse(_only(result, "field_removed").breaking)


class TestAdditiveChanges(unittest.TestCase):
    def test_added_path_is_not_breaking(self):
        result = compare_openapi(_doc({"/a": _get()}), _doc({"/a": _get(), "/b": _get()}))
        change = _only(result, "path_added")
        self.assertFalse(change.breaking)
        self.assertEqual(change.path, "/b")

    def test_added_method_is_not_breaking(self):
        base = _doc({"/a": _get()})
        cand = _doc({"/a": dict(_get(), put={"responses": {"200": {"description": "ok"}}})})
        result = compare_openapi(base, cand)
        change = _only(result, "operation_added")
        self.assertFalse(change.breaking)
        self.assertEqual(change.method, "put")

    def test_added_status_code_is_not_breaking(self):
        base = _doc({"/a": _get()})
        cand = _doc({"/a": _get(responses={"200": {"description": "ok"}, "202": {"description": "later"}})})
        result = compare_openapi(base, cand)
        self.assertFalse(_only(result, "response_added").breaking)

    def test_added_response_property_is_not_breaking(self):
        base = _resp_doc({"type": "object", "properties": {"id": {"type": "string"}}})
        cand = _resp_doc({"type": "object", "properties": {"id": {"type": "string"}, "extra": {"type": "string"}}})
        result = compare_openapi(base, cand)
        self.assertFalse(_only(result, "field_added").breaking)
        self.assertFalse(result.has_breaking_changes)

    def test_added_optional_request_field_is_not_breaking(self):
        base = _body_doc({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = _body_doc({"type": "object", "properties": {"name": {"type": "string"}, "nick": {"type": "string"}}})
        result = compare_openapi(base, cand)
        self.assertFalse(_only(result, "field_added").breaking)
        self.assertFalse(result.has_breaking_changes)

    def test_response_property_became_required_is_not_breaking(self):
        base = _resp_doc({"type": "object", "properties": {"id": {"type": "string"}}})
        cand = _resp_doc({"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]})
        result = compare_openapi(base, cand)
        self.assertFalse(_only(result, "response_property_became_required").breaking)

    def test_response_property_became_optional_is_breaking(self):
        base = _resp_doc({"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]})
        cand = _resp_doc({"type": "object", "properties": {"id": {"type": "string"}}})
        result = compare_openapi(base, cand)
        self.assertTrue(_only(result, "response_property_became_optional").breaking)

    def test_added_media_type_is_not_breaking(self):
        base = _body_doc({"type": "object"})
        cand = copy.deepcopy(base)
        cand["paths"]["/items"]["post"]["requestBody"]["content"]["text/plain"] = {"schema": {"type": "string"}}
        result = compare_openapi(base, cand)
        self.assertFalse(_only(result, "media_type_added").breaking)


class TestSchemaDifferences(unittest.TestCase):
    def test_changed_parameter_type_is_breaking(self):
        base = _doc({"/a": _get(params=[{"name": "n", "in": "query", "schema": {"type": "integer"}}])})
        cand = _doc({"/a": _get(params=[{"name": "n", "in": "query", "schema": {"type": "string"}}])})
        self.assertTrue(_only(compare_openapi(base, cand), "type_changed").breaking)

    def test_changed_request_field_type_is_breaking(self):
        base = _body_doc({"type": "object", "properties": {"n": {"type": "integer"}}})
        cand = _body_doc({"type": "object", "properties": {"n": {"type": "string"}}})
        result = compare_openapi(base, cand)
        change = _only(result, "type_changed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.location, "requestBody.application/json.n")

    def test_changed_response_type_is_breaking(self):
        base = _resp_doc({"type": "object", "properties": {"n": {"type": "integer"}}})
        cand = _resp_doc({"type": "object", "properties": {"n": {"type": "string"}}})
        self.assertTrue(_only(compare_openapi(base, cand), "type_changed").breaking)

    def test_removed_type_is_not_breaking(self):
        base = _body_doc({"type": "string"})
        cand = _body_doc({})
        result = compare_openapi(base, cand)
        self.assertFalse(_only(result, "type_removed").breaking)

    def test_request_enum_gained_value_is_not_breaking(self):
        base = _body_doc({"type": "string", "enum": ["a", "b"]})
        cand = _body_doc({"type": "string", "enum": ["a", "b", "c"]})
        result = compare_openapi(base, cand)
        self.assertFalse(_only(result, "enum_widened").breaking)
        self.assertFalse(result.has_breaking_changes)

    def test_request_enum_removed_altogether_is_not_breaking(self):
        base = _body_doc({"type": "string", "enum": ["a", "b"]})
        cand = _body_doc({"type": "string"})
        result = compare_openapi(base, cand)
        self.assertFalse(_only(result, "enum_widened").breaking)
        self.assertFalse(result.has_breaking_changes)

    def test_enum_added_to_parameter_without_enum_is_breaking(self):
        base = _doc({"/a": _get(params=[{"name": "s", "in": "query", "schema": {"type": "string"}}])})
        cand = _doc({"/a": _get(params=[{"name": "s", "in": "query", "schema": {"type": "string", "enum": ["x"]}}])})
        result = compare_openapi(base, cand)
        change = _only(result, "enum_narrowed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.location, "parameter.query.s")

    def test_enum_added_to_request_field_without_enum_is_breaking(self):
        base = _body_doc({"type": "object", "properties": {"s": {"type": "string"}}})
        cand = _body_doc({"type": "object", "properties": {"s": {"type": "string", "enum": ["x"]}}})
        self.assertTrue(_only(compare_openapi(base, cand), "enum_narrowed").breaking)

    def test_enum_value_removed_from_request_field_is_breaking(self):
        base = _body_doc({"type": "object", "properties": {"s": {"type": "string", "enum": ["a", "b"]}}})
        cand = _body_doc({"type": "object", "properties": {"s": {"type": "string", "enum": ["a"]}}})
        result = compare_openapi(base, cand)
        self.assertTrue(_only(result, "enum_narrowed").breaking)

    def test_enum_value_removed_from_response_is_breaking(self):
        base = _resp_doc({"type": "string", "enum": ["a", "b"]})
        cand = _resp_doc({"type": "string", "enum": ["a"]})
        self.assertTrue(_only(compare_openapi(base, cand), "enum_narrowed").breaking)

    def test_enum_added_to_response_is_breaking(self):
        base = _resp_doc({"type": "string"})
        cand = _resp_doc({"type": "string", "enum": ["a"]})
        self.assertTrue(_only(compare_openapi(base, cand), "enum_narrowed").breaking)

    def test_enum_value_added_to_response_is_not_breaking(self):
        base = _resp_doc({"type": "string", "enum": ["a"]})
        cand = _resp_doc({"type": "string", "enum": ["a", "b"]})
        result = compare_openapi(base, cand)
        self.assertFalse(_only(result, "enum_widened").breaking)

    def test_nested_object_field_removed_from_response_is_breaking(self):
        base = _resp_doc({"type": "object", "properties": {"user": {
            "type": "object", "properties": {"id": {"type": "string"}, "zip": {"type": "string"}}}}})
        cand = _resp_doc({"type": "object", "properties": {"user": {
            "type": "object", "properties": {"id": {"type": "string"}}}}})
        result = compare_openapi(base, cand)
        change = _only(result, "response_property_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.location, "responses.200.application/json.user.zip")

    def test_nested_required_field_added_in_request_is_breaking(self):
        base = _body_doc({"type": "object", "properties": {"address": {
            "type": "object", "properties": {"city": {"type": "string"}}}}})
        cand = _body_doc({"type": "object", "properties": {"address": {
            "type": "object", "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
            "required": ["zip"]}}})
        result = compare_openapi(base, cand)
        change = _only(result, "required_field_added")
        self.assertTrue(change.breaking)
        self.assertEqual(change.location, "requestBody.application/json.address.zip")

    def test_array_item_schema_diff_is_reported_with_brackets(self):
        base = _resp_doc({"type": "array", "items": {"type": "object", "properties": {"id": {"type": "string"}}}})
        cand = _resp_doc({"type": "array", "items": {"type": "object", "properties": {"id": {"type": "integer"}}}})
        result = compare_openapi(base, cand)
        change = _only(result, "type_changed")
        self.assertEqual(change.location, "responses.200.application/json[].id")

    def test_ref_to_schema_is_resolved(self):
        comp = {"components": {"schemas": {"Item": {"type": "object", "properties": {"id": {"type": "string"}}}}}}
        base = _resp_doc({"$ref": "#/components/schemas/Item"})
        base.update(comp)
        cand = _resp_doc({"$ref": "#/components/schemas/Item"})
        cand.update(copy.deepcopy(comp))
        cand["components"]["schemas"]["Item"]["properties"]["id"]["type"] = "integer"
        result = compare_openapi(base, cand)
        self.assertEqual(_kinds(result), ["type_changed"])

    def test_recursive_schema_terminates(self):
        node = {"type": "object", "properties": {"name": {"type": "string"}, "child": {"$ref": "#/components/schemas/Node"}}}
        base = _resp_doc({"$ref": "#/components/schemas/Node"})
        base["components"] = {"schemas": {"Node": node}}
        cand = copy.deepcopy(base)
        cand["components"]["schemas"]["Node"]["properties"]["name"]["type"] = "integer"
        result = compare_openapi(base, cand)
        self.assertEqual(_kinds(result), ["type_changed"])
        self.assertEqual(result.changes[0].location, "responses.200.application/json.name")

    def test_shared_subschema_changes_reported_at_each_location(self):
        addr = {"type": "object", "properties": {"zip": {"type": "string"}}}
        comp = {"components": {"schemas": {"Addr": addr}}}
        base = _body_doc({"type": "object", "properties": {"home": {"$ref": "#/components/schemas/Addr"},
                                                             "work": {"$ref": "#/components/schemas/Addr"}}})
        base.update(copy.deepcopy(comp))
        cand = copy.deepcopy(base)
        cand["components"]["schemas"]["Addr"]["properties"]["zip"]["type"] = "integer"
        result = compare_openapi(base, cand)
        locations = sorted(change.location for change in result.changes)
        self.assertEqual(locations, [
            "requestBody.application/json.home.zip",
            "requestBody.application/json.work.zip",
        ])

    def test_unresolvable_ref_raises(self):
        base = _resp_doc({"$ref": "#/components/schemas/Missing"})
        with self.assertRaises(ValueError):
            compare_openapi(base, base)


class TestResultContract(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        doc = _body_doc({"type": "object", "properties": {"a": {"type": "string"}}})
        result = compare_openapi(doc, copy.deepcopy(doc))
        self.assertIsInstance(result, ComparisonResult)
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_verdict_is_true_when_any_change_is_breaking(self):
        base = _doc({"/a": _get(), "/b": _get()})
        result = compare_openapi(base, _doc({"/a": _get()}))
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(len(result.breaking_changes), 1)

    def test_changes_are_sorted_and_deterministic(self):
        base = _doc({
            "/z": {"get": {"responses": {"200": {"description": "ok"}, "500": {"description": "e"}}}, "delete": {"responses": {"204": {"description": "x"}}}},
            "/a": _get(),
        })
        cand = _doc({"/y": _get(), "/z": {"get": {"responses": {"200": {"description": "ok"}}}}})
        first = compare_openapi(base, cand)
        second = compare_openapi(copy.deepcopy(base), copy.deepcopy(cand))
        self.assertEqual(first, second)
        keys = [(c.path, c.method or "", c.location, c.kind, c.message) for c in first.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertTrue(all(isinstance(c, ChangeRecord) for c in first.changes))

    def test_breaking_flag_matches_kind_table(self):
        base = _doc({"/a": _get(params=[{"name": "q", "in": "query", "schema": {"type": "string"}}])})
        cand = _doc({"/a": _get(params=[{"name": "q", "in": "query", "required": True, "schema": {"type": "string"}}])})
        for change in compare_openapi(base, cand).changes:
            self.assertEqual(change.breaking, change.kind in BREAKING_KINDS)

    def test_rejects_non_mapping_document(self):
        with self.assertRaises(TypeError):
            compare_openapi("{}", {})


if __name__ == "__main__":
    unittest.main()
