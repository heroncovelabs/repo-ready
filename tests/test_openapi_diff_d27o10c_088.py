import unittest

from repo_ready.openapi_diff_d27o10c_088 import (
    BREAKING_KINDS,
    CHANGE_KINDS,
    OpenApiChange,
    compare_openapi,
)


def _doc(paths=None, components=None):
    document = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths or {}}
    if components is not None:
        document["components"] = components
    return document


def _op(responses=None, parameters=None, request=None):
    operation = {"responses": responses if responses is not None else {"200": {"description": "ok"}}}
    if parameters is not None:
        operation["parameters"] = parameters
    if request is not None:
        operation["requestBody"] = request
    return operation


def _json_body(schema, required=None):
    body = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        body["required"] = required
    return body


def _response(schema):
    return {"description": "ok", "content": {"application/json": {"schema": schema}}}


def _kinds(report):
    return [(c.kind, c.breaking) for c in report.changes]


class TestCatalogue(unittest.TestCase):
    def test_every_kind_has_a_classification(self):
        self.assertTrue(BREAKING_KINDS <= set(CHANGE_KINDS))
        self.assertIn("path_removed", BREAKING_KINDS)
        self.assertNotIn("path_added", BREAKING_KINDS)

    def test_unknown_kind_is_rejected(self):
        with self.assertRaises(ValueError):
            OpenApiChange("made_up", "/x")

    def test_identical_documents_have_no_changes(self):
        doc = _doc({"/a": {"get": _op(parameters=[{"name": "q", "in": "query"}])}})
        report = compare_openapi(doc, doc)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_rejects_non_mapping_input(self):
        with self.assertRaises(TypeError):
            compare_openapi("{}", _doc())


class TestPathsAndOperations(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        base = _doc({"/a": {"get": _op()}})
        report = compare_openapi(base, _doc())
        self.assertEqual(_kinds(report), [("path_removed", True)])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method_is_breaking(self):
        base = _doc({"/a": {"get": _op(), "delete": _op()}})
        cand = _doc({"/a": {"get": _op()}})
        report = compare_openapi(base, cand)
        self.assertEqual(report.changes[0].kind, "operation_removed")
        self.assertEqual(report.changes[0].method, "delete")
        self.assertTrue(report.has_breaking_changes)

    def test_added_path_is_not_breaking(self):
        report = compare_openapi(_doc(), _doc({"/new": {"get": _op()}}))
        self.assertEqual(_kinds(report), [("path_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_added_method_is_not_breaking(self):
        base = _doc({"/a": {"get": _op()}})
        cand = _doc({"/a": {"get": _op(), "post": _op()}})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("operation_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_status_code_is_breaking(self):
        base = _doc({"/a": {"get": _op({"200": {"description": "ok"}, "404": {"description": "no"}})}})
        cand = _doc({"/a": {"get": _op({"200": {"description": "ok"}})}})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("response_removed", True)])
        self.assertEqual(report.changes[0].target, "responses[404]")

    def test_added_status_code_is_not_breaking(self):
        base = _doc({"/a": {"get": _op({"200": {"description": "ok"}})}})
        cand = _doc({"/a": {"get": _op({"200": {"description": "ok"}, "404": {"description": "no"}})}})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("response_added", False)])
        self.assertFalse(report.has_breaking_changes)


class TestParameters(unittest.TestCase):
    def test_newly_required_parameter_is_breaking(self):
        base = _doc({"/a": {"get": _op(parameters=[])}})
        cand = _doc({"/a": {"get": _op(parameters=[
            {"name": "tenant", "in": "query", "required": True, "schema": {"type": "string"}}])}})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("parameter_added_required", True)])
        self.assertEqual(report.changes[0].target, "parameters[query:tenant]")

    def test_optional_to_required_parameter_is_breaking(self):
        base = _doc({"/a": {"get": _op(parameters=[{"name": "q", "in": "query"}])}})
        cand = _doc({"/a": {"get": _op(parameters=[{"name": "q", "in": "query", "required": True}])}})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("parameter_required", True)])

    def test_added_optional_parameter_is_not_breaking(self):
        base = _doc({"/a": {"get": _op(parameters=[])}})
        cand = _doc({"/a": {"get": _op(parameters=[{"name": "page", "in": "query"}])}})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("parameter_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_parameter_that_became_optional_is_not_breaking(self):
        base = _doc({"/a": {"get": _op(parameters=[{"name": "q", "in": "query", "required": True}])}})
        cand = _doc({"/a": {"get": _op(parameters=[{"name": "q", "in": "query"}])}})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("parameter_optional", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_enum_added_to_parameter_without_enum_is_breaking(self):
        base = _doc({"/a": {"get": _op(parameters=[{"name": "sort", "in": "query", "schema": {"type": "string"}}])}})
        cand = _doc({"/a": {"get": _op(parameters=[
            {"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc", "desc"]}}])}})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("enum_narrowed", True)])

    def test_enum_value_removed_from_parameter_is_breaking(self):
        base = _doc({"/a": {"get": _op(parameters=[
            {"name": "sort", "in": "query", "schema": {"enum": ["asc", "desc"]}}])}})
        cand = _doc({"/a": {"get": _op(parameters=[
            {"name": "sort", "in": "query", "schema": {"enum": ["asc"]}}])}})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("enum_narrowed", True)])

    def test_path_level_parameter_is_inherited_by_operations(self):
        base = _doc({"/a/{id}": {"parameters": [{"name": "id", "in": "path"}], "get": _op()}})
        cand = _doc({"/a/{id}": {"parameters": [{"name": "id", "in": "path"}],
                                 "get": _op(parameters=[{"name": "x", "in": "header", "required": True}])}})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("parameter_added_required", True)])

    def test_parameter_ref_is_resolved(self):
        components = {"parameters": {"Limit": {"name": "limit", "in": "query", "required": True}}}
        base = _doc({"/a": {"get": _op(parameters=[])}}, components)
        cand = _doc({"/a": {"get": _op(parameters=[{"$ref": "#/components/parameters/Limit"}])}}, components)
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("parameter_added_required", True)])


class TestRequestBodyAndFields(unittest.TestCase):
    def test_request_body_that_became_required_is_breaking(self):
        schema = {"type": "object", "properties": {"name": {"type": "string"}}}
        base = _doc({"/a": {"post": _op(request=_json_body(schema, required=False))}})
        cand = _doc({"/a": {"post": _op(request=_json_body(schema, required=True))}})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("request_body_required", True)])

    def test_request_body_that_became_optional_is_not_breaking(self):
        schema = {"type": "object"}
        base = _doc({"/a": {"post": _op(request=_json_body(schema, required=True))}})
        cand = _doc({"/a": {"post": _op(request=_json_body(schema, required=False))}})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("request_body_optional", False)])

    def test_new_required_request_body_is_breaking(self):
        base = _doc({"/a": {"post": _op()}})
        cand = _doc({"/a": {"post": _op(request=_json_body({"type": "object"}, required=True))}})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("request_body_added_required", True)])

    def test_removed_media_type_is_breaking(self):
        base = _doc({"/a": {"post": _op(request={"content": {
            "application/json": {"schema": {"type": "object"}},
            "application/xml": {"schema": {"type": "object"}}}})}})
        cand = _doc({"/a": {"post": _op(request={"content": {
            "application/json": {"schema": {"type": "object"}}}})}})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("media_type_removed", True)])

    def test_added_optional_request_field_is_not_breaking(self):
        base = _doc({"/a": {"post": _op(request=_json_body({"type": "object", "properties": {
            "name": {"type": "string"}}}))}})
        cand = _doc({"/a": {"post": _op(request=_json_body({"type": "object", "properties": {
            "name": {"type": "string"}, "nickname": {"type": "string"}}}))}})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("request_field_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_added_required_request_field_is_breaking(self):
        base = _doc({"/a": {"post": _op(request=_json_body({"type": "object", "properties": {}}))}})
        cand = _doc({"/a": {"post": _op(request=_json_body({
            "type": "object", "properties": {"email": {"type": "string"}}, "required": ["email"]}))}})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("request_field_added_required", True)])

    def test_optional_request_field_that_became_required_is_breaking(self):
        base = _doc({"/a": {"post": _op(request=_json_body({
            "type": "object", "properties": {"email": {"type": "string"}}}))}})
        cand = _doc({"/a": {"post": _op(request=_json_body({
            "type": "object", "properties": {"email": {"type": "string"}}, "required": ["email"]}))}})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("request_field_required", True)])

    def test_request_field_that_became_optional_is_not_breaking(self):
        base = _doc({"/a": {"post": _op(request=_json_body({
            "type": "object", "properties": {"email": {"type": "string"}}, "required": ["email"]}))}})
        cand = _doc({"/a": {"post": _op(request=_json_body({
            "type": "object", "properties": {"email": {"type": "string"}}}))}})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("request_field_optional", False)])

    def test_removed_request_field_is_not_breaking(self):
        base = _doc({"/a": {"post": _op(request=_json_body({
            "type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}}}))}})
        cand = _doc({"/a": {"post": _op(request=_json_body({
            "type": "object", "properties": {"a": {"type": "string"}}}))}})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("request_field_removed", False)])

    def test_request_enum_gained_value_is_not_breaking(self):
        base = _doc({"/a": {"post": _op(request=_json_body({
            "type": "object", "properties": {"role": {"type": "string", "enum": ["admin"]}}}))}})
        cand = _doc({"/a": {"post": _op(request=_json_body({
            "type": "object", "properties": {"role": {"type": "string", "enum": ["admin", "user"]}}}))}})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("enum_widened", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_request_enum_removed_altogether_is_not_breaking(self):
        base = _doc({"/a": {"post": _op(request=_json_body({
            "type": "object", "properties": {"role": {"type": "string", "enum": ["admin"]}}}))}})
        cand = _doc({"/a": {"post": _op(request=_json_body({
            "type": "object", "properties": {"role": {"type": "string"}}}))}})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("enum_widened", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_enum_added_to_request_field_without_enum_is_breaking(self):
        base = _doc({"/a": {"post": _op(request=_json_body({
            "type": "object", "properties": {"role": {"type": "string"}}}))}})
        cand = _doc({"/a": {"post": _op(request=_json_body({
            "type": "object", "properties": {"role": {"type": "string", "enum": ["admin"]}}}))}})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("enum_narrowed", True)])

    def test_request_enum_value_removed_is_breaking(self):
        base = _doc({"/a": {"post": _op(request=_json_body({
            "type": "object", "properties": {"role": {"type": "string", "enum": ["admin", "user"]}}}))}})
        cand = _doc({"/a": {"post": _op(request=_json_body({
            "type": "object", "properties": {"role": {"type": "string", "enum": ["admin"]}}}))}})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("enum_narrowed", True)])


class TestResponses(unittest.TestCase):
    def test_removed_response_property_is_breaking(self):
        base = _doc({"/a": {"get": _op({"200": _response({"type": "object", "properties": {
            "id": {"type": "string"}, "name": {"type": "string"}}})})}})
        cand = _doc({"/a": {"get": _op({"200": _response({"type": "object", "properties": {
            "id": {"type": "string"}}})})}})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("response_property_removed", True)])
        self.assertTrue(report.has_breaking_changes)

    def test_added_response_property_is_not_breaking(self):
        base = _doc({"/a": {"get": _op({"200": _response({"type": "object", "properties": {
            "id": {"type": "string"}}})})}})
        cand = _doc({"/a": {"get": _op({"200": _response({"type": "object", "properties": {
            "id": {"type": "string"}, "name": {"type": "string"}}})})}})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("response_property_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_response_enum_narrowed_is_breaking(self):
        base = _doc({"/a": {"get": _op({"200": _response({"type": "string", "enum": ["a", "b"]})})}})
        cand = _doc({"/a": {"get": _op({"200": _response({"type": "string", "enum": ["a"]})})}})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("enum_narrowed", True)])

    def test_response_enum_widened_is_not_breaking(self):
        base = _doc({"/a": {"get": _op({"200": _response({"type": "string", "enum": ["a"]})})}})
        cand = _doc({"/a": {"get": _op({"200": _response({"type": "string", "enum": ["a", "b"]})})}})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("enum_widened", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_response_field_becoming_optional_is_not_reported(self):
        base = _doc({"/a": {"get": _op({"200": _response({"type": "object", "properties": {
            "id": {"type": "string"}}, "required": ["id"]})})}})
        cand = _doc({"/a": {"get": _op({"200": _response({"type": "object", "properties": {
            "id": {"type": "string"}}})})}})
        self.assertEqual(compare_openapi(base, cand).changes, ())


class TestSchemaTypesAndNesting(unittest.TestCase):
    def test_type_change_is_breaking(self):
        base = _doc({"/a": {"post": _op(request=_json_body({
            "type": "object", "properties": {"age": {"type": "integer"}}}))}})
        cand = _doc({"/a": {"post": _op(request=_json_body({
            "type": "object", "properties": {"age": {"type": "string"}}}))}})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("type_changed", True)])
        self.assertEqual(report.changes[0].target,
                         "requestBody.content[application/json].schema.properties[age]")

    def test_nested_request_field_required_is_breaking(self):
        def body(required):
            address = {"type": "object", "properties": {"zip": {"type": "string"}}}
            if required:
                address["required"] = ["zip"]
            return _json_body({"type": "object", "properties": {"address": address}})

        report = compare_openapi(_doc({"/a": {"post": _op(request=body(False))}}),
                                 _doc({"/a": {"post": _op(request=body(True))}}))
        self.assertEqual(_kinds(report), [("request_field_required", True)])
        self.assertIn("properties[address].properties[zip]", report.changes[0].target)

    def test_nested_array_item_response_property_removed_is_breaking(self):
        def body(item_props):
            return _response({"type": "array", "items": {"type": "object", "properties": item_props}})

        base = _doc({"/a": {"get": _op({"200": body({"id": {"type": "string"}, "tag": {"type": "string"}})})}})
        cand = _doc({"/a": {"get": _op({"200": body({"id": {"type": "string"}})})}})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("response_property_removed", True)])
        self.assertIn("items.properties[tag]", report.changes[0].target)

    def test_nested_schema_ref_is_resolved_and_recursion_terminates(self):
        node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        components = {"schemas": {"Node": node}}
        base = _doc({"/a": {"get": _op({"200": _response({"$ref": "#/components/schemas/Node"})})}},
                    components)
        cand_node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}},
                     "required": ["child"]}
        cand = _doc({"/a": {"get": _op({"200": _response({"$ref": "#/components/schemas/Node"})})}},
                    {"schemas": {"Node": cand_node}})
        report = compare_openapi(base, cand)
        self.assertEqual(report.changes, ())


class TestDeterminism(unittest.TestCase):
    def test_changes_are_sorted_and_stable(self):
        base = _doc({
            "/b": {"get": _op()},
            "/a": {"delete": _op(), "get": _op({"200": {"description": "ok"}, "404": {"description": "x"}})},
        })
        cand = _doc({"/a": {"get": _op()}})
        first = compare_openapi(base, cand).changes
        second = compare_openapi(base, cand).changes
        self.assertEqual(first, second)
        self.assertEqual([c.path for c in first], ["/a", "/a", "/b"])
        self.assertEqual([c.kind for c in first],
                         ["operation_removed", "response_removed", "path_removed"])
        self.assertEqual(first, tuple(sorted(first, key=OpenApiChange.sort_key)))

    def test_gate_verdict_reflects_breaking_changes_only(self):
        base = _doc({"/a": {"get": _op()}})
        cand = _doc({"/a": {"get": _op()}, "/b": {"get": _op()}})
        report = compare_openapi(base, cand)
        self.assertIs(report.has_breaking_changes, False)
        self.assertEqual(report.breaking_changes, ())
        report = compare_openapi(cand, base)
        self.assertIs(report.has_breaking_changes, True)
        self.assertEqual(len(report.breaking_changes), 1)


if __name__ == "__main__":
    unittest.main()
