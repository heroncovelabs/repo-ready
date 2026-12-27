import copy
import json
import unittest

from repo_ready.openapi_diff_d27o9b_026 import (
    BREAKING_KINDS,
    NON_BREAKING_KINDS,
    OpenApiChange,
    OpenApiDiffReport,
    compare_openapi_specs,
)


def _doc(paths=None, components=None):
    doc = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths or {}}
    if components is not None:
        doc["components"] = components
    return doc


def _op(
    *,
    params=None,
    body=None,
    body_required=None,
    responses=None,
):
    op = {"responses": responses if responses is not None else {"200": _ok({"type": "object"})}}
    if params is not None:
        op["parameters"] = params
    if body is not None:
        req = {"content": {"application/json": {"schema": body}}}
        if body_required is not None:
            req["required"] = body_required
        op["requestBody"] = req
    return op


def _ok(schema):
    return {"description": "ok", "content": {"application/json": {"schema": schema}}}


def _spec(method="get", op=None, path="/items"):
    return _doc({path: {method: op if op is not None else _op()}})


def _kinds(report):
    return [(c.kind, c.breaking) for c in report.changes]


def _single(report, kind):
    matches = [c for c in report.changes if c.kind == kind]
    assert len(matches) == 1, report.changes
    return matches[0]


class TestPathsAndMethods(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        base = _doc({"/a": {"get": _op()}, "/b": {"get": _op()}})
        cand = _doc({"/a": {"get": _op()}})
        report = compare_openapi_specs(base, cand)
        change = _single(report, "path_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.path, "/b")
        self.assertIsNone(change.method)
        self.assertTrue(report.has_breaking_changes)

    def test_added_path_is_non_breaking(self):
        base = _doc({"/a": {"get": _op()}})
        cand = _doc({"/a": {"get": _op()}, "/b": {"get": _op()}})
        report = compare_openapi_specs(base, cand)
        change = _single(report, "path_added")
        self.assertFalse(change.breaking)
        self.assertFalse(report.has_breaking_changes)

    def test_removed_method_is_breaking(self):
        base = _doc({"/a": {"get": _op(), "delete": _op()}})
        cand = _doc({"/a": {"get": _op()}})
        report = compare_openapi_specs(base, cand)
        change = _single(report, "operation_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.method, "delete")

    def test_added_method_is_non_breaking(self):
        base = _doc({"/a": {"get": _op()}})
        cand = _doc({"/a": {"get": _op(), "post": _op()}})
        report = compare_openapi_specs(base, cand)
        change = _single(report, "operation_added")
        self.assertFalse(change.breaking)
        self.assertEqual(change.method, "post")
        self.assertFalse(report.has_breaking_changes)


class TestResponses(unittest.TestCase):
    def test_removed_status_code_is_breaking(self):
        base = _spec(op=_op(responses={"200": _ok({"type": "object"}), "404": {"description": "nf"}}))
        cand = _spec(op=_op(responses={"200": _ok({"type": "object"})}))
        change = _single(compare_openapi_specs(base, cand), "response_status_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.status, "404")

    def test_added_status_code_is_non_breaking(self):
        base = _spec(op=_op(responses={"200": _ok({"type": "object"})}))
        cand = _spec(op=_op(responses={"200": _ok({"type": "object"}), "409": {"description": "c"}}))
        report = compare_openapi_specs(base, cand)
        change = _single(report, "response_status_added")
        self.assertFalse(change.breaking)
        self.assertEqual(change.status, "409")
        self.assertFalse(report.has_breaking_changes)

    def test_removed_response_property_is_breaking(self):
        base = _spec(op=_op(responses={"200": _ok({"type": "object", "properties": {"id": {"type": "integer"}, "name": {"type": "string"}}})}))
        cand = _spec(op=_op(responses={"200": _ok({"type": "object", "properties": {"id": {"type": "integer"}}})}))
        change = _single(compare_openapi_specs(base, cand), "response_property_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.field, "name")
        self.assertEqual(change.status, "200")

    def test_added_response_property_is_non_breaking(self):
        base = _spec(op=_op(responses={"200": _ok({"type": "object", "properties": {"id": {"type": "integer"}}})}))
        cand = _spec(op=_op(responses={"200": _ok({"type": "object", "properties": {"id": {"type": "integer"}, "extra": {"type": "string"}}})}))
        report = compare_openapi_specs(base, cand)
        change = _single(report, "response_property_added")
        self.assertFalse(change.breaking)
        self.assertEqual(change.field, "extra")
        self.assertFalse(report.has_breaking_changes)

    def test_response_property_becoming_optional_is_breaking(self):
        props = {"id": {"type": "integer"}}
        base = _spec(op=_op(responses={"200": _ok({"type": "object", "properties": props, "required": ["id"]})}))
        cand = _spec(op=_op(responses={"200": _ok({"type": "object", "properties": props})}))
        change = _single(compare_openapi_specs(base, cand), "response_property_became_optional")
        self.assertTrue(change.breaking)

    def test_response_property_becoming_required_is_non_breaking(self):
        props = {"id": {"type": "integer"}}
        base = _spec(op=_op(responses={"200": _ok({"type": "object", "properties": props})}))
        cand = _spec(op=_op(responses={"200": _ok({"type": "object", "properties": props, "required": ["id"]})}))
        change = _single(compare_openapi_specs(base, cand), "response_property_became_required")
        self.assertFalse(change.breaking)

    def test_removed_response_media_type_is_breaking(self):
        base = _doc({"/items": {"get": _op(responses={"200": {"description": "ok", "content": {
            "application/json": {"schema": {"type": "object"}},
            "application/xml": {"schema": {"type": "object"}},
        }}})}})
        cand = _spec(op=_op(responses={"200": _ok({"type": "object"})}))
        change = _single(compare_openapi_specs(base, cand), "response_media_type_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.media_type, "application/xml")


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        base = _spec(op=_op(params=[{"name": "q", "in": "query", "schema": {"type": "string"}}]))
        cand = _spec(op=_op(params=[
            {"name": "q", "in": "query", "schema": {"type": "string"}},
            {"name": "limit", "in": "query", "required": True, "schema": {"type": "integer"}},
        ]))
        report = compare_openapi_specs(base, cand)
        change = _single(report, "parameter_required_added")
        self.assertTrue(change.breaking)
        self.assertEqual((change.location, change.name), ("query", "limit"))
        self.assertTrue(report.has_breaking_changes)

    def test_optional_parameter_that_became_required_is_breaking(self):
        base = _spec(op=_op(params=[{"name": "q", "in": "query", "schema": {"type": "string"}}]))
        cand = _spec(op=_op(params=[{"name": "q", "in": "query", "required": True, "schema": {"type": "string"}}]))
        change = _single(compare_openapi_specs(base, cand), "parameter_required_added")
        self.assertTrue(change.breaking)
        self.assertEqual(change.name, "q")

    def test_new_optional_parameter_is_non_breaking(self):
        base = _spec(op=_op(params=[]))
        cand = _spec(op=_op(params=[{"name": "q", "in": "query", "schema": {"type": "string"}}]))
        report = compare_openapi_specs(base, cand)
        self.assertFalse(_single(report, "parameter_added").breaking)
        self.assertFalse(report.has_breaking_changes)

    def test_parameter_that_became_optional_is_non_breaking(self):
        base = _spec(op=_op(params=[{"name": "q", "in": "query", "required": True, "schema": {"type": "string"}}]))
        cand = _spec(op=_op(params=[{"name": "q", "in": "query", "schema": {"type": "string"}}]))
        change = _single(compare_openapi_specs(base, cand), "parameter_became_optional")
        self.assertFalse(change.breaking)

    def test_removed_parameter_is_non_breaking(self):
        base = _spec(op=_op(params=[{"name": "q", "in": "query", "schema": {"type": "string"}}]))
        cand = _spec(op=_op(params=[]))
        change = _single(compare_openapi_specs(base, cand), "parameter_removed")
        self.assertFalse(change.breaking)

    def test_path_level_parameter_is_inherited_by_operations(self):
        base = _doc({"/items/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
            "get": _op(),
        }})
        cand = _doc({"/items/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
            "get": _op(),
        }})
        self.assertEqual(compare_openapi_specs(base, cand).changes, ())

    def test_parameter_ref_is_resolved(self):
        components = {"parameters": {"Limit": {"name": "limit", "in": "query", "schema": {"type": "integer"}}}}
        base = _doc({"/a": {"get": _op(params=[{"$ref": "#/components/parameters/Limit"}])}}, components)
        cand_components = copy.deepcopy(components)
        cand_components["parameters"]["Limit"]["required"] = True
        cand = _doc({"/a": {"get": _op(params=[{"$ref": "#/components/parameters/Limit"}])}}, cand_components)
        change = _single(compare_openapi_specs(base, cand), "parameter_required_added")
        self.assertTrue(change.breaking)
        self.assertEqual(change.name, "limit")

    def test_parameter_enum_added_where_none_is_breaking(self):
        base = _spec(op=_op(params=[{"name": "sort", "in": "query", "schema": {"type": "string"}}]))
        cand = _spec(op=_op(params=[{"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc", "desc"]}}]))
        change = _single(compare_openapi_specs(base, cand), "enum_narrowed")
        self.assertTrue(change.breaking)
        self.assertEqual((change.location, change.name), ("query", "sort"))

    def test_parameter_type_change_is_breaking(self):
        base = _spec(op=_op(params=[{"name": "n", "in": "query", "schema": {"type": "integer"}}]))
        cand = _spec(op=_op(params=[{"name": "n", "in": "query", "schema": {"type": "string"}}]))
        change = _single(compare_openapi_specs(base, cand), "type_changed")
        self.assertTrue(change.breaking)


class TestRequestBody(unittest.TestCase):
    def test_request_body_becoming_required_is_breaking(self):
        schema = {"type": "object"}
        base = _spec(op=_op(body=schema, body_required=False), method="post")
        cand = _spec(op=_op(body=schema, body_required=True), method="post")
        change = _single(compare_openapi_specs(base, cand), "request_body_required_added")
        self.assertTrue(change.breaking)
        self.assertEqual(change.method, "post")

    def test_new_required_request_body_is_breaking(self):
        base = _spec(op=_op(), method="post")
        cand = _spec(op=_op(body={"type": "object"}, body_required=True), method="post")
        self.assertTrue(_single(compare_openapi_specs(base, cand), "request_body_required_added").breaking)

    def test_new_optional_request_body_is_non_breaking(self):
        base = _spec(op=_op(), method="post")
        cand = _spec(op=_op(body={"type": "object"}), method="post")
        self.assertFalse(_single(compare_openapi_specs(base, cand), "request_body_added").breaking)

    def test_request_body_becoming_optional_is_non_breaking(self):
        schema = {"type": "object"}
        base = _spec(op=_op(body=schema, body_required=True), method="post")
        cand = _spec(op=_op(body=schema, body_required=False), method="post")
        self.assertFalse(_single(compare_openapi_specs(base, cand), "request_body_became_optional").breaking)

    def test_removed_request_body_is_non_breaking(self):
        base = _spec(op=_op(body={"type": "object"}), method="post")
        cand = _spec(op=_op(), method="post")
        self.assertFalse(_single(compare_openapi_specs(base, cand), "request_body_removed").breaking)

    def test_removed_request_media_type_is_breaking(self):
        base = _doc({"/items": {"post": {
            "requestBody": {"content": {
                "application/json": {"schema": {"type": "object"}},
                "application/xml": {"schema": {"type": "object"}},
            }},
            "responses": {"200": _ok({"type": "object"})},
        }}})
        cand = _spec(op=_op(body={"type": "object"}), method="post")
        change = _single(compare_openapi_specs(base, cand), "request_media_type_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.media_type, "application/xml")

    def test_added_request_media_type_is_non_breaking(self):
        base = _spec(op=_op(body={"type": "object"}), method="post")
        cand = _doc({"/items": {"post": {
            "requestBody": {"content": {
                "application/json": {"schema": {"type": "object"}},
                "application/xml": {"schema": {"type": "object"}},
            }},
            "responses": {"200": _ok({"type": "object"})},
        }}})
        self.assertFalse(_single(compare_openapi_specs(base, cand), "request_media_type_added").breaking)


class TestRequestSchemaFields(unittest.TestCase):
    def _body(self, props, required=None):
        schema = {"type": "object", "properties": props}
        if required is not None:
            schema["required"] = required
        return schema

    def test_newly_required_request_field_is_breaking(self):
        props = {"name": {"type": "string"}}
        base = _spec(op=_op(body=self._body(props, [])), method="post")
        cand = _spec(op=_op(body=self._body(props, ["name"])), method="post")
        change = _single(compare_openapi_specs(base, cand), "request_field_required_added")
        self.assertTrue(change.breaking)
        self.assertEqual(change.field, "name")

    def test_new_required_request_field_is_breaking(self):
        base = _spec(op=_op(body=self._body({"name": {"type": "string"}})), method="post")
        cand = _spec(op=_op(body=self._body({"name": {"type": "string"}, "email": {"type": "string"}}, ["email"])), method="post")
        change = _single(compare_openapi_specs(base, cand), "request_field_required_added")
        self.assertTrue(change.breaking)
        self.assertEqual(change.field, "email")

    def test_additive_optional_request_field_is_non_breaking(self):
        base = _spec(op=_op(body=self._body({"name": {"type": "string"}})), method="post")
        cand = _spec(op=_op(body=self._body({"name": {"type": "string"}, "nick": {"type": "string"}})), method="post")
        report = compare_openapi_specs(base, cand)
        change = _single(report, "request_field_added")
        self.assertFalse(change.breaking)
        self.assertEqual(change.field, "nick")
        self.assertFalse(report.has_breaking_changes)

    def test_request_field_that_became_optional_is_non_breaking(self):
        props = {"name": {"type": "string"}}
        base = _spec(op=_op(body=self._body(props, ["name"])), method="post")
        cand = _spec(op=_op(body=self._body(props, [])), method="post")
        change = _single(compare_openapi_specs(base, cand), "request_field_became_optional")
        self.assertFalse(change.breaking)

    def test_removed_request_field_is_non_breaking(self):
        base = _spec(op=_op(body=self._body({"name": {"type": "string"}, "nick": {"type": "string"}})), method="post")
        cand = _spec(op=_op(body=self._body({"name": {"type": "string"}})), method="post")
        change = _single(compare_openapi_specs(base, cand), "request_field_removed")
        self.assertFalse(change.breaking)
        self.assertEqual(change.field, "nick")

    def test_request_field_type_change_is_breaking(self):
        base = _spec(op=_op(body=self._body({"age": {"type": "integer"}})), method="post")
        cand = _spec(op=_op(body=self._body({"age": {"type": "string"}})), method="post")
        change = _single(compare_openapi_specs(base, cand), "type_changed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.field, "age")

    def test_response_type_change_is_breaking(self):
        base = _spec(op=_op(responses={"200": _ok({"type": "integer"})}))
        cand = _spec(op=_op(responses={"200": _ok({"type": "string"})}))
        change = _single(compare_openapi_specs(base, cand), "type_changed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.status, "200")

    def test_dropped_type_is_non_breaking(self):
        base = _spec(op=_op(body=self._body({"age": {"type": "integer"}})), method="post")
        cand = _spec(op=_op(body=self._body({"age": {}})), method="post")
        change = _single(compare_openapi_specs(base, cand), "type_relaxed")
        self.assertFalse(change.breaking)


class TestEnums(unittest.TestCase):
    def _field_spec(self, schema, side="request"):
        if side == "request":
            return _spec(op=_op(body={"type": "object", "properties": {"color": schema}}), method="post")
        return _spec(op=_op(responses={"200": _ok({"type": "object", "properties": {"color": schema}})}))

    def _compare(self, before, after, side="request"):
        return compare_openapi_specs(self._field_spec(before, side), self._field_spec(after, side))

    def test_request_enum_value_removed_is_breaking(self):
        report = self._compare({"type": "string", "enum": ["red", "green"]}, {"type": "string", "enum": ["red"]})
        change = _single(report, "enum_narrowed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.field, "color")

    def test_request_enum_value_added_is_non_breaking(self):
        report = self._compare({"type": "string", "enum": ["red"]}, {"type": "string", "enum": ["red", "blue"]})
        change = _single(report, "enum_widened")
        self.assertFalse(change.breaking)
        self.assertFalse(report.has_breaking_changes)

    def test_request_enum_added_where_none_is_breaking(self):
        change = _single(self._compare({"type": "string"}, {"type": "string", "enum": ["red"]}), "enum_narrowed")
        self.assertTrue(change.breaking)

    def test_request_enum_removed_is_non_breaking(self):
        change = _single(self._compare({"type": "string", "enum": ["red"]}, {"type": "string"}), "enum_widened")
        self.assertFalse(change.breaking)

    def test_response_enum_value_removed_is_breaking(self):
        report = self._compare({"type": "string", "enum": ["red", "green"]}, {"type": "string", "enum": ["red"]}, side="response")
        change = _single(report, "enum_narrowed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.status, "200")

    def test_response_enum_value_added_is_non_breaking(self):
        report = self._compare({"type": "string", "enum": ["red"]}, {"type": "string", "enum": ["red", "blue"]}, side="response")
        self.assertFalse(_single(report, "enum_widened").breaking)

    def test_response_enum_added_where_none_is_breaking(self):
        report = self._compare({"type": "string"}, {"type": "string", "enum": ["red"]}, side="response")
        self.assertTrue(_single(report, "enum_narrowed").breaking)

    def test_response_enum_removed_is_non_breaking(self):
        report = self._compare({"type": "string", "enum": ["red"]}, {"type": "string"}, side="response")
        self.assertFalse(_single(report, "enum_widened").breaking)

    def test_enum_values_reordered_is_no_change(self):
        report = self._compare({"type": "string", "enum": ["a", "b"]}, {"type": "string", "enum": ["b", "a"]})
        self.assertEqual(report.changes, ())


class TestNestedSchemas(unittest.TestCase):
    def _address_spec(self, address_schema, side="request"):
        schema = {"type": "object", "properties": {"address": address_schema}}
        if side == "request":
            return _spec(op=_op(body=schema), method="post")
        return _spec(op=_op(responses={"200": _ok(schema)}))

    def test_nested_required_field_added_is_breaking(self):
        base = self._address_spec({"type": "object", "properties": {"zip": {"type": "string"}}})
        cand = self._address_spec({
            "type": "object",
            "properties": {"zip": {"type": "string"}, "country": {"type": "string"}},
            "required": ["country"],
        })
        report = compare_openapi_specs(base, cand)
        change = _single(report, "request_field_required_added")
        self.assertTrue(change.breaking)
        self.assertEqual(change.field, "address.country")

    def test_nested_type_change_is_breaking(self):
        base = self._address_spec({"type": "object", "properties": {"zip": {"type": "string"}}})
        cand = self._address_spec({"type": "object", "properties": {"zip": {"type": "integer"}}})
        change = _single(compare_openapi_specs(base, cand), "type_changed")
        self.assertEqual(change.field, "address.zip")

    def test_nested_enum_narrowed_in_response_is_breaking(self):
        base = self._address_spec({"type": "object", "properties": {"kind": {"type": "string", "enum": ["a", "b"]}}}, side="response")
        cand = self._address_spec({"type": "object", "properties": {"kind": {"type": "string", "enum": ["a"]}}}, side="response")
        change = _single(compare_openapi_specs(base, cand), "enum_narrowed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.field, "address.kind")

    def test_nested_removed_response_property_is_breaking(self):
        base = self._address_spec({"type": "object", "properties": {"zip": {"type": "string"}, "city": {"type": "string"}}}, side="response")
        cand = self._address_spec({"type": "object", "properties": {"zip": {"type": "string"}}}, side="response")
        change = _single(compare_openapi_specs(base, cand), "response_property_removed")
        self.assertEqual(change.field, "address.city")

    def test_array_items_are_compared(self):
        def spec(items):
            return _spec(op=_op(body={"type": "object", "properties": {"tags": {"type": "array", "items": items}}}), method="post")
        base = spec({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = spec({"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]})
        change = _single(compare_openapi_specs(base, cand), "request_field_required_added")
        self.assertEqual(change.field, "tags[].name")

    def test_schema_ref_is_resolved(self):
        components = {"schemas": {"Address": {"type": "object", "properties": {"zip": {"type": "string"}}}}}
        base = _doc({"/a": {"post": _op(body={"$ref": "#/components/schemas/Address"})}}, components)
        cand_components = copy.deepcopy(components)
        cand_components["schemas"]["Address"]["properties"]["zip"] = {"type": "integer"}
        cand = _doc({"/a": {"post": _op(body={"$ref": "#/components/schemas/Address"})}}, cand_components)
        change = _single(compare_openapi_specs(base, cand), "type_changed")
        self.assertEqual(change.field, "zip")

    def test_recursive_schema_terminates(self):
        components = {"schemas": {"Node": {"type": "object", "properties": {
            "value": {"type": "string"},
            "children": {"type": "array", "items": {"$ref": "#/components/schemas/Node"}},
        }}}}
        base = _doc({"/a": {"post": _op(body={"$ref": "#/components/schemas/Node"})}}, components)
        cand_components = copy.deepcopy(components)
        cand_components["schemas"]["Node"]["properties"]["value"] = {"type": "integer"}
        cand = _doc({"/a": {"post": _op(body={"$ref": "#/components/schemas/Node"})}}, cand_components)
        change = _single(compare_openapi_specs(base, cand), "type_changed")
        self.assertEqual(change.field, "value")

    def test_unresolvable_ref_raises(self):
        base = _doc({"/a": {"post": _op(body={"$ref": "#/components/schemas/Missing"})}})
        with self.assertRaises(ValueError):
            compare_openapi_specs(base, base)


class TestReportContract(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        doc = _doc({"/a": {"get": _op(params=[{"name": "q", "in": "query", "schema": {"type": "string"}}])}})
        report = compare_openapi_specs(doc, copy.deepcopy(doc))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)
        self.assertIsInstance(report, OpenApiDiffReport)

    def test_changes_are_sorted_and_deterministic(self):
        base = _doc({
            "/b": {"get": _op(), "delete": _op()},
            "/a": {"get": _op(), "post": _op()},
        })
        cand = _doc({"/b": {"get": _op()}})
        first = compare_openapi_specs(base, cand)
        second = compare_openapi_specs(copy.deepcopy(base), copy.deepcopy(cand))
        self.assertEqual(first.changes, second.changes)
        self.assertEqual(
            [(c.path, c.method, c.kind) for c in first.changes],
            [
                ("/a", None, "path_removed"),
                ("/b", "delete", "operation_removed"),
            ],
        )

    def test_changes_are_returned_in_sorted_order_regardless_of_input_order(self):
        base = _doc({"/z": {"get": _op()}, "/m": {"get": _op()}})
        cand = _doc({})
        report = compare_openapi_specs(base, cand)
        self.assertEqual([c.path for c in report.changes], ["/m", "/z"])

    def test_breaking_changes_property_filters_gate(self):
        base = _doc({"/a": {"get": _op()}, "/b": {"get": _op()}})
        cand = _doc({"/a": {"get": _op()}, "/c": {"get": _op()}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual([c.path for c in report.breaking_changes], ["/b"])
        self.assertTrue(report.has_breaking_changes)

    def test_json_text_input_is_accepted(self):
        base = _doc({"/a": {"get": _op()}})
        cand = _doc({})
        report = compare_openapi_specs(json.dumps(base), json.dumps(cand))
        self.assertTrue(report.has_breaking_changes)

    def test_non_mapping_input_raises(self):
        with self.assertRaises(TypeError):
            compare_openapi_specs([], _doc())

    def test_change_records_are_frozen(self):
        report = compare_openapi_specs(_doc({"/a": {"get": _op()}}), _doc({}))
        change = report.changes[0]
        self.assertIsInstance(change, OpenApiChange)
        with self.assertRaises(Exception):
            change.breaking = False  # type: ignore[misc]

    def test_every_change_kind_is_classified_once(self):
        self.assertFalse(BREAKING_KINDS & NON_BREAKING_KINDS)


if __name__ == "__main__":
    unittest.main()
