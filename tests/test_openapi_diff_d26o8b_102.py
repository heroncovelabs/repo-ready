import copy
import unittest

from repo_ready.openapi_diff_d26o8b_102 import (
    OpenApiChange,
    OpenApiDiffReport,
    compare_openapi_specs,
)


def _doc(paths=None, components=None):
    doc = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths or {}}
    if components is not None:
        doc["components"] = components
    return doc


def _get(params=None, responses=None):
    op = {"responses": responses or {"200": {"description": "ok"}}}
    if params is not None:
        op["parameters"] = params
    return {"get": op}


def _post_body(schema, required=None):
    body = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        body["required"] = required
    return {"post": {"requestBody": body, "responses": {"201": {"description": "ok"}}}}


def _kinds(report):
    return [(c.kind, c.breaking) for c in report.changes]


class TestPathsAndMethods(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        spec = _doc({"/pets": _get()})
        report = compare_openapi_specs(spec, copy.deepcopy(spec))
        self.assertEqual(report.changes, [])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_path_is_breaking(self):
        base = _doc({"/pets": _get(), "/owners": _get()})
        cand = _doc({"/pets": _get()})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(len(report.changes), 1)
        change = report.changes[0]
        self.assertEqual(change.kind, "path_removed")
        self.assertEqual(change.path, "/owners")
        self.assertTrue(change.breaking)
        self.assertTrue(report.has_breaking_changes)

    def test_added_path_is_not_breaking(self):
        report = compare_openapi_specs(_doc({"/pets": _get()}),
                                       _doc({"/pets": _get(), "/owners": _get()}))
        self.assertEqual(_kinds(report), [("path_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_method_is_breaking_and_added_method_is_not(self):
        base = _doc({"/pets": {"get": {"responses": {"200": {"description": "ok"}}},
                               "delete": {"responses": {"204": {"description": "ok"}}}}})
        cand = _doc({"/pets": {"get": {"responses": {"200": {"description": "ok"}}},
                               "put": {"responses": {"204": {"description": "ok"}}}}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(
            [(c.kind, c.method, c.breaking) for c in report.changes],
            [("operation_removed", "delete", True), ("operation_added", "put", False)],
        )

    def test_removed_response_status_is_breaking(self):
        base = _doc({"/pets": _get(responses={"200": {"description": "ok"},
                                              "404": {"description": "missing"}})})
        cand = _doc({"/pets": _get(responses={"200": {"description": "ok"}})})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("response_removed", True)])
        self.assertEqual(report.changes[0].location, "responses.404")

    def test_added_response_status_is_not_breaking(self):
        base = _doc({"/pets": _get()})
        cand = _doc({"/pets": _get(responses={"200": {"description": "ok"},
                                              "500": {"description": "err"}})})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("response_added", False)])
        self.assertFalse(report.has_breaking_changes)


class TestParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        base = _doc({"/pets": _get()})
        cand = _doc({"/pets": _get(params=[{"name": "owner", "in": "query", "required": True,
                                            "schema": {"type": "string"}}])})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("required_parameter_added", True)])
        self.assertEqual(report.changes[0].location, "parameters.query.owner")

    def test_new_optional_parameter_is_not_breaking(self):
        base = _doc({"/pets": _get()})
        cand = _doc({"/pets": _get(params=[{"name": "limit", "in": "query",
                                            "schema": {"type": "integer"}}])})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("parameter_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_optional_parameter_made_required_is_breaking(self):
        base = _doc({"/pets": _get(params=[{"name": "limit", "in": "query"}])})
        cand = _doc({"/pets": _get(params=[{"name": "limit", "in": "query", "required": True}])})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("required_parameter_added", True)])

    def test_required_parameter_made_optional_is_not_breaking(self):
        base = _doc({"/pets": _get(params=[{"name": "limit", "in": "query", "required": True}])})
        cand = _doc({"/pets": _get(params=[{"name": "limit", "in": "query"}])})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("parameter_made_optional", False)])

    def test_removed_parameter_is_not_breaking(self):
        base = _doc({"/pets": _get(params=[{"name": "limit", "in": "query"}])})
        report = compare_openapi_specs(base, _doc({"/pets": _get()}))
        self.assertEqual(_kinds(report), [("parameter_removed", False)])

    def test_path_parameter_is_always_required(self):
        base = _doc({"/pets/{id}": _get()})
        cand = _doc({"/pets/{id}": _get(params=[{"name": "id", "in": "path",
                                                 "schema": {"type": "string"}}])})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("required_parameter_added", True)])

    def test_path_level_parameters_are_inherited_and_overridden(self):
        base = _doc({"/pets": {
            "parameters": [{"name": "limit", "in": "query", "required": True}],
            "get": {"responses": {"200": {"description": "ok"}}},
        }})
        cand = _doc({"/pets": {
            "parameters": [{"name": "limit", "in": "query", "required": True}],
            "get": {"responses": {"200": {"description": "ok"}},
                    "parameters": [{"name": "limit", "in": "query", "required": False}]},
        }})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("parameter_made_optional", False)])

    def test_parameter_ref_is_resolved(self):
        components = {"parameters": {"Limit": {"name": "limit", "in": "query",
                                               "required": True}}}
        base = _doc({"/pets": _get()}, components)
        cand = _doc({"/pets": _get(params=[{"$ref": "#/components/parameters/Limit"}])},
                    components)
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("required_parameter_added", True)])


class TestRequestBodySchemas(unittest.TestCase):
    def test_new_required_request_field_is_breaking(self):
        base = _doc({"/pets": _post_body({"type": "object",
                                          "properties": {"name": {"type": "string"}}})})
        cand = _doc({"/pets": _post_body({"type": "object",
                                          "properties": {"name": {"type": "string"},
                                                         "tag": {"type": "string"}},
                                          "required": ["tag"]})})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("required_request_field", True)])
        self.assertEqual(report.changes[0].location, "requestBody.application/json.tag")

    def test_existing_optional_field_made_required_is_breaking(self):
        base = _doc({"/pets": _post_body({"type": "object",
                                          "properties": {"name": {"type": "string"}}})})
        cand = _doc({"/pets": _post_body({"type": "object",
                                          "properties": {"name": {"type": "string"}},
                                          "required": ["name"]})})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("required_request_field", True)])

    def test_additive_optional_request_field_is_not_breaking(self):
        base = _doc({"/pets": _post_body({"type": "object",
                                          "properties": {"name": {"type": "string"}}})})
        cand = _doc({"/pets": _post_body({"type": "object",
                                          "properties": {"name": {"type": "string"},
                                                         "age": {"type": "integer"}}})})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("request_field_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_new_required_request_body_is_breaking(self):
        base = _doc({"/pets": _post_body({"type": "object"})})
        cand = _doc({"/pets": _post_body({"type": "object"}, required=True)})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("request_body_required_added", True)])

    def test_request_field_removed_is_not_breaking(self):
        base = _doc({"/pets": _post_body({"type": "object",
                                          "properties": {"name": {"type": "string"},
                                                         "age": {"type": "integer"}}})})
        cand = _doc({"/pets": _post_body({"type": "object",
                                          "properties": {"name": {"type": "string"}}})})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("request_field_removed", False)])

    def test_enum_narrowed_in_request_is_breaking(self):
        base = _doc({"/pets": _post_body({"type": "object", "properties": {
            "size": {"type": "string", "enum": ["S", "M", "L"]}}})})
        cand = _doc({"/pets": _post_body({"type": "object", "properties": {
            "size": {"type": "string", "enum": ["S", "M"]}}})})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("enum_narrowed", True)])
        self.assertIn('"L"', report.changes[0].detail)

    def test_enum_widened_is_not_breaking(self):
        base = _doc({"/pets": _post_body({"type": "object", "properties": {
            "size": {"type": "string", "enum": ["S"]}}})})
        cand = _doc({"/pets": _post_body({"type": "object", "properties": {
            "size": {"type": "string", "enum": ["S", "M"]}}})})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("enum_widened", False)])

    def test_enum_introduced_and_dropped(self):
        plain = _doc({"/pets": _post_body({"type": "object", "properties": {
            "size": {"type": "string"}}})})
        enumed = _doc({"/pets": _post_body({"type": "object", "properties": {
            "size": {"type": "string", "enum": ["S"]}}})})
        self.assertEqual(_kinds(compare_openapi_specs(plain, enumed)),
                         [("enum_narrowed", True)])
        self.assertEqual(_kinds(compare_openapi_specs(enumed, plain)),
                         [("enum_widened", False)])

    def test_type_change_is_breaking(self):
        base = _doc({"/pets": _post_body({"type": "object", "properties": {
            "age": {"type": "integer"}}})})
        cand = _doc({"/pets": _post_body({"type": "object", "properties": {
            "age": {"type": "string"}}})})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("type_changed", True)])


class TestResponseSchemas(unittest.TestCase):
    @staticmethod
    def _response(schema):
        return _doc({"/pets": {"get": {"responses": {"200": {
            "description": "ok",
            "content": {"application/json": {"schema": schema}},
        }}}}})

    def test_removed_response_property_is_breaking(self):
        base = self._response({"type": "object", "properties": {
            "id": {"type": "integer"}, "name": {"type": "string"}}})
        cand = self._response({"type": "object", "properties": {
            "id": {"type": "integer"}}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("response_field_removed", True)])
        self.assertEqual(report.changes[0].location,
                         "responses.200.application/json.name")

    def test_added_response_property_is_not_breaking(self):
        base = self._response({"type": "object", "properties": {"id": {"type": "integer"}}})
        cand = self._response({"type": "object", "properties": {
            "id": {"type": "integer"}, "name": {"type": "string"}}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("response_field_added", False)])
        self.assertFalse(report.has_breaking_changes)


class TestNestedSchemas(unittest.TestCase):
    def test_nested_object_field_removed_and_added(self):
        base = _doc({"/pets": _post_body({"type": "object", "properties": {
            "address": {"type": "object", "properties": {
                "street": {"type": "string"}, "zip": {"type": "string"}}}}})})
        cand = _doc({"/pets": _post_body({"type": "object", "properties": {
            "address": {"type": "object", "properties": {
                "street": {"type": "string"}, "city": {"type": "string"}}}}})})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(
            [(c.kind, c.location) for c in report.changes],
            [("request_field_added", "requestBody.application/json.address.city"),
             ("request_field_removed", "requestBody.application/json.address.zip")],
        )

    def test_nested_required_field_under_ref_is_breaking(self):
        components = {"schemas": {
            "Owner": {"type": "object", "properties": {"name": {"type": "string"}}},
        }}
        base = _doc({"/pets": _post_body({"type": "object", "properties": {
            "owner": {"$ref": "#/components/schemas/Owner"}}})}, components)
        components_new = copy.deepcopy(components)
        components_new["schemas"]["Owner"]["required"] = ["name"]
        cand = _doc({"/pets": _post_body({"type": "object", "properties": {
            "owner": {"$ref": "#/components/schemas/Owner"}}})}, components_new)
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("required_request_field", True)])
        self.assertEqual(report.changes[0].location,
                         "requestBody.application/json.owner.name")

    def test_array_items_are_compared(self):
        base = TestResponseSchemas._response({"type": "array", "items": {
            "type": "object", "properties": {"id": {"type": "integer"},
                                             "name": {"type": "string"}}}})
        cand = TestResponseSchemas._response({"type": "array", "items": {
            "type": "object", "properties": {"id": {"type": "integer"}}}})
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("response_field_removed", True)])
        self.assertIn("[]", report.changes[0].location)

    def test_same_ref_in_two_properties_reports_both_locations(self):
        components = {"schemas": {"Tag": {"type": "object", "properties": {
            "label": {"type": "string"}}}}}
        base = _doc({"/pets": _post_body({"type": "object", "properties": {
            "a": {"$ref": "#/components/schemas/Tag"},
            "b": {"$ref": "#/components/schemas/Tag"}}})}, components)
        components_new = copy.deepcopy(components)
        components_new["schemas"]["Tag"]["properties"] = {}
        cand = _doc({"/pets": _post_body({"type": "object", "properties": {
            "a": {"$ref": "#/components/schemas/Tag"},
            "b": {"$ref": "#/components/schemas/Tag"}}})}, components_new)
        report = compare_openapi_specs(base, cand)
        self.assertEqual(
            sorted(c.location for c in report.changes),
            ["requestBody.application/json.a.label",
             "requestBody.application/json.b.label"],
        )

    def test_recursive_schema_terminates(self):
        components = {"schemas": {"Node": {"type": "object", "properties": {
            "value": {"type": "string"},
            "child": {"$ref": "#/components/schemas/Node"}}}}}
        base = _doc({"/nodes": _post_body({"$ref": "#/components/schemas/Node"})}, components)
        cand = copy.deepcopy(base)
        cand["components"]["schemas"]["Node"]["properties"]["value"] = {"type": "integer"}
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_kinds(report), [("type_changed", True)])


class TestOrderingAndGate(unittest.TestCase):
    def test_changes_are_sorted_and_independent_of_insertion_order(self):
        base = _doc({
            "/z": _get(),
            "/a": _get(responses={"200": {"description": "ok"}, "500": {"description": "e"}}),
        })
        cand = _doc({"/a": _get()})
        first = compare_openapi_specs(base, cand)
        second = compare_openapi_specs(
            {"paths": dict(reversed(list(base["paths"].items())))}, cand
        )
        self.assertEqual(first.changes, second.changes)
        keys = [(c.path, c.method, c.location, c.kind) for c in first.changes]
        self.assertEqual(keys, sorted(keys))

    def test_report_types_and_frozen_change(self):
        report = compare_openapi_specs(_doc({"/a": _get()}), _doc())
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertIsInstance(report.changes[0], OpenApiChange)
        self.assertIs(report.has_breaking_changes, True)
        with self.assertRaises(Exception):
            report.changes[0].breaking = False  # frozen dataclass

    def test_gate_is_false_when_only_additive_changes(self):
        report = compare_openapi_specs(_doc({"/a": _get()}),
                                       _doc({"/a": _get(), "/b": _get()}))
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(report.breaking_changes, [])


class TestErrors(unittest.TestCase):
    def test_non_mapping_document_raises_type_error(self):
        with self.assertRaises(TypeError):
            compare_openapi_specs("{}", _doc())
        with self.assertRaises(TypeError):
            compare_openapi_specs(_doc(), None)

    def test_non_mapping_paths_raises_type_error(self):
        with self.assertRaises(TypeError):
            compare_openapi_specs({"paths": []}, _doc())

    def test_missing_paths_is_treated_as_empty(self):
        report = compare_openapi_specs({}, _doc({"/a": _get()}))
        self.assertEqual(_kinds(report), [("path_added", False)])

    def test_unresolvable_ref_raises_value_error(self):
        base = _doc({"/a": _get(params=[{"$ref": "#/components/parameters/Missing"}])})
        with self.assertRaises(ValueError):
            compare_openapi_specs(base, _doc({"/a": _get()}))

    def test_external_ref_raises_value_error(self):
        base = _doc({"/a": _get(params=[{"$ref": "other.yaml#/Limit"}])})
        with self.assertRaises(ValueError):
            compare_openapi_specs(base, base)

    def test_non_mapping_operation_raises_type_error(self):
        with self.assertRaises(TypeError):
            compare_openapi_specs(_doc({"/a": {"get": []}}), _doc({"/a": {"get": {}}}))


if __name__ == "__main__":
    unittest.main()
