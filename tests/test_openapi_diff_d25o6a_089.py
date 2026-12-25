import copy
import random
import unittest

from repo_ready.openapi_diff_d25o6a_089 import (
    ChangeRecord,
    OpenApiDiffReport,
    compare_openapi_specs,
)


def _spec(paths, components=None):
    spec = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths}
    if components is not None:
        spec["components"] = components
    return spec


def _body(schema, required=None):
    body = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        body["required"] = required
    return body


def _response(schema):
    return {"description": "ok", "content": {"application/json": {"schema": schema}}}


def _op_spec(operation, method="post", path="/items"):
    return _spec({path: {method: operation}})


def _kinds(report, breaking=None):
    return [
        change.kind
        for change in report.changes
        if breaking is None or change.breaking == breaking
    ]


class _Base(unittest.TestCase):
    def assertOnly(self, report, kind, breaking):
        self.assertEqual([(c.kind, c.breaking) for c in report.changes], [(kind, breaking)])


class TestPathsAndMethods(_Base):
    def test_removed_path_is_breaking(self):
        base = _spec({"/a": {"get": {}}, "/b": {"get": {}}})
        report = compare_openapi_specs(base, _spec({"/a": {"get": {}}}))
        self.assertOnly(report, "path_removed", True)
        self.assertEqual(report.changes[0].path, "/b")
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method_is_breaking(self):
        base = _spec({"/a": {"get": {}, "delete": {}}})
        report = compare_openapi_specs(base, _spec({"/a": {"get": {}}}))
        self.assertOnly(report, "operation_removed", True)
        self.assertEqual(report.changes[0].method, "delete")

    def test_added_path_is_non_breaking(self):
        report = compare_openapi_specs(_spec({}), _spec({"/a": {"get": {}}}))
        self.assertOnly(report, "path_added", False)
        self.assertFalse(report.has_breaking_changes)

    def test_added_method_is_non_breaking(self):
        base = _spec({"/a": {"get": {}}})
        report = compare_openapi_specs(base, _spec({"/a": {"get": {}, "put": {}}}))
        self.assertOnly(report, "operation_added", False)
        self.assertEqual(report.changes[0].method, "put")

    def test_added_response_status_is_non_breaking(self):
        base = _op_spec({"responses": {"200": {"description": "ok"}}})
        cand = _op_spec({"responses": {"200": {"description": "ok"}, "201": {"description": "c"}}})
        report = compare_openapi_specs(base, cand)
        self.assertOnly(report, "response_status_added", False)
        self.assertEqual(report.changes[0].location, "response:201")

    def test_removed_response_status_is_breaking(self):
        base = _op_spec({"responses": {"200": {"description": "ok"}, "404": {"description": "x"}}})
        cand = _op_spec({"responses": {"200": {"description": "ok"}}})
        report = compare_openapi_specs(base, cand)
        self.assertOnly(report, "response_status_removed", True)
        self.assertEqual(report.changes[0].location, "response:404")


class TestParameters(_Base):
    def test_newly_required_param_is_breaking(self):
        base = _op_spec({"parameters": [{"name": "q", "in": "query"}]}, method="get")
        cand = _op_spec(
            {"parameters": [{"name": "q", "in": "query"},
                            {"name": "tenant", "in": "header", "required": True}]},
            method="get",
        )
        report = compare_openapi_specs(base, cand)
        self.assertOnly(report, "required_parameter_added", True)
        self.assertEqual(report.changes[0].field, "tenant")
        self.assertEqual(report.changes[0].location, "parameter:header")

    def test_optional_param_became_required_is_breaking(self):
        base = _op_spec({"parameters": [{"name": "q", "in": "query"}]}, method="get")
        cand = _op_spec({"parameters": [{"name": "q", "in": "query", "required": True}]},
                        method="get")
        self.assertOnly(compare_openapi_specs(base, cand), "parameter_required", True)

    def test_required_param_became_optional_is_non_breaking(self):
        base = _op_spec({"parameters": [{"name": "q", "in": "query", "required": True}]},
                        method="get")
        cand = _op_spec({"parameters": [{"name": "q", "in": "query"}]}, method="get")
        self.assertOnly(compare_openapi_specs(base, cand), "parameter_optional", False)

    def test_new_optional_param_is_non_breaking(self):
        base = _op_spec({}, method="get")
        cand = _op_spec({"parameters": [{"name": "q", "in": "query"}]}, method="get")
        self.assertOnly(compare_openapi_specs(base, cand), "parameter_added", False)

    def test_removed_param_is_non_breaking(self):
        base = _op_spec({"parameters": [{"name": "q", "in": "query"}]}, method="get")
        cand = _op_spec({}, method="get")
        self.assertOnly(compare_openapi_specs(base, cand), "parameter_removed", False)

    def test_path_parameter_is_always_required(self):
        base = _spec({"/u/{id}": {"get": {"parameters": [{"name": "id", "in": "path"}]}}})
        cand = _spec({"/u/{id}": {"get": {"parameters": [{"name": "id", "in": "path",
                                                           "required": True}]}}})
        self.assertEqual(compare_openapi_specs(base, cand).changes, ())

    def test_parameter_type_change_is_breaking(self):
        base = _op_spec({"parameters": [{"name": "n", "in": "query",
                                         "schema": {"type": "integer"}}]}, method="get")
        cand = _op_spec({"parameters": [{"name": "n", "in": "query",
                                         "schema": {"type": "string"}}]}, method="get")
        self.assertOnly(compare_openapi_specs(base, cand), "type_changed", True)

    def test_enum_added_to_parameter_without_enum_is_breaking(self):
        base = _op_spec({"parameters": [{"name": "s", "in": "query",
                                         "schema": {"type": "string"}}]}, method="get")
        cand = _op_spec({"parameters": [{"name": "s", "in": "query",
                                         "schema": {"type": "string",
                                                    "enum": ["a", "b"]}}]}, method="get")
        self.assertOnly(compare_openapi_specs(base, cand), "enum_added", True)


class TestRequestBody(_Base):
    def test_newly_required_request_field_is_breaking(self):
        schema = {"type": "object", "properties": {"name": {"type": "string"}}}
        base = _op_spec({"requestBody": _body(schema)})
        cand = _op_spec({"requestBody": _body(
            {**schema, "properties": {**schema["properties"], "email": {"type": "string"}},
             "required": ["email"]})})
        report = compare_openapi_specs(base, cand)
        self.assertOnly(report, "request_field_added_required", True)
        self.assertEqual(report.changes[0].field, "email")

    def test_optional_request_field_became_required_is_breaking(self):
        props = {"name": {"type": "string"}}
        base = _op_spec({"requestBody": _body({"type": "object", "properties": props})})
        cand = _op_spec({"requestBody": _body(
            {"type": "object", "properties": props, "required": ["name"]})})
        self.assertOnly(compare_openapi_specs(base, cand), "request_field_required", True)

    def test_request_field_became_optional_is_non_breaking(self):
        props = {"name": {"type": "string"}}
        base = _op_spec({"requestBody": _body(
            {"type": "object", "properties": props, "required": ["name"]})})
        cand = _op_spec({"requestBody": _body({"type": "object", "properties": props})})
        self.assertOnly(compare_openapi_specs(base, cand), "request_field_optional", False)

    def test_additive_optional_field_is_non_breaking(self):
        base = _op_spec({"requestBody": _body({"type": "object", "properties": {
            "name": {"type": "string"}}})})
        cand = _op_spec({"requestBody": _body({"type": "object", "properties": {
            "name": {"type": "string"}, "nickname": {"type": "string"}}})})
        report = compare_openapi_specs(base, cand)
        self.assertOnly(report, "request_field_added", False)
        self.assertFalse(report.has_breaking_changes)

    def test_removed_request_field_is_non_breaking(self):
        base = _op_spec({"requestBody": _body({"type": "object", "properties": {
            "name": {"type": "string"}, "nickname": {"type": "string"}}})})
        cand = _op_spec({"requestBody": _body({"type": "object", "properties": {
            "name": {"type": "string"}}})})
        self.assertOnly(compare_openapi_specs(base, cand), "request_field_removed", False)

    def test_request_field_type_change_is_breaking(self):
        base = _op_spec({"requestBody": _body({"type": "object", "properties": {
            "age": {"type": "integer"}}})})
        cand = _op_spec({"requestBody": _body({"type": "object", "properties": {
            "age": {"type": "string"}}})})
        report = compare_openapi_specs(base, cand)
        self.assertOnly(report, "type_changed", True)
        self.assertEqual(report.changes[0].field, "age")

    def test_request_enum_gained_value_is_non_breaking(self):
        base = _op_spec({"requestBody": _body({"type": "string", "enum": ["a"]})})
        cand = _op_spec({"requestBody": _body({"type": "string", "enum": ["a", "b"]})})
        self.assertOnly(compare_openapi_specs(base, cand), "enum_widened", False)

    def test_request_enum_narrowed_is_breaking(self):
        base = _op_spec({"requestBody": _body({"type": "string", "enum": ["a", "b"]})})
        cand = _op_spec({"requestBody": _body({"type": "string", "enum": ["a"]})})
        self.assertOnly(compare_openapi_specs(base, cand), "enum_narrowed", True)

    def test_enum_added_to_request_field_without_enum_is_breaking(self):
        base = _op_spec({"requestBody": _body({"type": "object", "properties": {
            "color": {"type": "string"}}})})
        cand = _op_spec({"requestBody": _body({"type": "object", "properties": {
            "color": {"type": "string", "enum": ["red"]}}})})
        self.assertOnly(compare_openapi_specs(base, cand), "enum_added", True)

    def test_enum_dropped_from_request_field_is_non_breaking(self):
        base = _op_spec({"requestBody": _body({"type": "string", "enum": ["a"]})})
        cand = _op_spec({"requestBody": _body({"type": "string"})})
        self.assertOnly(compare_openapi_specs(base, cand), "enum_removed", False)

    def test_newly_required_request_body_is_breaking(self):
        base = _op_spec({})
        cand = _op_spec({"requestBody": _body({"type": "object"}, required=True)})
        self.assertOnly(compare_openapi_specs(base, cand), "request_body_required", True)

    def test_added_optional_request_body_is_non_breaking(self):
        base = _op_spec({})
        cand = _op_spec({"requestBody": _body({"type": "object"})})
        self.assertOnly(compare_openapi_specs(base, cand), "request_body_added", False)

    def test_removed_request_media_type_is_breaking(self):
        schema = {"type": "object"}
        base = _op_spec({"requestBody": {"content": {
            "application/json": {"schema": schema}, "text/plain": {"schema": schema}}}})
        cand = _op_spec({"requestBody": {"content": {
            "application/json": {"schema": schema}}}})
        self.assertOnly(compare_openapi_specs(base, cand), "request_media_type_removed", True)


class TestResponses(_Base):
    def test_removed_response_property_is_breaking(self):
        base = _op_spec({"responses": {"200": _response({"type": "object", "properties": {
            "id": {"type": "string"}, "name": {"type": "string"}}})}}, method="get")
        cand = _op_spec({"responses": {"200": _response({"type": "object", "properties": {
            "id": {"type": "string"}}})}}, method="get")
        report = compare_openapi_specs(base, cand)
        self.assertOnly(report, "response_field_removed", True)
        self.assertEqual(report.changes[0].field, "name")

    def test_added_response_property_is_non_breaking(self):
        base = _op_spec({"responses": {"200": _response({"type": "object", "properties": {
            "id": {"type": "string"}}})}}, method="get")
        cand = _op_spec({"responses": {"200": _response({"type": "object", "properties": {
            "id": {"type": "string"}, "name": {"type": "string"}}})}}, method="get")
        self.assertOnly(compare_openapi_specs(base, cand), "response_field_added", False)

    def test_response_enum_narrowed_is_breaking(self):
        base = _op_spec({"responses": {"200": _response({"type": "string",
                                                         "enum": ["a", "b"]})}}, method="get")
        cand = _op_spec({"responses": {"200": _response({"type": "string",
                                                         "enum": ["a"]})}}, method="get")
        self.assertOnly(compare_openapi_specs(base, cand), "enum_narrowed", True)

    def test_response_enum_widened_is_non_breaking(self):
        base = _op_spec({"responses": {"200": _response({"type": "string",
                                                         "enum": ["a"]})}}, method="get")
        cand = _op_spec({"responses": {"200": _response({"type": "string",
                                                         "enum": ["a", "b"]})}}, method="get")
        self.assertOnly(compare_openapi_specs(base, cand), "enum_widened", False)

    def test_enum_added_to_response_field_without_enum_is_breaking(self):
        base = _op_spec({"responses": {"200": _response({"type": "string"})}}, method="get")
        cand = _op_spec({"responses": {"200": _response({"type": "string",
                                                         "enum": ["a"]})}}, method="get")
        self.assertOnly(compare_openapi_specs(base, cand), "enum_added", True)

    def test_response_type_change_is_breaking(self):
        base = _op_spec({"responses": {"200": _response({"type": "integer"})}}, method="get")
        cand = _op_spec({"responses": {"200": _response({"type": "string"})}}, method="get")
        self.assertOnly(compare_openapi_specs(base, cand), "type_changed", True)

    def test_removed_response_media_type_is_breaking(self):
        base = _op_spec({"responses": {"200": {"description": "ok", "content": {
            "application/json": {"schema": {"type": "object"}},
            "application/xml": {"schema": {"type": "object"}}}}}}, method="get")
        cand = _op_spec({"responses": {"200": _response({"type": "object"})}}, method="get")
        self.assertOnly(compare_openapi_specs(base, cand), "response_media_type_removed", True)

    def test_added_response_media_type_is_non_breaking(self):
        base = _op_spec({"responses": {"200": _response({"type": "object"})}}, method="get")
        cand = _op_spec({"responses": {"200": {"description": "ok", "content": {
            "application/json": {"schema": {"type": "object"}},
            "application/xml": {"schema": {"type": "object"}}}}}}, method="get")
        self.assertOnly(compare_openapi_specs(base, cand), "media_type_added", False)


class TestNestedSchemas(_Base):
    def test_nested_object_required_field_is_breaking(self):
        def schema(required):
            inner = {"type": "object", "properties": {"zip": {"type": "string"}}}
            if required:
                inner["required"] = ["zip"]
            return {"type": "object", "properties": {"address": inner}}

        report = compare_openapi_specs(
            _op_spec({"requestBody": _body(schema(False))}),
            _op_spec({"requestBody": _body(schema(True))}),
        )
        self.assertOnly(report, "request_field_required", True)
        self.assertEqual(report.changes[0].field, "address.zip")

    def test_nested_array_items_property_removed_is_breaking(self):
        def schema(with_sku):
            item = {"type": "object", "properties": {"id": {"type": "string"}}}
            if with_sku:
                item["properties"]["sku"] = {"type": "string"}
            return {"type": "array", "items": item}

        report = compare_openapi_specs(
            _op_spec({"responses": {"200": _response(schema(True))}}, method="get"),
            _op_spec({"responses": {"200": _response(schema(False))}}, method="get"),
        )
        self.assertOnly(report, "response_field_removed", True)
        self.assertEqual(report.changes[0].field, "items.sku")

    def test_nested_schema_through_ref_is_compared(self):
        components = {"schemas": {"Address": {"type": "object", "properties": {
            "zip": {"type": "string"}}}}}
        base = _spec({"/a": {"post": {"requestBody": _body(
            {"type": "object", "properties": {"addr": {"$ref": "#/components/schemas/Address"}}})}}},
            components)
        cand_components = copy.deepcopy(components)
        cand_components["schemas"]["Address"]["properties"]["zip"] = {"type": "integer"}
        cand = _spec({"/a": {"post": {"requestBody": _body(
            {"type": "object", "properties": {"addr": {"$ref": "#/components/schemas/Address"}}})}}},
            cand_components)
        report = compare_openapi_specs(base, cand)
        self.assertOnly(report, "type_changed", True)
        self.assertEqual(report.changes[0].field, "addr.zip")

    def test_recursive_schema_terminates(self):
        components = {"schemas": {"Node": {"type": "object", "properties": {
            "child": {"$ref": "#/components/schemas/Node"}, "v": {"type": "string"}}}}}
        spec = _spec({"/a": {"get": {"responses": {"200": _response(
            {"$ref": "#/components/schemas/Node"})}}}}, components)
        cand = copy.deepcopy(spec)
        cand["components"]["schemas"]["Node"]["properties"]["v"] = {"type": "integer"}
        report = compare_openapi_specs(spec, cand)
        self.assertOnly(report, "type_changed", True)


class TestReportContract(_Base):
    BASE = _spec(
        {
            "/users": {
                "get": {"parameters": [{"name": "limit", "in": "query"}],
                        "responses": {"200": _response({"type": "object", "properties": {
                            "id": {"type": "string"}, "name": {"type": "string"}}})}},
                "delete": {"responses": {"204": {"description": "gone"}}},
            },
            "/old": {"get": {}},
        }
    )

    CANDIDATE = _spec(
        {
            "/users": {
                "get": {"parameters": [{"name": "limit", "in": "query", "required": True}],
                        "responses": {"200": _response({"type": "object", "properties": {
                            "id": {"type": "string"}}})}},
                "post": {"requestBody": _body({"type": "object"})},
            },
            "/new": {"get": {}},
        }
    )

    def test_gate_verdict_is_true_with_breaking_changes(self):
        report = compare_openapi_specs(self.BASE, self.CANDIDATE)
        self.assertIs(report.has_breaking_changes, True)
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertTrue(all(isinstance(c, ChangeRecord) for c in report.changes))

    def test_gate_verdict_is_false_when_only_additive(self):
        report = compare_openapi_specs(self.BASE, self.BASE)
        self.assertIs(report.has_breaking_changes, False)
        self.assertEqual(report.changes, ())

    def test_changes_are_sorted_and_deterministic(self):
        report = compare_openapi_specs(self.BASE, self.CANDIDATE)
        self.assertEqual(
            [(c.path, c.method, c.kind) for c in report.changes],
            [
                ("/new", None, "path_added"),
                ("/old", None, "path_removed"),
                ("/users", "get", "parameter_required"),
                ("/users", "get", "response_field_removed"),
                ("/users", "post", "operation_added"),
                ("/users", "delete", "operation_removed"),
            ],
        )
        self.assertEqual(report, compare_openapi_specs(self.BASE, self.CANDIDATE))

    def test_result_is_independent_of_key_order(self):
        shuffled = copy.deepcopy(self.CANDIDATE)
        items = list(shuffled["paths"].items())
        random.Random(7).shuffle(items)
        shuffled["paths"] = dict(items)
        self.assertEqual(
            compare_openapi_specs(self.BASE, self.CANDIDATE),
            compare_openapi_specs(self.BASE, shuffled),
        )

    def test_to_dict_reports_verdict_and_records(self):
        data = compare_openapi_specs(self.BASE, self.CANDIDATE).to_dict()
        self.assertIs(data["has_breaking_changes"], True)
        self.assertEqual(data["changes"][0]["kind"], "path_added")
        self.assertIn("breaking", data["changes"][0])

    def test_rejects_non_mapping_documents(self):
        with self.assertRaises(TypeError):
            compare_openapi_specs("{}", _spec({}))
        with self.assertRaises(TypeError):
            compare_openapi_specs(_spec({}), None)

    def test_rejects_non_local_ref(self):
        base = _op_spec({"requestBody": _body({"$ref": "other.yaml#/Thing"})})
        cand = _op_spec({"requestBody": _body({"type": "object"})})
        with self.assertRaises(ValueError):
            compare_openapi_specs(base, cand)


if __name__ == "__main__":
    unittest.main()
