import copy
import unittest

from repo_ready.openapi_diff_d27o10c_112 import (
    BREAKING_KINDS,
    CHANGE_KINDS,
    OpenApiChange,
    OpenApiDiffReport,
    compare_openapi,
)


def _doc(paths, **extra):
    document = {"openapi": "3.0.3", "paths": paths}
    document.update(extra)
    return document


def _json_body(schema, required=None):
    body = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        body["required"] = required
    return body


def _ok(schema):
    return {"200": {"description": "ok", "content": {"application/json": {"schema": schema}}}}


BASE = _doc(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                "responses": _ok({"type": "object", "properties": {"id": {"type": "string"}, "name": {"type": "string"}}}),
            },
            "post": {
                "requestBody": _json_body({"type": "object", "properties": {"name": {"type": "string"}}}, True),
                "responses": {"201": {"description": "created"}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
    }
)


def _kinds(report):
    return [(change.kind, change.path, change.method, change.location) for change in report.changes]


class IdenticalAndShapeTests(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        report = compare_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(report.breaking_changes, ())

    def test_empty_documents_have_no_changes(self):
        report = compare_openapi({}, {"paths": {}})
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_report_and_change_types(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]
        report = compare_openapi(BASE, candidate)
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertIsInstance(report.changes[0], OpenApiChange)
        self.assertIsInstance(report.changes, tuple)

    def test_kinds_are_consistent(self):
        self.assertTrue(BREAKING_KINDS.issubset(set(CHANGE_KINDS)))
        self.assertEqual(len(CHANGE_KINDS), len(set(CHANGE_KINDS)))


class BreakingRemovalTests(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]
        report = compare_openapi(BASE, candidate)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(_kinds(report), [("endpoint_removed", "/users/{id}", "", "")])
        self.assertTrue(report.changes[0].breaking)

    def test_removed_method_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]["post"]
        report = compare_openapi(BASE, candidate)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(_kinds(report), [("endpoint_removed", "/users", "post", "")])

    def test_removed_status_code_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]["delete"]["responses"]["204"]
        candidate["paths"]["/users/{id}"]["delete"]["responses"]["404"] = {"description": "nope"}
        report = compare_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("response_removed", "/users/{id}", "delete", "responses.204"),
                ("response_added", "/users/{id}", "delete", "responses.404"),
            ],
        )
        self.assertTrue(report.changes[0].breaking)
        self.assertFalse(report.changes[1].breaking)

    def test_removed_response_property_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        schema = candidate["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
        del schema["properties"]["name"]
        report = compare_openapi(BASE, candidate)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(
            _kinds(report),
            [("response_field_removed", "/users", "get", "responses.200.application/json.name")],
        )

    def test_removed_request_field_is_not_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"].clear()
        report = compare_openapi(BASE, candidate)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(report.changes[0].kind, "request_field_removed")

    def test_removed_parameter_is_not_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"] = []
        report = compare_openapi(BASE, candidate)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(report.changes[0].kind, "param_removed")


class RequiredParamTests(unittest.TestCase):
    def test_new_required_query_param_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "cursor", "in": "query", "required": True, "schema": {"type": "string"}}
        )
        report = compare_openapi(BASE, candidate)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(
            _kinds(report),
            [("required_param_added", "/users", "get", "parameters.query.cursor")],
        )

    def test_optional_param_that_becomes_required_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        report = compare_openapi(BASE, candidate)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(report.changes[0].kind, "required_param_added")
        self.assertEqual(report.changes[0].detail, "became required")

    def test_new_optional_param_is_not_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "fields", "in": "query", "required": False}
        )
        report = compare_openapi(BASE, candidate)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(report.changes[0].kind, "param_added")

    def test_path_level_parameter_is_inherited_and_always_required(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users/{id}"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        report = compare_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [("required_param_added", "/users/{id}", "delete", "parameters.header.tenant")],
        )

    def test_operation_parameter_overrides_path_level(self):
        base = _doc({"/a": {"parameters": [{"name": "x", "in": "query"}],
                            "get": {"parameters": [{"name": "x", "in": "query", "required": True}],
                                    "responses": {}}}})
        report = compare_openapi(base, copy.deepcopy(base))
        self.assertEqual(report.changes, ())

    def test_parameter_ref_is_resolved(self):
        base = _doc(
            {"/a": {"get": {"parameters": [{"$ref": "#/components/parameters/Limit"}]}}},
            components={"parameters": {"Limit": {"name": "limit", "in": "query"}}},
        )
        candidate = copy.deepcopy(base)
        candidate["components"]["parameters"]["Limit"]["required"] = True
        report = compare_openapi(base, candidate)
        self.assertEqual(report.changes[0].kind, "required_param_added")
        self.assertEqual(report.changes[0].location, "parameters.query.limit")

    def test_request_body_becoming_required_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["requestBody"] = _json_body({"type": "object"}, True)
        report = compare_openapi(BASE, candidate)
        self.assertEqual(report.changes[0].kind, "request_body_required_added")
        self.assertTrue(report.has_breaking_changes)

    def test_optional_new_request_body_is_not_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["requestBody"] = _json_body({"type": "object"})
        report = compare_openapi(BASE, candidate)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(report.changes, ())


class AdditiveFieldTests(unittest.TestCase):
    def test_additive_optional_request_field_is_non_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["nickname"] = {"type": "string"}
        report = compare_openapi(BASE, candidate)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(
            _kinds(report),
            [("request_field_added", "/users", "post", "requestBody.application/json.nickname")],
        )

    def test_additive_response_field_is_non_breaking(self):
        candidate = copy.deepcopy(BASE)
        schema = candidate["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
        schema["properties"]["email"] = {"type": "string"}
        report = compare_openapi(BASE, candidate)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(report.changes[0].kind, "response_field_added")

    def test_new_required_request_field_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["email"] = {"type": "string"}
        schema["required"] = ["email"]
        report = compare_openapi(BASE, candidate)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(report.changes[0].kind, "request_field_required_added")

    def test_existing_request_field_becoming_required_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["required"] = ["name"]
        report = compare_openapi(BASE, candidate)
        self.assertEqual(report.changes[0].kind, "request_field_required_added")
        self.assertEqual(report.changes[0].detail, "became required")

    def test_new_endpoint_is_non_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/groups"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate["paths"]["/users"]["put"] = {"responses": {"200": {"description": "ok"}}}
        report = compare_openapi(BASE, candidate)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(
            _kinds(report),
            [
                ("endpoint_added", "/groups", "", ""),
                ("endpoint_added", "/users", "put", ""),
            ],
        )


class EnumTests(unittest.TestCase):
    def _with_enum(self, enum):
        doc = copy.deepcopy(BASE)
        doc["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["name"] = {
            "type": "string", "enum": enum,
        }
        return doc

    def test_narrowed_enum_is_breaking(self):
        report = compare_openapi(self._with_enum(["a", "b", "c"]), self._with_enum(["a", "b"]))
        self.assertEqual(report.changes[0].kind, "enum_narrowed")
        self.assertIn('"c"', report.changes[0].detail)
        self.assertTrue(report.has_breaking_changes)

    def test_widened_enum_is_non_breaking(self):
        report = compare_openapi(self._with_enum(["a"]), self._with_enum(["a", "b"]))
        self.assertEqual(report.changes[0].kind, "enum_widened")
        self.assertFalse(report.has_breaking_changes)

    def test_enum_introduced_is_narrowing(self):
        report = compare_openapi(_plain_name_doc(), self._with_enum(["a"]))
        self.assertEqual(report.changes[0].kind, "enum_narrowed")
        self.assertEqual(report.changes[0].detail, "enum introduced")

    def test_enum_removed_is_widening(self):
        report = compare_openapi(self._with_enum(["a"]), _plain_name_doc())
        self.assertEqual(report.changes[0].kind, "enum_widened")
        self.assertFalse(report.has_breaking_changes)

    def test_same_enum_reordered_is_no_change(self):
        report = compare_openapi(self._with_enum(["a", "b"]), self._with_enum(["b", "a"]))
        self.assertEqual(report.changes, ())

    def test_type_change_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        schema = candidate["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
        schema["properties"]["id"]["type"] = "integer"
        report = compare_openapi(BASE, candidate)
        self.assertEqual(report.changes[0].kind, "type_changed")
        self.assertTrue(report.has_breaking_changes)


def _plain_name_doc():
    doc = copy.deepcopy(BASE)
    doc["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["name"] = {
        "type": "string",
    }
    return doc


class NestedSchemaTests(unittest.TestCase):
    def _nested(self, inner_props, inner_required=None, items=None):
        address = {"type": "object", "properties": inner_props}
        if inner_required is not None:
            address["required"] = inner_required
        return _doc({
            "/orders": {
                "post": {
                    "requestBody": _json_body({
                        "type": "object",
                        "properties": {
                            "address": address,
                            "lines": items or {"type": "array", "items": {"type": "object", "properties": {"sku": {"type": "string"}}}},
                        },
                    }),
                    "responses": {"201": {"description": "ok"}},
                }
            }
        })

    def test_nested_new_required_field_is_breaking_with_full_path(self):
        base = self._nested({"city": {"type": "string"}})
        candidate = self._nested({"city": {"type": "string"}, "zip": {"type": "string"}}, ["zip"])
        report = compare_openapi(base, candidate)
        self.assertEqual(
            _kinds(report),
            [("request_field_required_added", "/orders", "post",
              "requestBody.application/json.address.zip")],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_nested_optional_field_is_non_breaking(self):
        base = self._nested({"city": {"type": "string"}})
        candidate = self._nested({"city": {"type": "string"}, "zip": {"type": "string"}})
        report = compare_openapi(base, candidate)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(report.changes[0].kind, "request_field_added")

    def test_nested_enum_narrowing_inside_array_items_is_breaking(self):
        base = self._nested({}, items={"type": "array", "items": {"type": "object", "properties": {
            "sku": {"type": "string", "enum": ["a", "b"]}}}})
        candidate = self._nested({}, items={"type": "array", "items": {"type": "object", "properties": {
            "sku": {"type": "string", "enum": ["a"]}}}})
        report = compare_openapi(base, candidate)
        self.assertEqual(
            _kinds(report),
            [("enum_narrowed", "/orders", "post",
              "requestBody.application/json.lines[].sku")],
        )

    def test_ref_schema_nested_diff_is_resolved_against_each_document(self):
        def make(extra_required):
            doc = _doc({
                "/pets": {"get": {"responses": _ok({"$ref": "#/components/schemas/Pet"})}}
            })
            pet = {"type": "object", "properties": {"id": {"type": "string"}}}
            if extra_required:
                pet["properties"]["tag"] = {"type": "string"}
                pet["required"] = ["id"]
            doc["components"] = {"schemas": {"Pet": pet}}
            return doc

        report = compare_openapi(make(False), make(True))
        self.assertEqual(
            _kinds(report),
            [("response_field_added", "/pets", "get", "responses.200.application/json.tag")],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_recursive_schema_terminates(self):
        def make(extra):
            node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
            if extra:
                node["properties"]["label"] = {"type": "string"}
            return _doc(
                {"/n": {"get": {"responses": _ok({"$ref": "#/components/schemas/Node"})}}},
                components={"schemas": {"Node": node}},
            )

        report = compare_openapi(make(False), make(True))
        self.assertEqual(len(report.changes), 1)
        self.assertEqual(report.changes[0].kind, "response_field_added")


class ErrorAndDeterminismTests(unittest.TestCase):
    def test_non_mapping_base_raises_type_error(self):
        with self.assertRaises(TypeError):
            compare_openapi(None, {})
        with self.assertRaises(TypeError):
            compare_openapi({}, ["paths"])

    def test_non_mapping_paths_raises_type_error(self):
        with self.assertRaises(TypeError):
            compare_openapi({"paths": []}, {})
        with self.assertRaises(TypeError):
            compare_openapi({}, {"paths": "x"})

    def test_non_mapping_operation_raises_type_error(self):
        with self.assertRaises(TypeError):
            compare_openapi(_doc({"/a": {"get": []}}), _doc({"/a": {"get": {}}}))

    def test_unresolvable_ref_raises_value_error(self):
        base = _doc({"/a": {"get": {"responses": _ok({"$ref": "#/components/schemas/Missing"})}}})
        with self.assertRaises(ValueError):
            compare_openapi(base, copy.deepcopy(base))

    def test_external_ref_raises_value_error(self):
        base = _doc({"/a": {"get": {"responses": _ok({"$ref": "other.yaml#/Pet"})}}})
        with self.assertRaises(ValueError):
            compare_openapi(base, copy.deepcopy(base))

    def test_cyclic_ref_chain_raises_value_error(self):
        base = _doc(
            {"/a": {"get": {"responses": _ok({"$ref": "#/components/schemas/A"})}}},
            components={"schemas": {"A": {"$ref": "#/components/schemas/A"}}},
        )
        with self.assertRaises(ValueError):
            compare_openapi(base, copy.deepcopy(base))

    def test_output_is_sorted_and_deterministic(self):
        candidate = _doc({
            "/z": {"get": {"responses": {}}},
            "/users": {"get": {"responses": {}}},
        })
        report_a = compare_openapi(BASE, candidate)
        report_b = compare_openapi(copy.deepcopy(BASE), copy.deepcopy(candidate))
        self.assertEqual(report_a, report_b)
        self.assertEqual(
            [change.path for change in report_a.changes],
            sorted(change.path for change in report_a.changes),
        )
        keys = [(c.path, c.method) for c in report_a.changes]
        self.assertEqual(keys, sorted(keys, key=lambda k: (k[0], k[1])))

    def test_ordering_uses_method_order_then_kind(self):
        base = _doc({"/a": {"get": {"responses": {"200": {}, "404": {}}}, "post": {"responses": {}}}})
        candidate = _doc({"/a": {"post": {"responses": {}}}})
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [("endpoint_removed", "/a", "get", "")])
        self.assertTrue(report.has_breaking_changes)


if __name__ == "__main__":
    unittest.main()
