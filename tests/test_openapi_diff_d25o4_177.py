import unittest

from repo_ready.openapi_diff_d25o4_177 import (
    BREAKING,
    NON_BREAKING,
    compare_openapi,
)


def spec(paths, components=None):
    doc = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths}
    if components is not None:
        doc["components"] = components
    return doc


def kinds(report, severity=None):
    return [
        c.kind
        for c in report.changes
        if severity is None or c.severity == severity
    ]


def body(schema, required=True):
    return {
        "required": required,
        "content": {"application/json": {"schema": schema}},
    }


def reply(schema):
    return {"200": {"description": "ok", "content": {"application/json": {"schema": schema}}}}


class TestCompareOpenApi(unittest.TestCase):
    def test_identical_specs_have_no_changes(self):
        doc = spec({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        report = compare_openapi(doc, doc)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_rejects_non_mapping_documents(self):
        with self.assertRaises(TypeError):
            compare_openapi([], spec({}))
        with self.assertRaises(TypeError):
            compare_openapi(spec({}), "x")

    def test_rejects_non_mapping_paths(self):
        with self.assertRaises(ValueError):
            compare_openapi({"paths": []}, spec({}))
        with self.assertRaises(ValueError):
            compare_openapi(spec({}), {"paths": "x"})

    def test_removed_path_is_breaking(self):
        base = spec({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        cand = spec({})
        report = compare_openapi(base, cand)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(kinds(report), ["path-removed"])
        change = report.changes[0]
        self.assertEqual(change.severity, BREAKING)
        self.assertEqual(change.path, "/a")
        self.assertEqual(change.method, "")

    def test_removed_operation_is_breaking(self):
        base = spec({"/a": {
            "get": {"responses": {"200": {"description": "ok"}}},
            "delete": {"responses": {"204": {"description": "gone"}}},
        }})
        cand = spec({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), ["operation-removed"])
        self.assertEqual(report.changes[0].method, "delete")
        self.assertTrue(report.has_breaking_changes)

    def test_added_path_and_operation_are_non_breaking(self):
        base = spec({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        cand = spec({
            "/a": {
                "get": {"responses": {"200": {"description": "ok"}}},
                "post": {"responses": {"201": {"description": "made"}}},
            },
            "/b": {"get": {"responses": {"200": {"description": "ok"}}}},
        })
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), ["operation-added", "path-added"])
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(len(report.non_breaking), 2)

    def test_newly_required_parameter_is_breaking(self):
        base = spec({"/a": {"get": {"parameters": [], "responses": {"200": {"description": "ok"}}}}})
        cand = spec({"/a": {"get": {
            "parameters": [{"name": "tenant", "in": "query", "required": True, "schema": {"type": "string"}}],
            "responses": {"200": {"description": "ok"}},
        }}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), ["parameter-added-required"])
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(report.changes[0].location, "parameter query:tenant")

    def test_new_optional_parameter_is_non_breaking(self):
        base = spec({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        cand = spec({"/a": {"get": {
            "parameters": [{"name": "limit", "in": "query", "required": False}],
            "responses": {"200": {"description": "ok"}},
        }}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), ["parameter-added-optional"])
        self.assertFalse(report.has_breaking_changes)

    def test_optional_parameter_becoming_required_is_breaking(self):
        def op(required):
            return spec({"/a": {"get": {
                "parameters": [{"name": "q", "in": "query", "required": required}],
                "responses": {"200": {"description": "ok"}},
            }}})
        report = compare_openapi(op(False), op(True))
        self.assertEqual(kinds(report), ["parameter-became-required"])
        self.assertTrue(report.has_breaking_changes)

    def test_required_parameter_becoming_optional_is_non_breaking(self):
        def op(required):
            return spec({"/a": {"get": {
                "parameters": [{"name": "q", "in": "query", "required": required}],
                "responses": {"200": {"description": "ok"}},
            }}})
        report = compare_openapi(op(True), op(False))
        self.assertEqual(kinds(report), ["parameter-became-optional"])
        self.assertFalse(report.has_breaking_changes)

    def test_parameter_identity_uses_location_and_name(self):
        base = spec({"/a": {"get": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "responses": {"200": {"description": "ok"}},
        }}})
        cand = spec({"/a": {"get": {
            "parameters": [{"name": "id", "in": "query", "required": True}],
            "responses": {"200": {"description": "ok"}},
        }}})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report, BREAKING), ["parameter-added-required"]
        )
        self.assertEqual(kinds(report, NON_BREAKING), ["parameter-removed-required"])

    def test_newly_required_request_field_is_breaking(self):
        base = spec({"/u": {"post": {
            "requestBody": body({"type": "object", "properties": {"name": {"type": "string"}}}),
            "responses": {"201": {"description": "made"}},
        }}})
        cand = spec({"/u": {"post": {
            "requestBody": body({
                "type": "object",
                "properties": {"name": {"type": "string"}, "email": {"type": "string"}},
                "required": ["email"],
            }),
            "responses": {"201": {"description": "made"}},
        }}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), ["request-field-added-required"])
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(report.changes[0].location, "requestBody field email")

    def test_additive_optional_request_field_is_non_breaking(self):
        base = spec({"/u": {"post": {
            "requestBody": body({"type": "object", "properties": {"name": {"type": "string"}}}),
            "responses": {"201": {"description": "made"}},
        }}})
        cand = spec({"/u": {"post": {
            "requestBody": body({
                "type": "object",
                "properties": {"name": {"type": "string"}, "nick": {"type": "string"}},
            }),
            "responses": {"201": {"description": "made"}},
        }}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), ["request-field-added-optional"])
        self.assertFalse(report.has_breaking_changes)

    def test_optional_request_field_becoming_required_is_breaking(self):
        def op(required):
            schema = {"type": "object", "properties": {"name": {"type": "string"}}}
            if required:
                schema["required"] = ["name"]
            return spec({"/u": {"put": {
                "requestBody": body(schema),
                "responses": {"200": {"description": "ok"}},
            }}})
        report = compare_openapi(op(False), op(True))
        self.assertEqual(kinds(report), ["request-field-became-required"])
        self.assertTrue(report.has_breaking_changes)

    def test_newly_required_request_body_is_breaking(self):
        schema = {"type": "object", "properties": {}}
        base = spec({"/u": {"post": {
            "requestBody": body(schema, required=False),
            "responses": {"201": {"description": "made"}},
        }}})
        cand = spec({"/u": {"post": {
            "requestBody": body(schema, required=True),
            "responses": {"201": {"description": "made"}},
        }}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), ["request-body-required"])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_response_status_is_breaking(self):
        base = spec({"/a": {"get": {"responses": {
            "200": {"description": "ok"},
            "404": {"description": "missing"},
        }}}})
        cand = spec({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), ["response-removed"])
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(report.changes[0].location, "response 404")

    def test_added_response_status_is_non_breaking(self):
        base = spec({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        cand = spec({"/a": {"get": {"responses": {
            "200": {"description": "ok"},
            "409": {"description": "conflict"},
        }}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), ["response-added"])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_response_property_is_breaking(self):
        base = spec({"/a": {"get": {"responses": reply({
            "type": "object",
            "properties": {"id": {"type": "string"}, "name": {"type": "string"}},
        })}}})
        cand = spec({"/a": {"get": {"responses": reply({
            "type": "object",
            "properties": {"id": {"type": "string"}},
        })}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), ["response-property-removed"])
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(report.changes[0].location, "response 200 field name")

    def test_added_response_property_is_non_breaking(self):
        base = spec({"/a": {"get": {"responses": reply({
            "type": "object", "properties": {"id": {"type": "string"}},
        })}}})
        cand = spec({"/a": {"get": {"responses": reply({
            "type": "object",
            "properties": {"id": {"type": "string"}, "tags": {"type": "array"}},
        })}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), ["response-property-added"])
        self.assertFalse(report.has_breaking_changes)

    def test_narrowed_enum_is_breaking_and_widened_is_not(self):
        def op(values):
            return spec({"/a": {"get": {"responses": reply({
                "type": "object",
                "properties": {"state": {"type": "string", "enum": values}},
            })}}})
        narrowed = compare_openapi(op(["on", "off"]), op(["on"]))
        self.assertEqual(kinds(narrowed), ["enum-narrowed"])
        self.assertTrue(narrowed.has_breaking_changes)
        self.assertEqual(narrowed.changes[0].location, "response 200 field state")
        widened = compare_openapi(op(["on"]), op(["on", "off"]))
        self.assertEqual(kinds(widened), ["enum-widened"])
        self.assertFalse(widened.has_breaking_changes)

    def test_nested_object_schema_diff_uses_dotted_path(self):
        def op(address_props):
            return spec({"/u": {"post": {
                "requestBody": body({
                    "type": "object",
                    "properties": {"address": {
                        "type": "object",
                        "properties": address_props,
                    }},
                }),
                "responses": {"201": {"description": "made"}},
            }}})
        base = op({"city": {"type": "string"}})
        cand = op({"city": {"type": "string"}, "zip": {"type": "string"}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), ["request-field-added-optional"])
        self.assertEqual(report.changes[0].location, "requestBody field address.zip")

    def test_nested_required_field_via_ref_is_breaking(self):
        components = {"schemas": {"Address": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
        }}}
        cand_address = {
            "type": "object",
            "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
            "required": ["zip"],
        }
        base = spec({"/u": {"post": {
            "requestBody": body({"type": "object", "properties": {
                "home": {"$ref": "#/components/schemas/Address"},
            }}),
            "responses": {"201": {"description": "made"}},
        }}}, components)
        cand = spec({"/u": {"post": {
            "requestBody": body({"type": "object", "properties": {
                "home": {"$ref": "#/components/schemas/Address2"},
            }}),
            "responses": {"201": {"description": "made"}},
        }}}, {"schemas": {"Address": components["schemas"]["Address"], "Address2": cand_address}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), ["request-field-became-required"])
        self.assertEqual(report.changes[0].location, "requestBody field home.zip")
        self.assertTrue(report.has_breaking_changes)

    def test_array_item_schema_diff_is_nested(self):
        def op(item_props):
            return spec({"/l": {"get": {"responses": reply({
                "type": "array",
                "items": {"type": "object", "properties": item_props},
            })}}})
        report = compare_openapi(
            op({"id": {"type": "string"}, "old": {"type": "string"}}),
            op({"id": {"type": "string"}}),
        )
        self.assertEqual(kinds(report), ["response-property-removed"])
        self.assertEqual(report.changes[0].location, "response 200 field [].old")

    def test_unresolvable_ref_raises(self):
        base = spec({"/a": {"get": {"responses": reply({"$ref": "#/components/schemas/Nope"})}}})
        with self.assertRaises(ValueError):
            compare_openapi(base, base)

    def test_output_is_sorted_and_deterministic(self):
        base = spec({
            "/z": {"get": {"responses": {"200": {"description": "ok"}}}},
            "/a": {"get": {"responses": {"200": {"description": "ok"}}}},
        })
        cand = spec({})
        first = compare_openapi(base, cand)
        second = compare_openapi(base, cand)
        self.assertEqual(first, second)
        self.assertEqual([c.path for c in first.changes], ["/a", "/z"])
        self.assertIsInstance(first.changes, tuple)


if __name__ == "__main__":
    unittest.main()
