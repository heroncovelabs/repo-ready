import copy
import unittest

from repo_ready.openapi_diff_d25o4_126 import (
    BREAKING,
    NON_BREAKING,
    Change,
    DiffResult,
    diff_openapi,
)


def _json_body(schema):
    return {"content": {"application/json": {"schema": schema}}}


BASE = {
    "openapi": "3.0.3",
    "info": {"title": "t", "version": "1"},
    "paths": {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                "responses": {
                    "200": _json_body(
                        {"type": "array", "items": {"$ref": "#/components/schemas/User"}}
                    ),
                },
            },
            "post": {
                "requestBody": _json_body({"$ref": "#/components/schemas/NewUser"}),
                "responses": {"201": _json_body({"$ref": "#/components/schemas/User"})},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": {"description": "ok"}, "404": {"description": "no"}}},
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
    },
    "components": {
        "schemas": {
            "User": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "name": {"type": "string"},
                    "address": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
                    },
                },
            },
            "NewUser": {
                "type": "object",
                "required": ["name"],
                "properties": {
                    "name": {"type": "string"},
                    "role": {"type": "string", "enum": ["admin", "member", "guest"]},
                    "address": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                },
            },
        }
    },
}


def _kinds(result):
    return [(change.path, change.method, change.location, change.kind) for change in result.changes]


class DiffOpenApiTest(unittest.TestCase):
    def setUp(self):
        self.candidate = copy.deepcopy(BASE)
        self.schemas = self.candidate["components"]["schemas"]

    def test_identical_documents_have_no_changes(self):
        result = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(result, DiffResult(()))
        self.assertFalse(result.has_breaking_changes)

    def test_removed_path_reports_each_endpoint_as_breaking(self):
        del self.candidate["paths"]["/users/{id}"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/users/{id}", "delete", "", "endpoint_removed"),
                ("/users/{id}", "get", "", "endpoint_removed"),
            ],
        )
        self.assertTrue(all(change.severity == BREAKING for change in result.changes))
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method_is_breaking_and_added_method_is_not(self):
        operation = self.candidate["paths"]["/users/{id}"].pop("delete")
        self.candidate["paths"]["/users/{id}"]["patch"] = operation
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.method, c.kind, c.severity) for c in result.changes],
            [("delete", "endpoint_removed", BREAKING), ("patch", "endpoint_added", NON_BREAKING)],
        )

    def test_removed_response_status_is_breaking(self):
        del self.candidate["paths"]["/users/{id}"]["get"]["responses"]["404"]
        self.candidate["paths"]["/users/{id}"]["get"]["responses"]["410"] = {"description": "x"}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.location, c.kind, c.severity) for c in result.changes],
            [
                ("responses.404", "response_removed", BREAKING),
                ("responses.410", "response_added", NON_BREAKING),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_newly_required_parameters_are_breaking(self):
        parameters = self.candidate["paths"]["/users"]["get"]["parameters"]
        parameters[0]["required"] = True
        parameters.append({"name": "X-Tenant", "in": "header", "required": True})
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.location, c.kind, c.severity) for c in result.changes],
            [
                ("parameters.header.X-Tenant", "required_parameter_added", BREAKING),
                ("parameters.query.limit", "parameter_became_required", BREAKING),
            ],
        )

    def test_additive_optional_parameter_and_fields_are_non_breaking(self):
        self.candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "cursor", "in": "query"}
        )
        self.schemas["NewUser"]["properties"]["nickname"] = {"type": "string"}
        self.schemas["User"]["properties"]["email"] = {"type": "string"}
        result = diff_openapi(BASE, self.candidate)
        self.assertFalse(result.has_breaking_changes)
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "get", "parameters.query.cursor", "optional_parameter_added"),
                ("/users", "get", "responses.200.application/json[].email",
                 "response_property_added"),
                ("/users", "post", "requestBody.application/json.nickname",
                 "optional_request_field_added"),
                ("/users", "post", "responses.201.application/json.email",
                 "response_property_added"),
            ],
        )

    def test_newly_required_request_field_is_breaking(self):
        self.schemas["NewUser"]["properties"]["email"] = {"type": "string"}
        self.schemas["NewUser"]["required"] = ["name", "email", "role"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.location, c.kind) for c in result.breaking_changes],
            [
                ("requestBody.application/json.email", "required_request_field_added"),
                ("requestBody.application/json.role", "request_field_became_required"),
            ],
        )

    def test_narrowed_enum_is_breaking_and_widened_enum_is_not(self):
        role = self.schemas["NewUser"]["properties"]["role"]
        role["enum"] = ["admin", "member"]
        self.assertEqual(
            [(c.kind, c.severity) for c in diff_openapi(BASE, self.candidate).changes],
            [("enum_narrowed", BREAKING)],
        )
        role["enum"] = ["admin", "member", "guest", "owner"]
        self.assertEqual(
            [(c.kind, c.severity) for c in diff_openapi(BASE, self.candidate).changes],
            [("enum_widened", NON_BREAKING)],
        )

    def test_nested_schema_diffs(self):
        del self.schemas["User"]["properties"]["address"]["properties"]["zip"]
        nested = self.schemas["NewUser"]["properties"]["address"]
        nested["properties"]["street"] = {"type": "string"}
        nested["required"] = ["street"]
        nested["properties"]["city"]["type"] = "object"
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.method, c.location, c.kind, c.severity) for c in result.changes],
            [
                ("get", "responses.200.application/json[].address.zip",
                 "response_property_removed", BREAKING),
                ("post", "requestBody.application/json.address.city", "type_changed", BREAKING),
                ("post", "requestBody.application/json.address.street",
                 "required_request_field_added", BREAKING),
                ("post", "responses.201.application/json.address.zip",
                 "response_property_removed", BREAKING),
            ],
        )

    def test_removed_request_field_is_non_breaking(self):
        del self.schemas["NewUser"]["properties"]["role"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual([c.kind for c in result.changes], ["request_field_removed"])
        self.assertFalse(result.has_breaking_changes)

    def test_recursive_schemas_terminate(self):
        base = copy.deepcopy(BASE)
        for document in (base, self.candidate):
            node = document["components"]["schemas"]["User"]
            node["properties"]["manager"] = {"$ref": "#/components/schemas/User"}
        del self.schemas["User"]["properties"]["name"]
        result = diff_openapi(base, self.candidate)
        self.assertEqual(
            [c.location for c in result.changes],
            ["responses.200.application/json[].name", "responses.201.application/json.name"],
        )

    def test_changes_are_sorted_and_deterministic(self):
        del self.candidate["paths"]["/users/{id}"]
        self.candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        self.schemas["NewUser"]["properties"]["role"]["enum"] = ["guest"]
        first = diff_openapi(BASE, self.candidate)
        second = diff_openapi(copy.deepcopy(BASE), copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertIsInstance(first.changes[0], Change)

    def test_to_dict_includes_gate_verdict(self):
        del self.candidate["paths"]["/users"]["post"]
        payload = diff_openapi(BASE, self.candidate).to_dict()
        self.assertIs(payload["has_breaking_changes"], True)
        self.assertEqual(payload["changes"][0]["kind"], "endpoint_removed")
        self.assertEqual(payload["changes"][0]["severity"], BREAKING)

    def test_rejects_non_mapping_documents(self):
        with self.assertRaises(TypeError):
            diff_openapi(BASE, [])

    def test_rejects_unresolvable_ref(self):
        self.candidate["paths"]["/users"]["post"]["requestBody"] = {"$ref": "#/missing"}
        with self.assertRaises(ValueError):
            diff_openapi(BASE, self.candidate)


if __name__ == "__main__":
    unittest.main()
