import copy
import unittest

from repo_ready.openapi_diff_m23_b08 import (
    BREAKING,
    NON_BREAKING,
    ChangeRecord,
    diff_openapi,
)


def _json(schema):
    return {"content": {"application/json": {"schema": schema}}}


BASE = {
    "openapi": "3.0.3",
    "info": {"title": "pets", "version": "1"},
    "paths": {
        "/pets": {
            "get": {
                "parameters": [{"name": "limit", "in": "query"}],
                "responses": {
                    "200": _json({"type": "array", "items": {"$ref": "#/components/schemas/Pet"}}),
                    "400": {"description": "bad request"},
                },
            },
            "post": {
                "requestBody": _json(
                    {
                        "type": "object",
                        "required": ["name"],
                        "properties": {
                            "name": {"type": "string"},
                            "status": {"type": "string", "enum": ["available", "sold"]},
                            "owner": {
                                "type": "object",
                                "properties": {"email": {"type": "string"}},
                            },
                        },
                    }
                ),
                "responses": {"201": _json({"$ref": "#/components/schemas/Pet"})},
            },
        },
        "/pets/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": _json({"$ref": "#/components/schemas/Pet"})}},
            "delete": {"responses": {"204": {"description": "deleted"}}},
        },
        "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
    },
    "components": {
        "schemas": {
            "Pet": {
                "type": "object",
                "required": ["id"],
                "properties": {
                    "id": {"type": "integer"},
                    "name": {"type": "string"},
                    "tag": {
                        "type": "object",
                        "properties": {"label": {"type": "string"}, "color": {"type": "string"}},
                    },
                },
            }
        }
    },
}


def _kinds(result):
    return [(c.path, c.method, c.location, c.kind, c.severity) for c in result.changes]


class TestDiffOpenApi(unittest.TestCase):
    def setUp(self):
        self.candidate = copy.deepcopy(BASE)

    def test_identical_documents_have_no_changes(self):
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_removed_path_and_operation_are_breaking(self):
        del self.candidate["paths"]["/health"]
        del self.candidate["paths"]["/pets/{id}"]["delete"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/health", "", "", "path_removed", BREAKING),
                ("/pets/{id}", "delete", "", "operation_removed", BREAKING),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_added_path_and_operation_are_non_breaking(self):
        self.candidate["paths"]["/owners"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        self.candidate["paths"]["/health"]["head"] = {"responses": {"200": {"description": "ok"}}}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/health", "head", "", "operation_added", NON_BREAKING),
                ("/owners", "", "", "path_added", NON_BREAKING),
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_newly_required_parameters_are_breaking(self):
        get = self.candidate["paths"]["/pets"]["get"]
        get["parameters"][0]["required"] = True
        get["parameters"].append({"name": "X-Tenant", "in": "header", "required": True})
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/pets", "get", "parameter.header.X-Tenant", "required_parameter_added", BREAKING),
                ("/pets", "get", "parameter.query.limit", "parameter_became_required", BREAKING),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_optional_parameter_added_and_removed_are_non_breaking(self):
        get = self.candidate["paths"]["/pets"]["get"]
        get["parameters"] = [{"name": "offset", "in": "query"}]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/pets", "get", "parameter.query.limit", "parameter_removed", NON_BREAKING),
                ("/pets", "get", "parameter.query.offset", "optional_parameter_added", NON_BREAKING),
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_additive_optional_request_field_is_non_breaking(self):
        schema = self.candidate["paths"]["/pets"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]
        schema["properties"]["nickname"] = {"type": "string"}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "/pets", "post", "request.application/json.nickname",
                    "request_optional_property_added", NON_BREAKING,
                )
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self):
        schema = self.candidate["paths"]["/pets"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]
        schema["properties"]["species"] = {"type": "string"}
        schema["required"] = ["name", "species", "status"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "/pets", "post", "request.application/json.species",
                    "request_required_property_added", BREAKING,
                ),
                (
                    "/pets", "post", "request.application/json.status",
                    "request_property_became_required", BREAKING,
                ),
            ],
        )

    def test_narrowed_enum_is_breaking_and_widened_is_not(self):
        props = self.candidate["paths"]["/pets"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]
        props["status"]["enum"] = ["available", "pending"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/pets", "post", "request.application/json.status", "enum_narrowed", BREAKING),
                ("/pets", "post", "request.application/json.status", "enum_widened", NON_BREAKING),
            ],
        )
        self.assertIn('"sold"', result.changes[0].message)

    def test_nested_request_field_diff(self):
        owner = self.candidate["paths"]["/pets"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["owner"]
        owner["properties"]["phone"] = {"type": "string"}
        owner["required"] = ["phone"]
        owner["properties"]["email"]["type"] = "object"
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/pets", "post", "request.application/json.owner.email", "type_changed", BREAKING),
                (
                    "/pets", "post", "request.application/json.owner.phone",
                    "request_required_property_added", BREAKING,
                ),
            ],
        )

    def test_removed_nested_response_property_via_ref_is_breaking(self):
        tag = self.candidate["components"]["schemas"]["Pet"]["properties"]["tag"]
        del tag["properties"]["color"]
        tag["properties"]["size"] = {"type": "string"}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "/pets", "get", "response.200.application/json[].tag.color",
                    "response_property_removed", BREAKING,
                ),
                (
                    "/pets", "get", "response.200.application/json[].tag.size",
                    "response_optional_property_added", NON_BREAKING,
                ),
                (
                    "/pets", "post", "response.201.application/json.tag.color",
                    "response_property_removed", BREAKING,
                ),
                (
                    "/pets", "post", "response.201.application/json.tag.size",
                    "response_optional_property_added", NON_BREAKING,
                ),
                (
                    "/pets/{id}", "get", "response.200.application/json.tag.color",
                    "response_property_removed", BREAKING,
                ),
                (
                    "/pets/{id}", "get", "response.200.application/json.tag.size",
                    "response_optional_property_added", NON_BREAKING,
                ),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_response_status_codes(self):
        responses = self.candidate["paths"]["/pets"]["get"]["responses"]
        del responses["400"]
        responses["422"] = {"description": "invalid"}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/pets", "get", "response.400", "response_status_removed", BREAKING),
                ("/pets", "get", "response.422", "response_status_added", NON_BREAKING),
            ],
        )

    def test_recursive_schema_terminates(self):
        node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        base = copy.deepcopy(BASE)
        base["components"]["schemas"]["Node"] = node
        base["paths"]["/tree"] = {
            "get": {"responses": {"200": _json({"$ref": "#/components/schemas/Node"})}}
        }
        self.assertEqual(diff_openapi(base, copy.deepcopy(base)).changes, ())

    def test_result_is_sorted_and_deterministic(self):
        del self.candidate["paths"]["/health"]
        self.candidate["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        self.candidate["paths"]["/pets"]["get"]["responses"]["404"] = {"description": "x"}
        first = diff_openapi(BASE, self.candidate)
        second = diff_openapi(copy.deepcopy(BASE), copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertIsInstance(first.changes[0], ChangeRecord)
        payload = first.to_dict()
        self.assertIs(payload["has_breaking_changes"], True)
        self.assertEqual(len(payload["changes"]), 3)

    def test_rejects_non_mapping(self):
        with self.assertRaises(TypeError):
            diff_openapi([], BASE)


if __name__ == "__main__":
    unittest.main()
