import copy
import unittest

from repo_ready.openapi_diff_d25o5_026 import ApiChange, diff_openapi


def _base_spec() -> dict:
    return {
        "openapi": "3.0.3",
        "info": {"title": "Pets", "version": "1.0.0"},
        "paths": {
            "/pets": {
                "get": {
                    "parameters": [
                        {"name": "limit", "in": "query", "schema": {"type": "integer"}},
                    ],
                    "responses": {
                        "200": {
                            "description": "ok",
                            "content": {
                                "application/json": {
                                    "schema": {"type": "array", "items": {"$ref": "#/components/schemas/Pet"}}
                                }
                            },
                        }
                    },
                },
                "post": {
                    "requestBody": {
                        "required": True,
                        "content": {"application/json": {"schema": {"$ref": "#/components/schemas/NewPet"}}},
                    },
                    "responses": {"201": {"description": "created"}},
                },
            },
            "/pets/{id}": {
                "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
                "delete": {"responses": {"204": {"description": "gone"}}},
            },
        },
        "components": {
            "schemas": {
                "Pet": {
                    "type": "object",
                    "required": ["id"],
                    "properties": {
                        "id": {"type": "string"},
                        "name": {"type": "string"},
                        "owner": {
                            "type": "object",
                            "properties": {"email": {"type": "string"}, "phone": {"type": "string"}},
                        },
                    },
                },
                "NewPet": {
                    "type": "object",
                    "required": ["name"],
                    "properties": {
                        "name": {"type": "string"},
                        "status": {"type": "string", "enum": ["available", "pending", "sold"]},
                        "owner": {"type": "object", "properties": {"email": {"type": "string"}}},
                    },
                },
            }
        },
    }


def _kinds(report) -> list[tuple[str, str, str, str, bool]]:
    return [(c.path, c.method, c.location, c.kind, c.breaking) for c in report.changes]


class TestOpenApiDiff(unittest.TestCase):
    def setUp(self) -> None:
        self.base = _base_spec()
        self.candidate = copy.deepcopy(self.base)

    def test_identical_specs_have_no_changes(self) -> None:
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_endpoint_and_path_are_breaking(self) -> None:
        del self.candidate["paths"]["/pets"]["post"]
        del self.candidate["paths"]["/pets/{id}"]
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/pets", "POST", "operation", "endpoint_removed", True),
                ("/pets/{id}", "DELETE", "operation", "endpoint_removed", True),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_added_endpoint_is_not_breaking(self) -> None:
        self.candidate["paths"]["/pets/{id}"]["get"] = {"responses": {"200": {"description": "ok"}}}
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(_kinds(report), [("/pets/{id}", "GET", "operation", "endpoint_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_newly_required_parameter_is_breaking(self) -> None:
        self.candidate["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        self.candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "X-Tenant", "in": "header", "required": True, "schema": {"type": "string"}}
        )
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/pets", "GET", "parameters[header:X-Tenant]", "parameter_added", True),
                ("/pets", "GET", "parameters[query:limit]", "parameter_required", True),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_optional_parameter_added_and_removed_parameter(self) -> None:
        self.candidate["paths"]["/pets"]["get"]["parameters"] = [
            {"name": "offset", "in": "query", "schema": {"type": "integer"}}
        ]
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/pets", "GET", "parameters[query:limit]", "parameter_removed", True),
                ("/pets", "GET", "parameters[query:offset]", "parameter_added", False),
            ],
        )

    def test_newly_required_request_field_is_breaking(self) -> None:
        new_pet = self.candidate["components"]["schemas"]["NewPet"]
        new_pet["required"] = ["name", "status"]
        new_pet["properties"]["tag"] = {"type": "string"}
        new_pet["properties"]["age"] = {"type": "integer"}
        new_pet["required"].append("age")
        report = diff_openapi(self.base, self.candidate)
        location = "requestBody[application/json]"
        self.assertEqual(
            _kinds(report),
            [
                ("/pets", "POST", f"{location}.age", "request_field_added", True),
                ("/pets", "POST", f"{location}.status", "request_field_required", True),
                ("/pets", "POST", f"{location}.tag", "request_field_added", False),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_additive_optional_fields_are_not_breaking(self) -> None:
        schemas = self.candidate["components"]["schemas"]
        schemas["NewPet"]["properties"]["tag"] = {"type": "string"}
        schemas["Pet"]["properties"]["createdAt"] = {"type": "string"}
        self.candidate["paths"]["/pets"]["get"]["responses"]["404"] = {"description": "missing"}
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/pets", "GET", "responses[200][application/json][].createdAt", "response_property_added", False),
                ("/pets", "GET", "responses[404]", "response_added", False),
                ("/pets", "POST", "requestBody[application/json].tag", "request_field_added", False),
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_narrowed_enum_is_breaking_and_widened_is_not(self) -> None:
        status = self.candidate["components"]["schemas"]["NewPet"]["properties"]["status"]
        status["enum"] = ["available", "sold", "archived"]
        report = diff_openapi(self.base, self.candidate)
        location = "requestBody[application/json].status"
        self.assertEqual(
            _kinds(report),
            [
                ("/pets", "POST", location, "enum_narrowed", True),
                ("/pets", "POST", location, "enum_widened", False),
            ],
        )
        self.assertIn('"pending"', report.changes[0].message)

    def test_removed_response_status_and_property_are_breaking(self) -> None:
        del self.candidate["paths"]["/pets"]["post"]["responses"]["201"]
        self.candidate["paths"]["/pets"]["post"]["responses"]["200"] = {"description": "ok"}
        del self.candidate["components"]["schemas"]["Pet"]["properties"]["name"]
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/pets", "GET", "responses[200][application/json][].name", "response_property_removed", True),
                ("/pets", "POST", "responses[200]", "response_added", False),
                ("/pets", "POST", "responses[201]", "response_removed", True),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_nested_schema_diffs(self) -> None:
        schemas = self.candidate["components"]["schemas"]
        del schemas["Pet"]["properties"]["owner"]["properties"]["phone"]
        schemas["Pet"]["properties"]["owner"]["properties"]["address"] = {
            "type": "object",
            "properties": {"city": {"type": "string"}},
        }
        request_owner = schemas["NewPet"]["properties"]["owner"]
        request_owner["properties"]["name"] = {"type": "string"}
        request_owner["required"] = ["name"]
        request_owner["properties"]["email"]["type"] = "integer"
        report = diff_openapi(self.base, self.candidate)
        response = "responses[200][application/json][].owner"
        request = "requestBody[application/json].owner"
        self.assertEqual(
            _kinds(report),
            [
                ("/pets", "GET", f"{response}.address", "response_property_added", False),
                ("/pets", "GET", f"{response}.phone", "response_property_removed", True),
                ("/pets", "POST", f"{request}.email", "type_changed", True),
                ("/pets", "POST", f"{request}.name", "request_field_added", True),
            ],
        )

    def test_recursive_schemas_terminate(self) -> None:
        node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        self.base["components"]["schemas"]["Node"] = node
        self.base["paths"]["/tree"] = {
            "get": {
                "responses": {
                    "200": {
                        "description": "ok",
                        "content": {"application/json": {"schema": {"$ref": "#/components/schemas/Node"}}},
                    }
                }
            }
        }
        candidate = copy.deepcopy(self.base)
        candidate["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        report = diff_openapi(self.base, candidate)
        self.assertEqual(
            _kinds(report),
            [("/tree", "GET", "responses[200][application/json].label", "response_property_added", False)],
        )

    def test_changes_are_sorted_and_deterministic(self) -> None:
        del self.candidate["paths"]["/pets/{id}"]
        self.candidate["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        self.candidate["components"]["schemas"]["NewPet"]["properties"]["tag"] = {"type": "string"}
        first = diff_openapi(self.base, self.candidate)
        second = diff_openapi(copy.deepcopy(self.base), copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertTrue(all(isinstance(change, ApiChange) for change in first.changes))
        self.assertEqual(first.to_dict()["has_breaking_changes"], True)
        self.assertEqual(len(first.breaking_changes), 2)

    def test_rejects_non_mapping_documents(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], self.candidate)

    def test_unresolvable_ref_raises(self) -> None:
        self.candidate["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"] = {
            "$ref": "#/components/schemas/Missing"
        }
        with self.assertRaises(ValueError):
            diff_openapi(self.base, self.candidate)


if __name__ == "__main__":
    unittest.main()
