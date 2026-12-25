import copy
import unittest

from repo_ready.openapi_diff_d25o3_138 import diff_openapi


def _spec() -> dict:
    return {
        "openapi": "3.0.3",
        "paths": {
            "/users": {
                "get": {
                    "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                    "responses": {
                        "200": {
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "type": "array",
                                        "items": {"$ref": "#/components/schemas/User"},
                                    }
                                }
                            }
                        }
                    },
                },
                "post": {
                    "requestBody": {
                        "content": {
                            "application/json": {"schema": {"$ref": "#/components/schemas/NewUser"}}
                        }
                    },
                    "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
                },
            },
            "/users/{id}": {
                "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
                "delete": {"responses": {"204": {"description": "deleted"}}},
            },
        },
        "components": {
            "schemas": {
                "User": {
                    "type": "object",
                    "required": ["id"],
                    "properties": {
                        "id": {"type": "string"},
                        "email": {"type": "string"},
                        "address": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
                        },
                    },
                },
                "NewUser": {
                    "type": "object",
                    "required": ["email"],
                    "properties": {
                        "email": {"type": "string"},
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


def _kinds(diff) -> list[tuple]:
    return [(c.path, c.method, c.location, c.kind, c.breaking) for c in diff.changes]


class OpenApiDiffTest(unittest.TestCase):
    def setUp(self) -> None:
        self.base = _spec()
        self.candidate = copy.deepcopy(self.base)

    def test_identical_specs_have_no_changes(self) -> None:
        diff = diff_openapi(self.base, self.candidate)
        self.assertEqual(diff.changes, ())
        self.assertFalse(diff.has_breaking_changes)

    def test_removed_path_and_operation_are_breaking(self) -> None:
        del self.candidate["paths"]["/users/{id}"]
        del self.candidate["paths"]["/users"]["post"]
        diff = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("/users", "post", "", "operation_removed", True),
                ("/users/{id}", None, "", "path_removed", True),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_added_path_and_operation_are_non_breaking(self) -> None:
        self.candidate["paths"]["/teams"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        self.candidate["paths"]["/users/{id}"]["get"] = {"responses": {"200": {"description": "ok"}}}
        diff = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("/teams", None, "", "path_added", False),
                ("/users/{id}", "get", "", "operation_added", False),
            ],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_removed_response_status_code_is_breaking(self) -> None:
        responses = self.candidate["paths"]["/users"]["post"]["responses"]
        del responses["400"]
        responses["409"] = {"description": "conflict"}
        diff = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("/users", "post", "responses.400", "response_removed", True),
                ("/users", "post", "responses.409", "response_added", False),
            ],
        )

    def test_newly_required_parameters_are_breaking(self) -> None:
        params = self.candidate["paths"]["/users"]["get"]["parameters"]
        params[0]["required"] = True
        params.append({"name": "tenant", "in": "header", "required": True})
        params.append({"name": "sort", "in": "query"})
        diff = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("/users", "get", "parameters.header.tenant", "parameter_added_required", True),
                ("/users", "get", "parameters.query.limit", "parameter_became_required", True),
                ("/users", "get", "parameters.query.sort", "parameter_added_optional", False),
            ],
        )

    def test_operation_parameter_overrides_path_level_parameter(self) -> None:
        self.candidate["paths"]["/users/{id}"]["delete"]["parameters"] = [
            {"name": "id", "in": "path", "required": True, "schema": {"type": "integer"}}
        ]
        diff = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(diff), [("/users/{id}", "delete", "parameters.path.id", "type_changed", True)]
        )

    def test_additive_optional_request_field_is_non_breaking(self) -> None:
        new_user = self.candidate["components"]["schemas"]["NewUser"]
        new_user["properties"]["nickname"] = {"type": "string"}
        diff = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [("/users", "post", "requestBody.application/json.nickname", "field_added_optional", False)],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self) -> None:
        new_user = self.candidate["components"]["schemas"]["NewUser"]
        new_user["properties"]["password"] = {"type": "string"}
        new_user["required"] = ["email", "password", "role"]
        diff = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("/users", "post", "requestBody.application/json.password", "field_added_required", True),
                ("/users", "post", "requestBody.application/json.role", "field_became_required", True),
            ],
        )

    def test_narrowed_request_enum_is_breaking_and_widened_is_not(self) -> None:
        role = self.candidate["components"]["schemas"]["NewUser"]["properties"]["role"]
        role["enum"] = ["admin", "member", "owner"]
        diff = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("/users", "post", "requestBody.application/json.role", "enum_narrowed", True),
                ("/users", "post", "requestBody.application/json.role", "enum_widened", False),
            ],
        )
        self.assertIn("'guest'", diff.changes[0].message)

    def test_removed_response_property_is_breaking(self) -> None:
        del self.candidate["components"]["schemas"]["User"]["properties"]["email"]
        diff = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [("/users", "get", "responses.200.application/json[].email", "field_removed", True)],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_nested_schema_diffs_are_reported_with_full_location(self) -> None:
        schemas = self.candidate["components"]["schemas"]
        del schemas["User"]["properties"]["address"]["properties"]["zip"]
        schemas["User"]["properties"]["address"]["properties"]["country"] = {"type": "string"}
        address = schemas["NewUser"]["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        diff = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("/users", "get", "responses.200.application/json[].address.country", "field_added_optional", False),
                ("/users", "get", "responses.200.application/json[].address.zip", "field_removed", True),
                ("/users", "post", "requestBody.application/json.address.zip", "field_added_required", True),
            ],
        )

    def test_recursive_schemas_terminate(self) -> None:
        for spec in (self.base, self.candidate):
            spec["components"]["schemas"]["User"]["properties"]["manager"] = {
                "$ref": "#/components/schemas/User"
            }
        self.candidate["components"]["schemas"]["User"]["properties"]["age"] = {"type": "integer"}
        diff = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [("/users", "get", "responses.200.application/json[].age", "field_added_optional", False)],
        )

    def test_changes_are_deterministic_and_serializable(self) -> None:
        del self.candidate["paths"]["/users/{id}"]
        self.candidate["paths"]["/teams"] = {}
        self.candidate["components"]["schemas"]["NewUser"]["properties"]["nickname"] = {"type": "string"}
        first = diff_openapi(self.base, self.candidate).to_dict()
        reordered = dict(reversed(list(self.candidate["paths"].items())))
        second = diff_openapi(self.base, {**self.candidate, "paths": reordered}).to_dict()
        self.assertEqual(first, second)
        self.assertTrue(first["has_breaking_changes"])
        self.assertEqual(
            [change["kind"] for change in first["changes"]],
            ["path_added", "field_added_optional", "path_removed"],
        )

    def test_rejects_non_mapping_documents(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], {})


if __name__ == "__main__":
    unittest.main()
