import copy
import unittest

from repo_ready.openapi_diff_d24a6_095 import (
    BREAKING,
    NON_BREAKING,
    Change,
    diff_openapi,
)


def _spec() -> dict:
    return {
        "openapi": "3.0.3",
        "paths": {
            "/users": {
                "get": {
                    "parameters": [
                        {"name": "limit", "in": "query", "schema": {"type": "integer"}},
                    ],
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
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/NewUser"}
                            }
                        }
                    },
                    "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
                },
            },
            "/users/{id}": {
                "parameters": [{"name": "id", "in": "path", "required": True}],
                "delete": {"responses": {"204": {"description": "deleted"}}},
            },
        },
        "components": {
            "schemas": {
                "User": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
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


def _kinds(report) -> list:
    return [(c.path, c.method, c.location, c.kind, c.severity) for c in report.changes]


class TestOpenApiDiff(unittest.TestCase):
    def test_identical_specs_have_no_changes(self) -> None:
        report = diff_openapi(_spec(), _spec())
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_endpoint_and_operation_are_breaking(self) -> None:
        candidate = _spec()
        del candidate["paths"]["/users/{id}"]
        del candidate["paths"]["/users"]["post"]
        report = diff_openapi(_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/users", "post", "", "operation_removed", BREAKING),
                ("/users/{id}", "", "", "endpoint_removed", BREAKING),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_added_endpoint_and_operation_are_non_breaking(self) -> None:
        candidate = _spec()
        candidate["paths"]["/teams"] = {"get": {"responses": {"200": {}}}}
        candidate["paths"]["/users/{id}"]["get"] = {"responses": {"200": {}}}
        report = diff_openapi(_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/teams", "", "", "endpoint_added", NON_BREAKING),
                ("/users/{id}", "get", "", "operation_added", NON_BREAKING),
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_newly_required_parameters_are_breaking(self) -> None:
        candidate = _spec()
        parameters = candidate["paths"]["/users"]["get"]["parameters"]
        parameters[0]["required"] = True
        parameters.append({"name": "X-Tenant", "in": "header", "required": True})
        parameters.append({"name": "sort", "in": "query"})
        report = diff_openapi(_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/users", "get", "parameter.header.X-Tenant", "required_parameter_added", BREAKING),
                ("/users", "get", "parameter.query.limit", "parameter_became_required", BREAKING),
                ("/users", "get", "parameter.query.sort", "optional_parameter_added", NON_BREAKING),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_additive_optional_request_field_is_non_breaking(self) -> None:
        candidate = _spec()
        candidate["components"]["schemas"]["NewUser"]["properties"]["nickname"] = {"type": "string"}
        report = diff_openapi(_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                (
                    "/users",
                    "post",
                    "requestBody[application/json].nickname",
                    "request_field_added",
                    NON_BREAKING,
                )
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self) -> None:
        candidate = _spec()
        new_user = candidate["components"]["schemas"]["NewUser"]
        new_user["properties"]["email"] = {"type": "string"}
        new_user["required"] = ["name", "email", "role"]
        report = diff_openapi(_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/users", "post", "requestBody[application/json].email",
                 "request_field_required", BREAKING),
                ("/users", "post", "requestBody[application/json].role",
                 "request_field_became_required", BREAKING),
            ],
        )

    def test_narrowed_enum_is_breaking_and_widened_is_not(self) -> None:
        candidate = _spec()
        role = candidate["components"]["schemas"]["NewUser"]["properties"]["role"]
        role["enum"] = ["admin", "member", "owner"]
        report = diff_openapi(_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/users", "post", "requestBody[application/json].role", "enum_narrowed", BREAKING),
                ("/users", "post", "requestBody[application/json].role", "enum_widened",
                 NON_BREAKING),
            ],
        )
        self.assertIn("'guest'", report.changes[0].message)

    def test_nested_schema_diffs(self) -> None:
        candidate = _spec()
        schemas = candidate["components"]["schemas"]
        del schemas["User"]["properties"]["address"]["properties"]["zip"]
        schemas["User"]["properties"]["address"]["properties"]["country"] = {"type": "string"}
        nested = schemas["NewUser"]["properties"]["address"]
        nested["properties"]["zip"] = {"type": "string"}
        nested["required"] = ["zip"]
        report = diff_openapi(_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/users", "get", "responses.200[application/json][].address.country",
                 "response_field_added", NON_BREAKING),
                ("/users", "get", "responses.200[application/json][].address.zip",
                 "response_field_removed", BREAKING),
                ("/users", "post", "requestBody[application/json].address.zip",
                 "request_field_required", BREAKING),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_response_status_codes(self) -> None:
        candidate = _spec()
        responses = candidate["paths"]["/users"]["post"]["responses"]
        del responses["400"]
        responses["409"] = {"description": "conflict"}
        report = diff_openapi(_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/users", "post", "responses.400", "response_status_removed", BREAKING),
                ("/users", "post", "responses.409", "response_status_added", NON_BREAKING),
            ],
        )

    def test_recursive_schema_terminates(self) -> None:
        base = _spec()
        base["components"]["schemas"]["User"]["properties"]["manager"] = {
            "$ref": "#/components/schemas/User"
        }
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["User"]["properties"]["email"] = {"type": "string"}
        report = diff_openapi(base, candidate)
        self.assertEqual(
            [c.location for c in report.changes],
            ["responses.200[application/json][].email"],
        )

    def test_changes_are_sorted_and_deterministic(self) -> None:
        candidate = _spec()
        del candidate["paths"]["/users/{id}"]
        candidate["paths"]["/a"] = {}
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "q", "in": "query", "required": True}
        )
        first = diff_openapi(_spec(), candidate)
        second = diff_openapi(copy.deepcopy(_spec()), copy.deepcopy(candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertIsInstance(first.changes[0], Change)
        self.assertEqual([c.path for c in first.changes], ["/a", "/users", "/users/{id}"])

    def test_rejects_non_mapping_documents(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], _spec())


if __name__ == "__main__":
    unittest.main()
