import copy
import unittest

from repo_ready.openapi_diff_d24a6_032 import BREAKING, NON_BREAKING, diff_openapi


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
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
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
                                }
                            }
                        },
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
                    "required": ["id"],
                    "properties": {
                        "id": {"type": "integer"},
                        "email": {"type": "string"},
                        "profile": {
                            "type": "object",
                            "properties": {"bio": {"type": "string"}, "avatar": {"type": "string"}},
                        },
                    },
                }
            }
        },
    }


def _kinds(report) -> set:
    return {(change.severity, change.kind, change.path, change.method, change.location) for change in report.changes}


class TestOpenApiDiff(unittest.TestCase):
    def test_identical_documents_have_no_changes(self) -> None:
        report = diff_openapi(_spec(), _spec())
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_path_operation_and_status_code_are_breaking(self) -> None:
        candidate = _spec()
        del candidate["paths"]["/users/{id}"]
        del candidate["paths"]["/users"]["get"]
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        report = diff_openapi(_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            {
                (BREAKING, "operation_removed", "/users", "get", ""),
                (BREAKING, "response_removed", "/users", "post", "responses.400"),
                (BREAKING, "path_removed", "/users/{id}", "", ""),
            },
        )
        self.assertTrue(report.has_breaking_changes)

    def test_newly_required_parameters_are_breaking(self) -> None:
        candidate = _spec()
        candidate["paths"]["/users"]["get"]["parameters"] = [
            {"name": "limit", "in": "query", "required": True},
            {"name": "X-Tenant", "in": "header", "required": True},
        ]
        report = diff_openapi(_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            {
                (BREAKING, "parameter_became_required", "/users", "get", "parameters.query.limit"),
                (BREAKING, "required_parameter_added", "/users", "get", "parameters.header.X-Tenant"),
            },
        )

    def test_optional_parameter_added_is_non_breaking(self) -> None:
        candidate = _spec()
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "cursor", "in": "query"})
        report = diff_openapi(_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            {(NON_BREAKING, "optional_parameter_added", "/users", "get", "parameters.query.cursor")},
        )
        self.assertFalse(report.has_breaking_changes)

    def test_additive_optional_fields_are_non_breaking(self) -> None:
        candidate = _spec()
        candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"][
            "properties"
        ]["nickname"] = {"type": "string"}
        candidate["components"]["schemas"]["User"]["properties"]["created_at"] = {"type": "string"}
        candidate["paths"]["/users"]["patch"] = {"responses": {"200": {"description": "ok"}}}
        candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        report = diff_openapi(_spec(), candidate)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(
            _kinds(report),
            {
                (NON_BREAKING, "response_added", "/users", "post", "responses.409"),
                (NON_BREAKING, "optional_property_added", "/users", "post", "requestBody.application/json.nickname"),
                (NON_BREAKING, "operation_added", "/users", "patch", ""),
                (
                    NON_BREAKING,
                    "optional_property_added",
                    "/users",
                    "get",
                    "responses.200.application/json[].created_at",
                ),
            },
        )

    def test_newly_required_request_fields_are_breaking(self) -> None:
        candidate = _spec()
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["password"] = {"type": "string"}
        schema["required"] = ["name", "role", "password"]
        report = diff_openapi(_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            {
                (BREAKING, "required_property_added", "/users", "post", "requestBody.application/json.password"),
                (BREAKING, "property_became_required", "/users", "post", "requestBody.application/json.role"),
            },
        )

    def test_narrowed_enum_is_breaking_and_widened_is_not(self) -> None:
        narrowed = _spec()
        role = narrowed["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"][
            "properties"
        ]["role"]
        role["enum"] = ["admin", "member"]
        report = diff_openapi(_spec(), narrowed)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(
            _kinds(report),
            {(BREAKING, "enum_narrowed", "/users", "post", "requestBody.application/json.role")},
        )
        self.assertIn("'guest'", report.changes[0].message)

        widened = copy.deepcopy(narrowed)
        widened_role = widened["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"][
            "properties"
        ]["role"]
        widened_role["enum"] = ["admin", "member", "owner"]
        report = diff_openapi(narrowed, widened)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(report.changes[0].kind, "enum_widened")

    def test_nested_schema_diffs_through_refs_and_items(self) -> None:
        candidate = _spec()
        user = candidate["components"]["schemas"]["User"]
        del user["properties"]["profile"]["properties"]["avatar"]
        user["properties"]["profile"]["properties"]["bio"] = {"type": "integer"}
        address = candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"][
            "properties"
        ]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        report = diff_openapi(_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            {
                (BREAKING, "property_removed", "/users", "get", "responses.200.application/json[].profile.avatar"),
                (BREAKING, "type_changed", "/users", "get", "responses.200.application/json[].profile.bio"),
                (BREAKING, "required_property_added", "/users", "post", "requestBody.application/json.address.zip"),
            },
        )

    def test_removed_request_property_is_non_breaking_but_response_property_is_breaking(self) -> None:
        candidate = _spec()
        del candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"][
            "properties"
        ]["address"]
        del candidate["components"]["schemas"]["User"]["properties"]["email"]
        report = diff_openapi(_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            {
                (BREAKING, "property_removed", "/users", "get", "responses.200.application/json[].email"),
                (NON_BREAKING, "property_removed", "/users", "post", "requestBody.application/json.address"),
            },
        )

    def test_changes_are_sorted_deterministically(self) -> None:
        candidate = _spec()
        del candidate["paths"]["/users/{id}"]
        candidate["paths"]["/orders"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        reversed_candidate = dict(candidate, paths=dict(reversed(list(candidate["paths"].items()))))

        report = diff_openapi(_spec(), candidate)
        self.assertEqual(report, diff_openapi(_spec(), reversed_candidate))
        self.assertEqual(
            [(change.path, change.method, change.kind) for change in report.changes],
            [
                ("/orders", "", "path_added"),
                ("/users", "get", "optional_parameter_added"),
                ("/users", "post", "response_added"),
                ("/users/{id}", "", "path_removed"),
            ],
        )
        self.assertEqual(report.to_dict()["has_breaking_changes"], True)

    def test_recursive_schemas_terminate(self) -> None:
        base = _spec()
        base["components"]["schemas"]["User"]["properties"]["manager"] = {"$ref": "#/components/schemas/User"}
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["User"]["properties"]["team"] = {"type": "string"}
        report = diff_openapi(base, candidate)
        self.assertEqual(
            [change.location for change in report.changes],
            ["responses.200.application/json[].team"],
        )

    def test_rejects_non_openapi3_documents(self) -> None:
        with self.assertRaises(ValueError):
            diff_openapi({"openapi": "2.0"}, _spec())
        with self.assertRaises(TypeError):
            diff_openapi(_spec(), ["not", "a", "dict"])


if __name__ == "__main__":
    unittest.main()
