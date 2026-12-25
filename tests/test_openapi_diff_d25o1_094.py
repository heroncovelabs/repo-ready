import copy
import unittest

from repo_ready.openapi_diff_d25o1_094 import ChangeRecord, diff_openapi


def _base_spec() -> dict:
    return {
        "openapi": "3.0.3",
        "paths": {
            "/users": {
                "get": {
                    "parameters": [{"name": "limit", "in": "query"}],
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
                                "schema": {
                                    "type": "object",
                                    "required": ["name"],
                                    "properties": {
                                        "name": {"type": "string"},
                                        "role": {"type": "string", "enum": ["admin", "user"]},
                                        "address": {
                                            "type": "object",
                                            "properties": {"city": {"type": "string"}},
                                        },
                                    },
                                }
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
                        "id": {"type": "integer"},
                        "profile": {
                            "type": "object",
                            "properties": {
                                "email": {"type": "string"},
                                "nickname": {"type": "string"},
                            },
                        },
                    },
                }
            }
        },
    }


def _kinds(report) -> list[tuple[str, str, str, str]]:
    return [(c.path, c.method, c.location, c.kind) for c in report.changes]


class DiffOpenApiTest(unittest.TestCase):
    def setUp(self) -> None:
        self.base = _base_spec()
        self.candidate = copy.deepcopy(self.base)

    def test_identical_documents_have_no_changes(self) -> None:
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_path_is_breaking_for_each_operation(self) -> None:
        del self.candidate["paths"]["/users/{id}"]
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            report.changes,
            (
                ChangeRecord(
                    "/users/{id}", "delete", "", "endpoint_removed", True,
                    "DELETE /users/{id} was removed",
                ),
            ),
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method_is_breaking_and_added_method_is_not(self) -> None:
        operations = self.candidate["paths"]["/users"]
        operations["put"] = operations.pop("post")
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.method, c.kind, c.breaking) for c in report.changes],
            [("post", "endpoint_removed", True), ("put", "endpoint_added", False)],
        )

    def test_removed_status_code_is_breaking(self) -> None:
        responses = self.candidate["paths"]["/users"]["post"]["responses"]
        del responses["400"]
        responses["409"] = {"description": "conflict"}
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.location, c.kind, c.breaking) for c in report.changes],
            [
                ("response[400]", "response_removed", True),
                ("response[409]", "response_added", False),
            ],
        )

    def test_integer_status_codes_match_string_codes(self) -> None:
        responses = self.candidate["paths"]["/users/{id}"]["delete"]["responses"]
        responses[204] = responses.pop("204")
        self.assertEqual(diff_openapi(self.base, self.candidate).changes, ())

    def test_newly_required_parameters_are_breaking(self) -> None:
        get = self.candidate["paths"]["/users"]["get"]
        get["parameters"] = [
            {"name": "limit", "in": "query", "required": True},
            {"name": "X-Tenant", "in": "header", "required": True},
        ]
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.location, c.kind, c.breaking) for c in report.changes],
            [
                ("parameter[header:X-Tenant]", "parameter_required", True),
                ("parameter[query:limit]", "parameter_required", True),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_additive_optional_parameter_is_not_breaking(self) -> None:
        self.candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "offset", "in": "query", "required": False}
        )
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(report),
            [("/users", "get", "parameter[query:offset]", "parameter_added")],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_path_level_parameter_is_overridden_by_operation(self) -> None:
        item = self.candidate["paths"]["/users/{id}"]
        item["parameters"].append({"name": "force", "in": "query", "required": True})
        item["delete"]["parameters"] = [{"name": "force", "in": "query", "required": False}]
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual([c.kind for c in report.changes], ["parameter_added"])

    def test_newly_required_request_field_is_breaking(self) -> None:
        schema = self.candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]
        schema["required"] = ["name", "role"]
        schema["properties"]["team"] = {"type": "string"}
        schema["required"].append("team")
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.location, c.kind, c.breaking) for c in report.changes],
            [
                ("request[application/json].role", "request_field_required", True),
                ("request[application/json].team", "request_field_required", True),
            ],
        )

    def test_additive_optional_request_field_is_not_breaking(self) -> None:
        schema = self.candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]
        schema["properties"]["nickname"] = {"type": "string"}
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.location, c.kind, c.breaking) for c in report.changes],
            [("request[application/json].nickname", "request_field_added", False)],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_enum_narrowing_is_breaking_and_widening_is_not(self) -> None:
        properties = self.candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]
        properties["role"]["enum"] = ["user", "guest"]
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.kind, c.breaking, c.message) for c in report.changes],
            [
                ("enum_narrowed", True, "enum values removed: 'admin'"),
                ("enum_widened", False, "enum values added: 'guest'"),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_nested_request_schema_diffs(self) -> None:
        address = self.candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["properties"]["city"] = {"type": "integer"}
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.location, c.kind, c.breaking) for c in report.changes],
            [
                ("request[application/json].address.city", "type_changed", True),
                ("request[application/json].address.zip", "request_field_added", False),
            ],
        )

    def test_nested_response_property_removal_through_ref_is_breaking(self) -> None:
        profile = self.candidate["components"]["schemas"]["User"]["properties"]["profile"]
        del profile["properties"]["nickname"]
        profile["properties"]["avatar"] = {"type": "string"}
        report = diff_openapi(self.base, self.candidate)
        prefix = "response[200][application/json][].profile"
        self.assertEqual(
            [(c.location, c.kind, c.breaking) for c in report.changes],
            [
                (f"{prefix}.avatar", "response_field_added", False),
                (f"{prefix}.nickname", "response_field_removed", True),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_recursive_schema_references_terminate(self) -> None:
        for spec in (self.base, self.candidate):
            spec["components"]["schemas"]["User"]["properties"]["manager"] = {
                "$ref": "#/components/schemas/User"
            }
        del self.candidate["components"]["schemas"]["User"]["properties"]["id"]
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.location, c.kind) for c in report.changes],
            [("response[200][application/json][].id", "response_field_removed")],
        )

    def test_changes_are_sorted_and_deterministic(self) -> None:
        del self.candidate["paths"]["/users/{id}"]
        self.candidate["paths"]["/teams"] = {"get": {"responses": {"200": {}}}}
        self.candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        first = diff_openapi(self.base, self.candidate)
        second = diff_openapi(copy.deepcopy(self.base), copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertEqual(
            _kinds(first),
            [
                ("/teams", "get", "", "endpoint_added"),
                ("/users", "get", "parameter[query:limit]", "parameter_required"),
                ("/users/{id}", "delete", "", "endpoint_removed"),
            ],
        )

    def test_rejects_non_mapping_documents(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi("{}", self.candidate)


if __name__ == "__main__":
    unittest.main()
