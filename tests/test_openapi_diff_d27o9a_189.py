import copy
import unittest

from repo_ready.openapi_diff_d27o9a_189 import ApiChange, DiffReport, diff_openapi


def _base_spec() -> dict:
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
                                "schema": {
                                    "type": "object",
                                    "required": ["name"],
                                    "properties": {
                                        "name": {"type": "string"},
                                        "role": {"type": "string", "enum": ["admin", "member"]},
                                        "address": {
                                            "type": "object",
                                            "properties": {
                                                "city": {"type": "string"},
                                            },
                                        },
                                    },
                                }
                            }
                        }
                    },
                    "responses": {"201": {"description": "created"}, "400": {}},
                },
            },
            "/users/{id}": {
                "parameters": [
                    {"name": "id", "in": "path", "required": True, "schema": {"type": "string"}},
                ],
                "get": {"responses": {"200": {}}},
                "delete": {"responses": {"204": {}}},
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
                        "profile": {
                            "type": "object",
                            "properties": {"nickname": {"type": "string"}},
                        },
                    },
                }
            }
        },
    }


def _kinds(report: DiffReport) -> list[tuple[str, str, str, str, str, bool]]:
    return [
        (c.path, c.method, c.location, c.field, c.kind, c.breaking) for c in report.changes
    ]


def _post_body(spec: dict) -> dict:
    return spec["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"][
        "schema"
    ]


class TestOpenApiDiff(unittest.TestCase):
    def setUp(self) -> None:
        self.base = _base_spec()
        self.candidate = copy.deepcopy(self.base)

    def test_identical_documents_have_no_changes(self) -> None:
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_path_is_breaking(self) -> None:
        del self.candidate["paths"]["/users/{id}"]
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(report), [("/users/{id}", "", "", "", "endpoint_removed", True)]
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method_is_breaking_and_added_method_is_not(self) -> None:
        item = self.candidate["paths"]["/users/{id}"]
        del item["delete"]
        item["patch"] = {"responses": {"200": {}}}
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/users/{id}", "delete", "", "", "operation_removed", True),
                ("/users/{id}", "patch", "", "", "operation_added", False),
            ],
        )

    def test_added_path_is_not_breaking(self) -> None:
        self.candidate["paths"]["/health"] = {"get": {"responses": {"200": {}}}}
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(_kinds(report), [("/health", "", "", "", "endpoint_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_response_status_is_breaking(self) -> None:
        responses = self.candidate["paths"]["/users"]["post"]["responses"]
        del responses["400"]
        responses["409"] = {}
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/users", "post", "response 400", "", "response_removed", True),
                ("/users", "post", "response 409", "", "response_added", False),
            ],
        )

    def test_newly_required_parameters_are_breaking(self) -> None:
        params = self.candidate["paths"]["/users"]["get"]["parameters"]
        params[0]["required"] = True
        params.append({"name": "X-Tenant", "in": "header", "required": True})
        params.append({"name": "sort", "in": "query"})
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/users", "get", "parameter header.X-Tenant", "", "required_parameter_added", True),
                ("/users", "get", "parameter query.limit", "", "parameter_became_required", True),
                ("/users", "get", "parameter query.sort", "", "optional_parameter_added", False),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_path_level_parameters_apply_to_operations(self) -> None:
        self.candidate["paths"]["/users/{id}"]["parameters"].append(
            {"name": "version", "in": "query", "required": True}
        )
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.method, c.kind) for c in report.changes],
            [("delete", "required_parameter_added"), ("get", "required_parameter_added")],
        )

    def test_additive_optional_request_field_is_not_breaking(self) -> None:
        _post_body(self.candidate)["properties"]["nickname"] = {"type": "string"}
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                (
                    "/users", "post", "request application/json", "nickname",
                    "optional_property_added", False,
                )
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self) -> None:
        body = _post_body(self.candidate)
        body["properties"]["password"] = {"type": "string"}
        body["required"] = ["name", "role", "password"]
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.field, c.kind, c.breaking) for c in report.changes],
            [
                ("password", "required_property_added", True),
                ("role", "property_became_required", True),
            ],
        )

    def test_narrowed_request_enum_is_breaking_and_widened_is_not(self) -> None:
        role = _post_body(self.candidate)["properties"]["role"]
        role["enum"] = ["member", "guest"]
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.field, c.kind, c.breaking) for c in report.changes],
            [("role", "enum_narrowed", True), ("role", "enum_widened", False)],
        )

    def test_widened_response_enum_is_breaking(self) -> None:
        user = self.candidate["components"]["schemas"]["User"]
        self.base["components"]["schemas"]["User"]["properties"]["status"] = {
            "enum": ["active"]
        }
        user["properties"]["status"] = {"enum": ["active", "banned"]}
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.field, c.kind, c.breaking) for c in report.changes],
            [("[].status", "enum_widened", True)],
        )

    def test_removed_response_property_is_breaking_added_is_not(self) -> None:
        props = self.candidate["components"]["schemas"]["User"]["properties"]
        del props["email"]
        props["created_at"] = {"type": "string"}
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                (
                    "/users", "get", "response 200 application/json", "[].created_at",
                    "property_added", False,
                ),
                (
                    "/users", "get", "response 200 application/json", "[].email",
                    "property_removed", True,
                ),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_nested_schema_diffs_report_dotted_fields(self) -> None:
        address = _post_body(self.candidate)["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        address["properties"]["city"] = {"type": "integer"}
        profile = self.candidate["components"]["schemas"]["User"]["properties"]["profile"]
        del profile["properties"]["nickname"]
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.location, c.field, c.kind, c.breaking) for c in report.changes],
            [
                (
                    "response 200 application/json", "[].profile.nickname",
                    "property_removed", True,
                ),
                ("request application/json", "address.city", "type_changed", True),
                ("request application/json", "address.zip", "required_property_added", True),
            ],
        )

    def test_recursive_schema_refs_terminate(self) -> None:
        for spec in (self.base, self.candidate):
            spec["components"]["schemas"]["User"]["properties"]["manager"] = {
                "$ref": "#/components/schemas/User"
            }
        self.candidate["components"]["schemas"]["User"]["properties"]["age"] = {
            "type": "integer"
        }
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.field, c.kind) for c in report.changes], [("[].age", "property_added")]
        )

    def test_changes_are_sorted_and_deterministic(self) -> None:
        del self.candidate["paths"]["/users/{id}"]
        self.candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        _post_body(self.candidate)["properties"]["nickname"] = {"type": "string"}
        self.candidate["paths"]["/accounts"] = {"get": {"responses": {"200": {}}}}
        first = diff_openapi(self.base, self.candidate)
        second = diff_openapi(copy.deepcopy(self.base), copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertEqual(
            [c.path for c in first.changes], ["/accounts", "/users", "/users", "/users/{id}"]
        )
        self.assertTrue(all(isinstance(c, ApiChange) for c in first.changes))
        self.assertEqual(
            [c.kind for c in first.breaking_changes],
            ["parameter_became_required", "endpoint_removed"],
        )

    def test_rejects_non_mapping_documents(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], self.candidate)


if __name__ == "__main__":
    unittest.main()
