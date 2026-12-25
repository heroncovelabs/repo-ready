import copy
import unittest

from repo_ready.openapi_diff_d24e1_168 import ChangeRecord, diff_openapi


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
                                "schema": {
                                    "type": "object",
                                    "required": ["name"],
                                    "properties": {
                                        "name": {"type": "string"},
                                        "role": {"type": "string", "enum": ["admin", "member"]},
                                        "address": {
                                            "type": "object",
                                            "properties": {"city": {"type": "string"}},
                                        },
                                    },
                                }
                            }
                        }
                    },
                    "responses": {"201": {"description": "created"}},
                },
            },
            "/users/{id}": {
                "parameters": [
                    {"name": "id", "in": "path", "required": True, "schema": {"type": "string"}},
                ],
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
                        "profile": {
                            "type": "object",
                            "properties": {"bio": {"type": "string"}},
                        },
                    },
                }
            }
        },
    }


def _kinds(report) -> list[tuple[str, str, str, str, bool]]:
    return [(c.path, c.method, c.location, c.kind, c.breaking) for c in report.changes]


class OpenApiDiffTest(unittest.TestCase):
    def test_identical_specs_have_no_changes(self) -> None:
        report = diff_openapi(_spec(), _spec())
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_path_method_and_status_are_breaking(self) -> None:
        candidate = _spec()
        del candidate["paths"]["/users/{id}"]
        del candidate["paths"]["/users"]["post"]
        del candidate["paths"]["/users"]["get"]["responses"]["200"]
        report = diff_openapi(_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/users", "get", "responses.200", "response_removed", True),
                ("/users", "post", "", "method_removed", True),
                ("/users/{id}", "", "", "path_removed", True),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_additions_are_non_breaking(self) -> None:
        candidate = _spec()
        candidate["paths"]["/health"] = {"get": {"responses": {"200": {}}}}
        candidate["paths"]["/users/{id}"]["get"] = {"responses": {"200": {}}}
        candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        report = diff_openapi(_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/health", "", "", "path_added", False),
                ("/users", "post", "responses.409", "response_added", False),
                ("/users/{id}", "get", "", "method_added", False),
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_newly_required_parameters_are_breaking(self) -> None:
        candidate = _spec()
        get = candidate["paths"]["/users"]["get"]
        get["parameters"][0]["required"] = True
        get["parameters"].append({"name": "tenant", "in": "header", "required": True})
        get["parameters"].append({"name": "sort", "in": "query"})
        report = diff_openapi(_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/users", "get", "parameters.header.tenant", "required_parameter_added", True),
                ("/users", "get", "parameters.query.limit", "parameter_became_required", True),
                ("/users", "get", "parameters.query.sort", "optional_parameter_added", False),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_additive_optional_request_field_is_non_breaking(self) -> None:
        candidate = _spec()
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]
        schema["properties"]["nickname"] = {"type": "string"}
        report = diff_openapi(_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                (
                    "/users", "post", "requestBody[application/json].nickname",
                    "optional_property_added", False,
                ),
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self) -> None:
        candidate = _spec()
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]
        schema["properties"]["team"] = {"type": "string"}
        schema["required"] = ["name", "role", "team"]
        report = diff_openapi(_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/users", "post", "requestBody[application/json].role",
                 "property_became_required", True),
                ("/users", "post", "requestBody[application/json].team",
                 "required_property_added", True),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_narrowed_enum_is_breaking_and_widened_request_enum_is_not(self) -> None:
        narrowed = _spec()
        role = narrowed["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["role"]
        role["enum"] = ["admin"]
        report = diff_openapi(_spec(), narrowed)
        self.assertEqual(
            _kinds(report),
            [("/users", "post", "requestBody[application/json].role", "enum_narrowed", True)],
        )

        widened = _spec()
        role = widened["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["role"]
        role["enum"] = ["admin", "member", "guest"]
        self.assertFalse(diff_openapi(_spec(), widened).has_breaking_changes)

    def test_nested_schema_diffs_through_refs_and_items(self) -> None:
        candidate = _spec()
        user = candidate["components"]["schemas"]["User"]
        del user["properties"]["profile"]["properties"]["bio"]
        user["properties"]["profile"]["properties"]["avatar"] = {"type": "string"}
        address = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        report = diff_openapi(_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/users", "get", "responses.200[application/json][].profile.avatar",
                 "optional_property_added", False),
                ("/users", "get", "responses.200[application/json][].profile.bio",
                 "property_removed", True),
                ("/users", "post", "requestBody[application/json].address.zip",
                 "required_property_added", True),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_response_property_and_type_change_are_breaking(self) -> None:
        candidate = _spec()
        user = candidate["components"]["schemas"]["User"]
        del user["properties"]["email"]
        user["properties"]["id"] = {"type": "integer"}
        report = diff_openapi(_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/users", "get", "responses.200[application/json][].email",
                 "property_removed", True),
                ("/users", "get", "responses.200[application/json][].id",
                 "type_changed", True),
            ],
        )

    def test_recursive_schemas_terminate(self) -> None:
        base = _spec()
        base["components"]["schemas"]["User"]["properties"]["manager"] = {
            "$ref": "#/components/schemas/User"
        }
        self.assertEqual(diff_openapi(base, copy.deepcopy(base)).changes, ())

    def test_output_is_sorted_and_deterministic(self) -> None:
        candidate = _spec()
        del candidate["paths"]["/users/{id}"]
        candidate["paths"]["/a"] = {}
        candidate["components"]["schemas"]["User"]["properties"]["zzz"] = {"type": "string"}
        first = diff_openapi(_spec(), candidate)
        second = diff_openapi(_spec(), candidate)
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertIsInstance(first.changes[0], ChangeRecord)
        self.assertEqual(
            first.to_dict()["has_breaking_changes"], first.has_breaking_changes
        )

    def test_rejects_non_mapping_documents(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], _spec())


if __name__ == "__main__":
    unittest.main()
