import copy
import unittest

from repo_ready.openapi_diff_d25o4_062 import (
    BREAKING,
    NON_BREAKING,
    ChangeRecord,
    diff_openapi,
)


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


BASE = _spec(
    {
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
                "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": {"description": "ok"}}},
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
    },
    components={
        "schemas": {
            "User": {
                "type": "object",
                "required": ["id"],
                "properties": {
                    "id": {"type": "string"},
                    "email": {"type": "string"},
                    "profile": {
                        "type": "object",
                        "properties": {"bio": {"type": "string"}, "avatar": {"type": "string"}},
                    },
                },
            }
        }
    },
)


def _kinds(result):
    return [(change.kind, change.severity) for change in result.changes]


class TestOpenApiDiff(unittest.TestCase):
    def setUp(self) -> None:
        self.candidate = copy.deepcopy(BASE)
        self.paths = self.candidate["paths"]
        self.post_body = self.paths["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]
        self.user = self.candidate["components"]["schemas"]["User"]

    def test_identical_documents_have_no_changes(self) -> None:
        result = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_removed_path_is_breaking(self) -> None:
        del self.paths["/users/{id}"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(result), [("path_removed", BREAKING)])
        self.assertEqual(result.changes[0].path, "/users/{id}")
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method_is_breaking_and_added_method_is_not(self) -> None:
        del self.paths["/users/{id}"]["delete"]
        self.paths["/users/{id}"]["patch"] = {"responses": {"200": {"description": "ok"}}}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.method, c.kind, c.severity) for c in result.changes],
            [("delete", "operation_removed", BREAKING), ("patch", "operation_added", NON_BREAKING)],
        )

    def test_added_path_is_not_breaking(self) -> None:
        self.paths["/teams"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(result), [("path_added", NON_BREAKING)])
        self.assertFalse(result.has_breaking_changes)

    def test_removed_response_status_is_breaking(self) -> None:
        del self.paths["/users"]["post"]["responses"]["400"]
        self.paths["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.location, c.kind, c.severity) for c in result.changes],
            [
                ("responses.400", "response_status_removed", BREAKING),
                ("responses.409", "response_status_added", NON_BREAKING),
            ],
        )

    def test_new_required_parameter_is_breaking(self) -> None:
        self.paths["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(result), [("required_parameter_added", BREAKING)])
        self.assertEqual(result.changes[0].location, "parameters.header.tenant")

    def test_optional_parameter_becoming_required_is_breaking(self) -> None:
        self.paths["/users"]["get"]["parameters"][0]["required"] = True
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(result), [("parameter_became_required", BREAKING)])

    def test_new_optional_parameter_is_not_breaking(self) -> None:
        self.paths["/users"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(result), [("optional_parameter_added", NON_BREAKING)])
        self.assertFalse(result.has_breaking_changes)

    def test_new_required_request_field_is_breaking(self) -> None:
        self.post_body["properties"]["email"] = {"type": "string"}
        self.post_body["required"].append("email")
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(result), [("required_request_field_added", BREAKING)])
        self.assertEqual(result.changes[0].location, "requestBody.application/json.email")

    def test_existing_request_field_becoming_required_is_breaking(self) -> None:
        self.post_body["required"].append("role")
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(result), [("request_field_became_required", BREAKING)])

    def test_additive_optional_request_field_is_not_breaking(self) -> None:
        self.post_body["properties"]["nickname"] = {"type": "string"}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(result), [("optional_request_field_added", NON_BREAKING)])
        self.assertFalse(result.has_breaking_changes)

    def test_additive_response_property_is_not_breaking(self) -> None:
        self.user["properties"]["created_at"] = {"type": "string"}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(result), [("response_property_added", NON_BREAKING)])
        self.assertFalse(result.has_breaking_changes)

    def test_narrowed_request_enum_is_breaking_and_widened_is_not(self) -> None:
        self.post_body["properties"]["role"]["enum"] = ["member", "guest"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [("request_enum_narrowed", BREAKING), ("request_enum_widened", NON_BREAKING)],
        )

    def test_nested_request_field_diff(self) -> None:
        address = self.post_body["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(result), [("required_request_field_added", BREAKING)])
        self.assertEqual(
            result.changes[0].location, "requestBody.application/json.address.zip"
        )

    def test_nested_response_property_removed_through_ref_and_items(self) -> None:
        del self.user["properties"]["profile"]["properties"]["avatar"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(result), [("response_property_removed", BREAKING)])
        change = result.changes[0]
        self.assertEqual((change.path, change.method), ("/users", "get"))
        self.assertEqual(change.location, "responses.200.application/json[].profile.avatar")
        self.assertTrue(result.has_breaking_changes)

    def test_circular_schema_refs_terminate(self) -> None:
        base = copy.deepcopy(BASE)
        base["components"]["schemas"]["User"]["properties"]["manager"] = {
            "$ref": "#/components/schemas/User"
        }
        candidate = copy.deepcopy(base)
        del candidate["components"]["schemas"]["User"]["properties"]["email"]
        result = diff_openapi(base, candidate)
        self.assertEqual(
            [c.location for c in result.changes],
            ["responses.200.application/json[].email"],
        )

    def test_changes_are_sorted_and_deterministic(self) -> None:
        del self.paths["/users/{id}"]
        self.paths["/accounts"] = {"get": {}}
        self.post_body["properties"]["nickname"] = {"type": "string"}
        self.paths["/users"]["get"]["parameters"][0]["required"] = True
        first = diff_openapi(BASE, self.candidate)
        second = diff_openapi(BASE, copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertEqual(
            [(c.path, c.method, c.kind) for c in first.changes],
            [
                ("/accounts", "", "path_added"),
                ("/users", "get", "parameter_became_required"),
                ("/users", "post", "optional_request_field_added"),
                ("/users/{id}", "", "path_removed"),
            ],
        )

    def test_to_dict_reports_gate_verdict(self) -> None:
        del self.paths["/users/{id}"]
        payload = diff_openapi(BASE, self.candidate).to_dict()
        self.assertTrue(payload["has_breaking_changes"])
        self.assertEqual(
            payload["changes"],
            [
                ChangeRecord(
                    "/users/{id}", "", "", "path_removed", BREAKING, "path /users/{id} was removed"
                ).to_dict()
            ],
        )

    def test_rejects_non_mapping_documents(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], BASE)


if __name__ == "__main__":
    unittest.main()
