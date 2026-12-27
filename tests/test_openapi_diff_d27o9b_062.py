import copy
import unittest

from repo_ready.openapi_diff_d27o9b_062 import Change, DiffResult, diff_openapi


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
                        "profile": {
                            "type": "object",
                            "properties": {"email": {"type": "string"}},
                        },
                    },
                }
            }
        },
    }


def _kinds(result: DiffResult) -> list[tuple[str, str, str, str, bool]]:
    return [(c.path, c.method, c.location, c.kind, c.breaking) for c in result.changes]


class TestDiffOpenApi(unittest.TestCase):
    def test_identical_documents_have_no_changes(self) -> None:
        result = diff_openapi(_spec(), _spec())
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_removed_path_and_method_are_breaking(self) -> None:
        candidate = _spec()
        del candidate["paths"]["/users/{id}"]
        del candidate["paths"]["/users"]["post"]
        result = diff_openapi(_spec(), candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "post", "", "operation_removed", True),
                ("/users/{id}", "", "", "path_removed", True),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_added_path_and_method_are_non_breaking(self) -> None:
        candidate = _spec()
        candidate["paths"]["/health"] = {"get": {"responses": {"200": {}}}}
        candidate["paths"]["/users/{id}"]["get"] = {"responses": {"200": {}}}
        result = diff_openapi(_spec(), candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/health", "", "", "path_added", False),
                ("/users/{id}", "get", "", "operation_added", False),
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_newly_required_parameters_are_breaking(self) -> None:
        candidate = _spec()
        get = candidate["paths"]["/users"]["get"]
        get["parameters"][0]["required"] = True
        get["parameters"].append({"name": "X-Tenant", "in": "header", "required": True})
        get["parameters"].append({"name": "sort", "in": "query"})
        result = diff_openapi(_spec(), candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "get", "parameter header.X-Tenant", "required_parameter_added", True),
                ("/users", "get", "parameter query.limit", "parameter_became_required", True),
                ("/users", "get", "parameter query.sort", "optional_parameter_added", False),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_removed_and_relaxed_parameters_are_non_breaking(self) -> None:
        base = _spec()
        base["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        candidate = _spec()
        candidate["paths"]["/users"]["get"]["parameters"] = []
        result = diff_openapi(base, candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "get", "parameter query.limit", "parameter_removed", False)],
        )
        relaxed = diff_openapi(base, _spec())
        self.assertEqual(
            _kinds(relaxed),
            [("/users", "get", "parameter query.limit", "parameter_became_optional", False)],
        )

    def test_additive_optional_request_field_is_non_breaking(self) -> None:
        candidate = _spec()
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]
        schema["properties"]["nickname"] = {"type": "string"}
        result = diff_openapi(_spec(), candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "/users", "post", "request application/json $.nickname",
                    "optional_request_field_added", False,
                )
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self) -> None:
        candidate = _spec()
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]
        schema["properties"]["email"] = {"type": "string"}
        schema["required"] = ["name", "email", "role"]
        result = diff_openapi(_spec(), candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "/users", "post", "request application/json $.email",
                    "required_request_field_added", True,
                ),
                (
                    "/users", "post", "request application/json $.role",
                    "request_field_became_required", True,
                ),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_narrowed_enum_is_breaking_and_widened_is_not(self) -> None:
        narrowed = _spec()
        role = narrowed["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["role"]
        role["enum"] = ["admin"]
        result = diff_openapi(_spec(), narrowed)
        self.assertEqual(
            _kinds(result),
            [("/users", "post", "request application/json $.role", "enum_narrowed", True)],
        )
        self.assertIn("'member'", result.changes[0].message)

        widened = _spec()
        widened["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"][
            "schema"
        ]["properties"]["role"]["enum"] = ["admin", "member", "guest"]
        result = diff_openapi(_spec(), widened)
        self.assertEqual(
            _kinds(result),
            [("/users", "post", "request application/json $.role", "enum_widened", False)],
        )

    def test_nested_request_schema_diffs(self) -> None:
        candidate = _spec()
        address = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        address["properties"]["city"] = {"type": "integer"}
        result = diff_openapi(_spec(), candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "/users", "post", "request application/json $.address.city",
                    "type_changed", True,
                ),
                (
                    "/users", "post", "request application/json $.address.zip",
                    "required_request_field_added", True,
                ),
            ],
        )

    def test_nested_response_property_removal_through_ref_is_breaking(self) -> None:
        candidate = _spec()
        user = candidate["components"]["schemas"]["User"]
        del user["properties"]["profile"]["properties"]["email"]
        user["properties"]["created_at"] = {"type": "string"}
        result = diff_openapi(_spec(), candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "/users", "get", "response 200 application/json $[].created_at",
                    "response_property_added", False,
                ),
                (
                    "/users", "get", "response 200 application/json $[].profile.email",
                    "response_property_removed", True,
                ),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_response_status_codes(self) -> None:
        candidate = _spec()
        responses = candidate["paths"]["/users"]["post"]["responses"]
        del responses["400"]
        responses["409"] = {"description": "conflict"}
        result = diff_openapi(_spec(), candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "post", "response 400", "response_status_removed", True),
                ("/users", "post", "response 409", "response_status_added", False),
            ],
        )

    def test_changes_are_sorted_and_deterministic(self) -> None:
        candidate = _spec()
        del candidate["paths"]["/users/{id}"]
        candidate["paths"]["/a"] = {"get": {}}
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "q", "in": "query", "required": True}
        )
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        result = diff_openapi(_spec(), candidate)
        self.assertEqual(list(result.changes), sorted(result.changes, key=Change.sort_key))
        self.assertEqual(
            [(c.path, c.method) for c in result.changes],
            [("/a", ""), ("/users", "get"), ("/users", "post"), ("/users/{id}", "")],
        )
        reordered = copy.deepcopy(candidate)
        reordered["paths"] = dict(reversed(list(candidate["paths"].items())))
        self.assertEqual(diff_openapi(_spec(), reordered), result)
        self.assertEqual(len(result.breaking), 3)
        self.assertEqual(len(result.non_breaking), 1)

    def test_recursive_schema_terminates(self) -> None:
        base = _spec()
        user = base["components"]["schemas"]["User"]
        user["properties"]["manager"] = {"$ref": "#/components/schemas/User"}
        candidate = copy.deepcopy(base)
        del candidate["components"]["schemas"]["User"]["properties"]["id"]
        result = diff_openapi(base, candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "/users", "get", "response 200 application/json $[].id",
                    "response_property_removed", True,
                )
            ],
        )

    def test_rejects_non_mapping_and_bad_refs(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], _spec())  # type: ignore[arg-type]
        candidate = _spec()
        candidate["components"]["schemas"] = {}
        with self.assertRaises(ValueError):
            diff_openapi(_spec(), candidate)


if __name__ == "__main__":
    unittest.main()
