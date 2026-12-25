import copy
import unittest

from repo_ready.openapi_diff_d24e1_332 import (
    BREAKING,
    NON_BREAKING,
    ApiChange,
    diff_openapi,
)


def spec() -> dict:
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
                    "responses": {"201": {"description": "created"}},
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
                        "status": {"type": "string", "enum": ["active", "banned"]},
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


def kinds(base: dict, candidate: dict) -> list[tuple[str, str, str, str]]:
    return [
        (change.kind, change.path, change.method, change.location)
        for change in diff_openapi(base, candidate).changes
    ]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self) -> None:
        result = diff_openapi(spec(), spec())
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], spec())  # type: ignore[arg-type]


class TestEndpoints(unittest.TestCase):
    def test_removed_path_is_breaking_per_method(self) -> None:
        candidate = spec()
        del candidate["paths"]["/users/{id}"]
        result = diff_openapi(spec(), candidate)
        self.assertEqual(kinds(spec(), candidate), [("endpoint_removed", "/users/{id}", "delete", "")])
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(result.changes[0].message, "DELETE /users/{id}: endpoint was removed")

    def test_removed_method_is_breaking(self) -> None:
        candidate = spec()
        del candidate["paths"]["/users"]["post"]
        self.assertEqual(kinds(spec(), candidate), [("endpoint_removed", "/users", "post", "")])

    def test_added_endpoint_is_non_breaking(self) -> None:
        candidate = spec()
        candidate["paths"]["/users/{id}"]["get"] = {"responses": {"200": {}}}
        result = diff_openapi(spec(), candidate)
        self.assertEqual(kinds(spec(), candidate), [("endpoint_added", "/users/{id}", "get", "")])
        self.assertFalse(result.has_breaking_changes)


class TestParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self) -> None:
        candidate = spec()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        result = diff_openapi(spec(), candidate)
        self.assertEqual(
            kinds(spec(), candidate),
            [("required_parameter_added", "/users", "get", "parameters[header:tenant]")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_optional_parameter_becoming_required_is_breaking(self) -> None:
        candidate = spec()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        result = diff_openapi(spec(), candidate)
        self.assertEqual(result.changes[0].kind, "required_parameter_added")
        self.assertIn("became required", result.changes[0].message)

    def test_new_optional_parameter_is_non_breaking(self) -> None:
        candidate = spec()
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        result = diff_openapi(spec(), candidate)
        self.assertEqual(
            kinds(spec(), candidate),
            [("optional_parameter_added", "/users", "get", "parameters[query:q]")],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_new_path_parameter_is_always_required(self) -> None:
        candidate = spec()
        candidate["paths"]["/users/{id}"]["delete"]["parameters"] = [
            {"name": "version", "in": "path"}
        ]
        self.assertEqual(
            kinds(spec(), candidate),
            [("required_parameter_added", "/users/{id}", "delete", "parameters[path:version]")],
        )

    def test_parameter_enum_narrowed_is_breaking(self) -> None:
        candidate = spec()
        candidate["paths"]["/users"]["get"]["parameters"][0]["schema"]["enum"] = [10, 50]
        result = diff_openapi(spec(), candidate)
        self.assertEqual(
            kinds(spec(), candidate),
            [("request_enum_narrowed", "/users", "get", "parameters[query:limit]")],
        )
        self.assertTrue(result.has_breaking_changes)


class TestRequestBody(unittest.TestCase):
    def test_new_required_field_is_breaking(self) -> None:
        candidate = spec()
        new_user = candidate["components"]["schemas"]["NewUser"]
        new_user["properties"]["email"] = {"type": "string"}
        new_user["required"].append("email")
        self.assertEqual(
            kinds(spec(), candidate),
            [
                (
                    "required_request_field_added", "/users", "post",
                    "requestBody[application/json].email",
                )
            ],
        )

    def test_existing_field_becoming_required_is_breaking(self) -> None:
        candidate = spec()
        candidate["components"]["schemas"]["NewUser"]["required"].append("role")
        result = diff_openapi(spec(), candidate)
        self.assertEqual(result.changes[0].kind, "required_request_field_added")
        self.assertTrue(result.has_breaking_changes)

    def test_additive_optional_field_is_non_breaking(self) -> None:
        candidate = spec()
        candidate["components"]["schemas"]["NewUser"]["properties"]["nickname"] = {"type": "string"}
        result = diff_openapi(spec(), candidate)
        self.assertEqual(
            kinds(spec(), candidate),
            [
                (
                    "optional_request_field_added", "/users", "post",
                    "requestBody[application/json].nickname",
                )
            ],
        )
        self.assertEqual(result.changes[0].severity, NON_BREAKING)
        self.assertFalse(result.has_breaking_changes)

    def test_nested_required_field_is_breaking(self) -> None:
        candidate = spec()
        address = candidate["components"]["schemas"]["NewUser"]["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        self.assertEqual(
            kinds(spec(), candidate),
            [
                (
                    "required_request_field_added", "/users", "post",
                    "requestBody[application/json].address.zip",
                )
            ],
        )

    def test_enum_narrowed_is_breaking_and_widened_is_not(self) -> None:
        narrowed = spec()
        narrowed["components"]["schemas"]["NewUser"]["properties"]["role"]["enum"] = ["admin"]
        result = diff_openapi(spec(), narrowed)
        self.assertEqual(result.changes[0].kind, "request_enum_narrowed")
        self.assertIn("['member', 'guest']", result.changes[0].message)
        self.assertTrue(result.has_breaking_changes)

        widened = spec()
        widened["components"]["schemas"]["NewUser"]["properties"]["role"]["enum"].append("owner")
        result = diff_openapi(spec(), widened)
        self.assertEqual(result.changes[0].kind, "request_enum_widened")
        self.assertFalse(result.has_breaking_changes)


class TestResponses(unittest.TestCase):
    def test_removed_status_is_breaking_and_added_is_not(self) -> None:
        candidate = spec()
        responses = candidate["paths"]["/users/{id}"]["delete"]["responses"]
        responses["200"] = responses.pop("204")
        self.assertEqual(
            kinds(spec(), candidate),
            [
                ("response_status_added", "/users/{id}", "delete", "responses[200]"),
                ("response_status_removed", "/users/{id}", "delete", "responses[204]"),
            ],
        )
        self.assertTrue(diff_openapi(spec(), candidate).has_breaking_changes)

    def test_nested_removed_response_property_is_breaking(self) -> None:
        candidate = spec()
        del candidate["components"]["schemas"]["User"]["properties"]["address"]["properties"]["zip"]
        result = diff_openapi(spec(), candidate)
        self.assertEqual(
            kinds(spec(), candidate),
            [
                (
                    "response_property_removed", "/users", "get",
                    "responses[200][application/json][].address.zip",
                )
            ],
        )
        self.assertEqual(result.changes[0].severity, BREAKING)

    def test_added_response_property_is_non_breaking(self) -> None:
        candidate = spec()
        candidate["components"]["schemas"]["User"]["properties"]["email"] = {"type": "string"}
        result = diff_openapi(spec(), candidate)
        self.assertEqual(result.changes[0].kind, "response_property_added")
        self.assertFalse(result.has_breaking_changes)

    def test_response_enum_widened_is_breaking(self) -> None:
        candidate = spec()
        candidate["components"]["schemas"]["User"]["properties"]["status"]["enum"].append("pending")
        result = diff_openapi(spec(), candidate)
        self.assertEqual(result.changes[0].kind, "response_enum_widened")
        self.assertTrue(result.has_breaking_changes)

    def test_recursive_schema_terminates(self) -> None:
        base = spec()
        base["components"]["schemas"]["User"]["properties"]["manager"] = {
            "$ref": "#/components/schemas/User"
        }
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["User"]["properties"]["email"] = {"type": "string"}
        self.assertEqual(
            kinds(base, candidate),
            [
                (
                    "response_property_added", "/users", "get",
                    "responses[200][application/json][].email",
                )
            ],
        )


class TestOrdering(unittest.TestCase):
    def test_changes_are_sorted_and_serialisable(self) -> None:
        candidate = spec()
        del candidate["paths"]["/users/{id}"]
        del candidate["paths"]["/users"]["post"]
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        candidate["paths"]["/accounts"] = {"get": {"responses": {"200": {}}}}
        result = diff_openapi(spec(), candidate)
        self.assertEqual(
            kinds(spec(), candidate),
            [
                ("endpoint_added", "/accounts", "get", ""),
                ("optional_parameter_added", "/users", "get", "parameters[query:q]"),
                ("endpoint_removed", "/users", "post", ""),
                ("endpoint_removed", "/users/{id}", "delete", ""),
            ],
        )
        self.assertEqual(diff_openapi(spec(), candidate), result)
        payload = result.to_dict()
        self.assertIs(payload["has_breaking_changes"], True)
        self.assertEqual(payload["changes"][0]["kind"], "endpoint_added")
        self.assertIsInstance(result.changes[0], ApiChange)


if __name__ == "__main__":
    unittest.main()
