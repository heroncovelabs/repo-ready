import copy
import unittest

from repo_ready.openapi_diff_d27o9b_126 import (
    BREAKING,
    NON_BREAKING,
    ApiChange,
    diff_openapi,
)


def base_spec() -> dict:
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
                    "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
                },
            },
            "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
        },
        "components": {
            "schemas": {
                "User": {
                    "type": "object",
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


def kinds(result) -> list[tuple[str, str, str, str]]:
    return [(c.path, c.method, c.location, c.kind) for c in result.changes]


class TestIdentical(unittest.TestCase):
    def test_no_changes(self) -> None:
        result = diff_openapi(base_spec(), base_spec())
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self) -> None:
        candidate = base_spec()
        del candidate["paths"]["/health"]
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(kinds(result), [("/health", "", "", "path_removed")])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method(self) -> None:
        candidate = base_spec()
        del candidate["paths"]["/users"]["post"]
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(kinds(result), [("/users", "post", "", "method_removed")])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_response_status(self) -> None:
        candidate = base_spec()
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(kinds(result), [("/users", "post", "responses.400", "response_removed")])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_response_property(self) -> None:
        candidate = base_spec()
        del candidate["components"]["schemas"]["User"]["properties"]["email"]
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            kinds(result),
            [("/users", "get", "responses.200.application/json[].email", "response_field_removed")],
        )
        self.assertTrue(result.has_breaking_changes)


class TestNewlyRequired(unittest.TestCase):
    def test_new_required_parameter(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "X-Tenant", "in": "header", "required": True}
        )
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            kinds(result),
            [("/users", "get", "parameters.header.X-Tenant", "required_parameter_added")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_optional_parameter_became_required(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            kinds(result),
            [("/users", "get", "parameters.query.limit", "parameter_became_required")],
        )

    def test_path_level_parameter_applies_to_operations(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/health"]["parameters"] = [{"name": "id", "in": "path"}]
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            kinds(result), [("/health", "get", "parameters.path.id", "required_parameter_added")]
        )

    def test_newly_required_request_field(self) -> None:
        candidate = base_spec()
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]
        schema["required"].append("role")
        schema["properties"]["age"] = {"type": "integer"}
        schema["required"].append("age")
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            kinds(result),
            [
                ("/users", "post", "requestBody.application/json.age", "required_field_added"),
                ("/users", "post", "requestBody.application/json.role", "required_field_added"),
            ],
        )
        self.assertTrue(result.has_breaking_changes)


class TestNarrowedEnum(unittest.TestCase):
    def test_request_enum_narrowed_is_breaking(self) -> None:
        candidate = base_spec()
        role = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["role"]
        role["enum"] = ["admin"]
        result = diff_openapi(base_spec(), candidate)
        [change] = result.changes
        self.assertEqual(change.kind, "enum_narrowed")
        self.assertEqual(change.severity, BREAKING)
        self.assertIn("'member'", change.message)

    def test_request_enum_widened_is_not_breaking(self) -> None:
        candidate = base_spec()
        role = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["role"]
        role["enum"] = ["admin", "member", "guest"]
        result = diff_openapi(base_spec(), candidate)
        [change] = result.changes
        self.assertEqual((change.kind, change.severity), ("enum_widened", NON_BREAKING))
        self.assertFalse(result.has_breaking_changes)


class TestAdditiveChanges(unittest.TestCase):
    def test_additive_optional_fields_are_not_breaking(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"][
            "schema"
        ]["properties"]["nickname"] = {"type": "string"}
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "offset", "in": "query", "required": False}
        )
        candidate["components"]["schemas"]["User"]["properties"]["avatar"] = {"type": "string"}
        candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        candidate["paths"]["/users"]["delete"] = {"responses": {"204": {"description": "gone"}}}
        candidate["paths"]["/teams"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            kinds(result),
            [
                ("/teams", "", "", "path_added"),
                ("/users", "delete", "", "method_added"),
                ("/users", "get", "parameters.query.offset", "optional_parameter_added"),
                ("/users", "get", "responses.200.application/json[].avatar",
                 "response_field_added"),
                ("/users", "post", "requestBody.application/json.nickname",
                 "optional_field_added"),
                ("/users", "post", "responses.409", "response_added"),
            ],
        )
        self.assertTrue(all(c.severity == NON_BREAKING for c in result.changes))
        self.assertFalse(result.has_breaking_changes)


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_field_required(self) -> None:
        candidate = base_spec()
        address = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        address["properties"]["country"] = {"type": "string"}
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            [(c.location, c.kind, c.severity) for c in result.changes],
            [
                ("requestBody.application/json.address.country", "optional_field_added",
                 NON_BREAKING),
                ("requestBody.application/json.address.zip", "required_field_added", BREAKING),
            ],
        )

    def test_nested_response_property_removed_through_ref_and_items(self) -> None:
        candidate = base_spec()
        del candidate["components"]["schemas"]["User"]["properties"]["profile"]["properties"][
            "bio"
        ]
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            kinds(result),
            [("/users", "get", "responses.200.application/json[].profile.bio",
              "response_field_removed")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_nested_type_change(self) -> None:
        candidate = base_spec()
        candidate["components"]["schemas"]["User"]["properties"]["id"] = {"type": "integer"}
        result = diff_openapi(base_spec(), candidate)
        [change] = result.changes
        self.assertEqual(change.location, "responses.200.application/json[].id")
        self.assertEqual((change.kind, change.severity), ("type_changed", BREAKING))

    def test_recursive_schema_terminates(self) -> None:
        base = base_spec()
        base["components"]["schemas"]["User"]["properties"]["manager"] = {
            "$ref": "#/components/schemas/User"
        }
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["User"]["properties"]["team"] = {"type": "string"}
        result = diff_openapi(base, candidate)
        self.assertIn(
            ("/users", "get", "responses.200.application/json[].team", "response_field_added"),
            kinds(result),
        )


class TestDeterminism(unittest.TestCase):
    def test_changes_sorted_and_stable(self) -> None:
        candidate = base_spec()
        del candidate["paths"]["/health"]
        del candidate["paths"]["/users"]["post"]
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        first = diff_openapi(base_spec(), candidate)
        second = diff_openapi(base_spec(), copy.deepcopy(candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertEqual(first.breaking_changes, first.changes)

    def test_to_dict(self) -> None:
        candidate = base_spec()
        del candidate["paths"]["/health"]
        data = diff_openapi(base_spec(), candidate).to_dict()
        self.assertTrue(data["has_breaking_changes"])
        self.assertEqual(
            data["changes"],
            [
                ApiChange(
                    "/health", "", "", "path_removed", BREAKING, "path /health was removed"
                ).to_dict()
            ],
        )

    def test_rejects_non_local_ref(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/health"]["get"]["responses"]["200"] = {"$ref": "other.yaml#/x"}
        with self.assertRaises(ValueError):
            diff_openapi(base_spec(), candidate)


if __name__ == "__main__":
    unittest.main()
