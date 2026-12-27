import copy
import unittest

from repo_ready.openapi_diff_d27o9a_014 import (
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
                        {"name": "limit", "in": "query", "required": False},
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
                                        "role": {"type": "string", "enum": ["admin", "member"]},
                                        "address": {
                                            "type": "object",
                                            "properties": {
                                                "city": {"type": "string"},
                                                "zip": {"type": "string"},
                                            },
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
                "get": {"responses": {"200": {"description": "ok"}}},
                "delete": {"responses": {"204": {"description": "gone"}}},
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


def summary(changes) -> list[tuple[str, str, str, str, str]]:
    return [(c.path, c.method, c.location, c.kind, c.severity) for c in changes]


class TestIdenticalSpecs(unittest.TestCase):
    def test_no_changes(self) -> None:
        result = diff_openapi(base_spec(), base_spec())
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self) -> None:
        candidate = base_spec()
        del candidate["paths"]["/users/{id}"]
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            summary(result.changes),
            [("/users/{id}", "", "", "path_removed", BREAKING)],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method(self) -> None:
        candidate = base_spec()
        del candidate["paths"]["/users/{id}"]["delete"]
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            summary(result.changes),
            [("/users/{id}", "delete", "", "operation_removed", BREAKING)],
        )

    def test_removed_response_status(self) -> None:
        candidate = base_spec()
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            summary(result.changes),
            [("/users", "post", "responses.400", "response_status_removed", BREAKING)],
        )

    def test_removed_response_property(self) -> None:
        candidate = base_spec()
        del candidate["components"]["schemas"]["User"]["properties"]["id"]
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            summary(result.changes),
            [("/users", "get", "responses.200[].id", "field_removed", BREAKING)],
        )


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            summary(result.changes),
            [("/users", "get", "parameters.header.tenant", "required_parameter_added", BREAKING)],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_optional_parameter_became_required(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            summary(result.changes),
            [("/users", "get", "parameters.query.limit", "parameter_became_required", BREAKING)],
        )

    def test_new_optional_parameter_is_not_breaking(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            summary(result.changes),
            [("/users", "get", "parameters.query.q", "optional_parameter_added", NON_BREAKING)],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_path_level_parameter_applies_to_operations(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/users/{id}"]["parameters"].append(
            {"name": "If-Match", "in": "header", "required": True}
        )
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            [(c.method, c.kind) for c in result.changes],
            [("get", "required_parameter_added"), ("delete", "required_parameter_added")],
        )

    def test_parameter_ref_is_resolved(self) -> None:
        base = base_spec()
        base["components"]["parameters"] = {"Limit": {"name": "limit", "in": "query"}}
        base["paths"]["/users"]["get"]["parameters"] = [{"$ref": "#/components/parameters/Limit"}]
        candidate = copy.deepcopy(base)
        candidate["components"]["parameters"]["Limit"]["required"] = True
        result = diff_openapi(base, candidate)
        self.assertEqual([c.kind for c in result.changes], ["parameter_became_required"])


class TestRequestSchema(unittest.TestCase):
    def request_schema(self, spec: dict) -> dict:
        return spec["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"][
            "schema"
        ]

    def test_additive_optional_field_is_not_breaking(self) -> None:
        candidate = base_spec()
        self.request_schema(candidate)["properties"]["bio"] = {"type": "string"}
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            summary(result.changes),
            [("/users", "post", "request.bio", "optional_field_added", NON_BREAKING)],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_new_required_field_is_breaking(self) -> None:
        candidate = base_spec()
        schema = self.request_schema(candidate)
        schema["properties"]["email"] = {"type": "string"}
        schema["required"].append("email")
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            summary(result.changes),
            [("/users", "post", "request.email", "required_field_added", BREAKING)],
        )

    def test_existing_field_became_required(self) -> None:
        candidate = base_spec()
        self.request_schema(candidate)["required"].append("role")
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            summary(result.changes),
            [("/users", "post", "request.role", "field_became_required", BREAKING)],
        )

    def test_narrowed_enum_is_breaking(self) -> None:
        candidate = base_spec()
        self.request_schema(candidate)["properties"]["role"]["enum"] = ["member"]
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            summary(result.changes),
            [("/users", "post", "request.role", "enum_narrowed", BREAKING)],
        )
        self.assertIn("'admin'", result.changes[0].message)

    def test_widened_enum_is_not_breaking(self) -> None:
        candidate = base_spec()
        self.request_schema(candidate)["properties"]["role"]["enum"].append("guest")
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            summary(result.changes),
            [("/users", "post", "request.role", "enum_widened", NON_BREAKING)],
        )

    def test_type_change_is_breaking(self) -> None:
        candidate = base_spec()
        self.request_schema(candidate)["properties"]["name"] = {"type": "integer"}
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            summary(result.changes),
            [("/users", "post", "request.name", "type_changed", BREAKING)],
        )

    def test_request_body_became_required(self) -> None:
        base = base_spec()
        base["paths"]["/users"]["post"]["requestBody"]["required"] = False
        result = diff_openapi(base, base_spec())
        self.assertEqual(
            summary(result.changes),
            [("/users", "post", "request", "request_body_became_required", BREAKING)],
        )


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_field_required(self) -> None:
        candidate = base_spec()
        address = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["address"]
        address["required"] = ["zip"]
        address["properties"]["country"] = {"type": "string"}
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            summary(result.changes),
            [
                ("/users", "post", "request.address.country", "optional_field_added", NON_BREAKING),
                ("/users", "post", "request.address.zip", "field_became_required", BREAKING),
            ],
        )

    def test_nested_response_property_removed_through_ref_and_array(self) -> None:
        candidate = base_spec()
        profile = candidate["components"]["schemas"]["User"]["properties"]["profile"]
        del profile["properties"]["email"]
        profile["properties"]["avatar"] = {"type": "string"}
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            summary(result.changes),
            [
                ("/users", "get", "responses.200[].profile.avatar", "field_added", NON_BREAKING),
                ("/users", "get", "responses.200[].profile.email", "field_removed", BREAKING),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_recursive_schema_terminates(self) -> None:
        base = base_spec()
        base["components"]["schemas"]["User"]["properties"]["manager"] = {
            "$ref": "#/components/schemas/User"
        }
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["User"]["properties"]["team"] = {"type": "string"}
        result = diff_openapi(base, candidate)
        self.assertEqual(
            [c.location for c in result.changes],
            ["responses.200[].team"],
        )


class TestAdditions(unittest.TestCase):
    def test_new_path_method_and_status_are_not_breaking(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/teams"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate["paths"]["/users/{id}"]["patch"] = {"responses": {"200": {"description": "ok"}}}
        candidate["paths"]["/users/{id}"]["get"]["responses"]["404"] = {"description": "missing"}
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            summary(result.changes),
            [
                ("/teams", "", "", "path_added", NON_BREAKING),
                ("/users/{id}", "get", "responses.404", "response_status_added", NON_BREAKING),
                ("/users/{id}", "patch", "", "operation_added", NON_BREAKING),
            ],
        )
        self.assertFalse(result.has_breaking_changes)


class TestDeterminism(unittest.TestCase):
    def test_order_is_independent_of_key_order(self) -> None:
        candidate = base_spec()
        del candidate["paths"]["/users/{id}"]["delete"]
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        request_props = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]
        request_props["bio"] = {"type": "string"}
        reversed_candidate = copy.deepcopy(candidate)
        reversed_candidate["paths"] = dict(reversed(list(candidate["paths"].items())))

        first = diff_openapi(base_spec(), candidate)
        second = diff_openapi(base_spec(), reversed_candidate)
        self.assertEqual(first, second)
        self.assertEqual(
            [(c.path, c.method, c.kind) for c in first.changes],
            [
                ("/users", "get", "parameter_became_required"),
                ("/users", "post", "optional_field_added"),
                ("/users/{id}", "delete", "operation_removed"),
            ],
        )

    def test_to_dict_includes_verdict(self) -> None:
        candidate = base_spec()
        del candidate["paths"]["/users/{id}"]
        payload = diff_openapi(base_spec(), candidate).to_dict()
        self.assertTrue(payload["has_breaking_changes"])
        self.assertEqual(payload["changes"][0]["kind"], "path_removed")

    def test_breaking_changes_filter(self) -> None:
        candidate = base_spec()
        del candidate["paths"]["/users/{id}"]
        candidate["paths"]["/teams"] = {}
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual([c.kind for c in result.breaking_changes], ["path_removed"])
        self.assertIsInstance(result.changes[0], ApiChange)


class TestErrors(unittest.TestCase):
    def test_non_mapping_document(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], base_spec())

    def test_external_ref_rejected(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/users"]["get"]["parameters"] = [{"$ref": "other.yaml#/Limit"}]
        with self.assertRaises(ValueError):
            diff_openapi(base_spec(), candidate)


if __name__ == "__main__":
    unittest.main()
