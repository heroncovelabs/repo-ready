import copy
import unittest

from repo_ready.openapi_diff_d25o6b_138 import ApiChange, diff_openapi


def base_spec() -> dict:
    return {
        "openapi": "3.0.3",
        "paths": {
            "/users": {
                "get": {
                    "parameters": [{"name": "limit", "in": "query", "required": False}],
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


def post_schema(spec: dict) -> dict:
    return spec["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]


def kinds(spec_a: dict, spec_b: dict) -> list[tuple[str, bool]]:
    return [(change.kind, change.breaking) for change in diff_openapi(spec_a, spec_b).changes]


class TestIdentical(unittest.TestCase):
    def test_no_changes(self) -> None:
        result = diff_openapi(base_spec(), base_spec())
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_endpoint(self) -> None:
        candidate = base_spec()
        del candidate["paths"]["/users/{id}"]
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            result.changes,
            (ApiChange("/users/{id}", None, "", "endpoint_removed", True, "endpoint /users/{id} was removed"),),
        )
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method(self) -> None:
        candidate = base_spec()
        del candidate["paths"]["/users"]["post"]
        self.assertEqual(kinds(base_spec(), candidate), [("operation_removed", True)])

    def test_removed_response_status(self) -> None:
        candidate = base_spec()
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        change = diff_openapi(base_spec(), candidate).changes[0]
        self.assertEqual((change.kind, change.location, change.breaking), ("response_status_removed", "response 400", True))

    def test_removed_response_property(self) -> None:
        candidate = base_spec()
        del candidate["components"]["schemas"]["User"]["properties"]["email"]
        change = diff_openapi(base_spec(), candidate).changes[0]
        self.assertEqual(change.kind, "response_property_removed")
        self.assertEqual(change.location, "response 200 application/json $[].email")
        self.assertTrue(change.breaking)


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "tenant", "in": "header", "required": True})
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual([(c.kind, c.location) for c in result.changes], [("required_parameter_added", "parameter header.tenant")])
        self.assertTrue(result.has_breaking_changes)

    def test_optional_parameter_became_required(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        self.assertEqual(kinds(base_spec(), candidate), [("parameter_became_required", True)])

    def test_new_optional_parameter_is_non_breaking(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(kinds(base_spec(), candidate), [("optional_parameter_added", False)])
        self.assertFalse(result.has_breaking_changes)

    def test_operation_overrides_path_level_parameter(self) -> None:
        base = base_spec()
        base["paths"]["/users/{id}"]["parameters"].append({"name": "v", "in": "query"})
        candidate = copy.deepcopy(base)
        candidate["paths"]["/users/{id}"]["get"]["parameters"] = [{"name": "v", "in": "query", "required": True}]
        self.assertEqual(kinds(base, candidate), [("parameter_became_required", True)])


class TestRequestFields(unittest.TestCase):
    def test_additive_optional_field_is_non_breaking(self) -> None:
        candidate = base_spec()
        post_schema(candidate)["properties"]["nickname"] = {"type": "string"}
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual([(c.kind, c.location) for c in result.changes], [("optional_request_field_added", "request application/json $.nickname")])
        self.assertFalse(result.has_breaking_changes)

    def test_new_required_field_is_breaking(self) -> None:
        candidate = base_spec()
        post_schema(candidate)["properties"]["age"] = {"type": "integer"}
        post_schema(candidate)["required"].append("age")
        self.assertEqual(kinds(base_spec(), candidate), [("required_request_field_added", True)])

    def test_existing_field_became_required(self) -> None:
        candidate = base_spec()
        post_schema(candidate)["required"].append("role")
        self.assertEqual(kinds(base_spec(), candidate), [("request_field_became_required", True)])

    def test_narrowed_enum_is_breaking(self) -> None:
        candidate = base_spec()
        post_schema(candidate)["properties"]["role"]["enum"] = ["admin"]
        change = diff_openapi(base_spec(), candidate).changes[0]
        self.assertEqual((change.kind, change.breaking), ("enum_narrowed", True))
        self.assertIn("'member'", change.message)

    def test_widened_enum_is_non_breaking(self) -> None:
        candidate = base_spec()
        post_schema(candidate)["properties"]["role"]["enum"].append("guest")
        self.assertEqual(kinds(base_spec(), candidate), [("enum_widened", False)])

    def test_type_change_is_breaking(self) -> None:
        candidate = base_spec()
        post_schema(candidate)["properties"]["name"] = {"type": "integer"}
        self.assertEqual(kinds(base_spec(), candidate), [("type_changed", True)])

    def test_request_body_became_required(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/users"]["post"]["requestBody"]["required"] = True
        self.assertEqual(kinds(base_spec(), candidate), [("request_body_became_required", True)])


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_required_field(self) -> None:
        candidate = base_spec()
        address = post_schema(candidate)["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        change = diff_openapi(base_spec(), candidate).changes[0]
        self.assertEqual(change.kind, "required_request_field_added")
        self.assertEqual(change.location, "request application/json $.address.zip")
        self.assertTrue(change.breaking)

    def test_nested_response_property_through_ref_and_items(self) -> None:
        candidate = base_spec()
        profile = candidate["components"]["schemas"]["User"]["properties"]["profile"]
        del profile["properties"]["nickname"]
        profile["properties"]["avatar"] = {"type": "string"}
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            [(c.kind, c.location, c.breaking) for c in result.changes],
            [
                ("response_property_added", "response 200 application/json $[].profile.avatar", False),
                ("response_property_removed", "response 200 application/json $[].profile.nickname", True),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_recursive_schema_terminates(self) -> None:
        base = base_spec()
        base["components"]["schemas"]["User"]["properties"]["manager"] = {"$ref": "#/components/schemas/User"}
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["User"]["properties"]["team"] = {"type": "string"}
        self.assertEqual(kinds(base, candidate), [("response_property_added", False)])


class TestAdditionsAndOrdering(unittest.TestCase):
    def test_additions_are_non_breaking(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/teams"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate["paths"]["/users/{id}"]["delete"] = {"responses": {"204": {"description": "gone"}}}
        candidate["paths"]["/users/{id}"]["get"]["responses"]["404"] = {"description": "missing"}
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            [(c.path, c.method, c.kind) for c in result.changes],
            [
                ("/teams", None, "endpoint_added"),
                ("/users/{id}", "get", "response_status_added"),
                ("/users/{id}", "delete", "operation_added"),
            ],
        )
        self.assertFalse(result.has_breaking_changes)
        self.assertEqual(result.breaking_changes, ())

    def test_result_is_deterministic_and_sorted(self) -> None:
        candidate = base_spec()
        del candidate["paths"]["/users/{id}"]
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        post_schema(candidate)["properties"]["role"]["enum"] = ["admin"]
        post_schema(candidate)["properties"]["nickname"] = {"type": "string"}
        reordered = dict(reversed(list(candidate["paths"].items())))
        first = diff_openapi(base_spec(), candidate)
        second = diff_openapi(base_spec(), {**candidate, "paths": reordered})
        self.assertEqual(first, second)
        self.assertEqual(
            [(c.path, c.method, c.kind) for c in first.changes],
            [
                ("/users", "get", "parameter_became_required"),
                ("/users", "post", "optional_request_field_added"),
                ("/users", "post", "enum_narrowed"),
                ("/users/{id}", None, "endpoint_removed"),
            ],
        )
        self.assertEqual(len(first.breaking_changes), 3)
        self.assertEqual(len(first.non_breaking_changes), 1)

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], base_spec())  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
