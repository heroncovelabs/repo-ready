import copy
import unittest

from repo_ready.openapi_diff_d24e1_095 import ApiChange, OpenApiDiff, diff_openapi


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
                "parameters": [{"name": "id", "in": "path", "schema": {"type": "string"}}],
                "get": {"responses": {"200": {"description": "ok"}}},
                "delete": {"responses": {"204": {"description": "gone"}}},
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
                            "properties": {"bio": {"type": "string"}, "avatar": {"type": "string"}},
                        },
                    },
                }
            }
        },
    }


def kinds(result: OpenApiDiff) -> list[tuple[str, str | None, str, str, bool]]:
    return [(c.path, c.method, c.location, c.kind, c.breaking) for c in result.changes]


USERS_BODY = "requestBody.application/json"
USERS_200 = "responses.200.application/json"


class TestIdentical(unittest.TestCase):
    def test_no_changes(self) -> None:
        result = diff_openapi(base_spec(), base_spec())
        self.assertEqual(result, OpenApiDiff(changes=(), has_breaking_changes=False))

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], base_spec())  # type: ignore[arg-type]


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self) -> None:
        candidate = base_spec()
        del candidate["paths"]["/users/{id}"]
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(kinds(result), [("/users/{id}", None, "", "path_removed", True)])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method(self) -> None:
        candidate = base_spec()
        del candidate["paths"]["/users/{id}"]["delete"]
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(kinds(result), [("/users/{id}", "delete", "", "operation_removed", True)])

    def test_removed_response_status(self) -> None:
        candidate = base_spec()
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(kinds(result), [("/users", "post", "responses.400", "response_removed", True)])

    def test_removed_response_property_via_ref(self) -> None:
        candidate = base_spec()
        del candidate["components"]["schemas"]["User"]["properties"]["email"]
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            kinds(result),
            [("/users", "get", f"{USERS_200}[].email", "property_removed", True)],
        )

    def test_removed_parameter(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/users"]["get"]["parameters"] = []
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(kinds(result), [("/users", "get", "parameters.query.limit", "parameter_removed", True)])


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True, "schema": {"type": "string"}}
        )
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            kinds(result),
            [("/users", "get", "parameters.header.tenant", "required_parameter_added", True)],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_optional_parameter_becoming_required_is_breaking(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            kinds(result),
            [("/users", "get", "parameters.query.limit", "parameter_became_required", True)],
        )

    def test_new_optional_parameter_is_not_breaking(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            kinds(result),
            [("/users", "get", "parameters.query.q", "optional_parameter_added", False)],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_operation_overrides_path_level_parameter(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/users/{id}"]["get"]["parameters"] = [
            {"name": "id", "in": "path", "schema": {"type": "integer"}}
        ]
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(kinds(result), [("/users/{id}", "get", "parameters.path.id", "type_changed", True)])


class TestRequestSchema(unittest.TestCase):
    def test_additive_optional_field_is_not_breaking(self) -> None:
        candidate = base_spec()
        props = candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        props["properties"]["nickname"] = {"type": "string"}
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(kinds(result), [("/users", "post", f"{USERS_BODY}.nickname", "property_added", False)])
        self.assertFalse(result.has_breaking_changes)

    def test_new_required_field_is_breaking(self) -> None:
        candidate = base_spec()
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["age"] = {"type": "integer"}
        schema["required"].append("age")
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            kinds(result), [("/users", "post", f"{USERS_BODY}.age", "required_property_added", True)]
        )

    def test_existing_field_becoming_required_is_breaking(self) -> None:
        candidate = base_spec()
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["required"].append("role")
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            kinds(result), [("/users", "post", f"{USERS_BODY}.role", "property_became_required", True)]
        )

    def test_narrowed_enum_is_breaking(self) -> None:
        candidate = base_spec()
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["role"]["enum"] = ["admin", "member"]
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(kinds(result), [("/users", "post", f"{USERS_BODY}.role", "enum_narrowed", True)])
        self.assertEqual(result.changes[0].detail, "enum values removed: 'guest'")

    def test_widened_request_enum_is_not_breaking(self) -> None:
        candidate = base_spec()
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["role"]["enum"].append("owner")
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(kinds(result), [("/users", "post", f"{USERS_BODY}.role", "enum_widened", False)])


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_field_changes(self) -> None:
        candidate = base_spec()
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        address = schema["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["properties"]["street"] = {"type": "string"}
        address["required"] = ["zip"]
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            kinds(result),
            [
                ("/users", "post", f"{USERS_BODY}.address.street", "property_added", False),
                ("/users", "post", f"{USERS_BODY}.address.zip", "required_property_added", True),
            ],
        )

    def test_nested_response_property_removed_through_array_and_ref(self) -> None:
        candidate = base_spec()
        del candidate["components"]["schemas"]["User"]["properties"]["profile"]["properties"]["avatar"]
        candidate["components"]["schemas"]["User"]["properties"]["profile"]["properties"]["site"] = {
            "type": "string"
        }
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            kinds(result),
            [
                ("/users", "get", f"{USERS_200}[].profile.avatar", "property_removed", True),
                ("/users", "get", f"{USERS_200}[].profile.site", "property_added", False),
            ],
        )

    def test_recursive_schema_terminates(self) -> None:
        def spec(extra: bool) -> dict:
            node = {
                "type": "object",
                "properties": {"children": {"type": "array", "items": {"$ref": "#/components/schemas/Node"}}},
            }
            if extra:
                node["properties"]["label"] = {"type": "string"}
            return {
                "paths": {
                    "/tree": {
                        "get": {
                            "responses": {
                                "200": {
                                    "content": {
                                        "application/json": {"schema": {"$ref": "#/components/schemas/Node"}}
                                    }
                                }
                            }
                        }
                    }
                },
                "components": {"schemas": {"Node": node}},
            }

        result = diff_openapi(spec(False), spec(True))
        self.assertEqual(
            kinds(result),
            [("/tree", "get", "responses.200.application/json.label", "property_added", False)],
        )


class TestAdditions(unittest.TestCase):
    def test_new_path_method_and_status_are_not_breaking(self) -> None:
        candidate = base_spec()
        candidate["paths"]["/teams"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate["paths"]["/users/{id}"]["patch"] = {"responses": {"200": {"description": "ok"}}}
        candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        result = diff_openapi(base_spec(), candidate)
        self.assertEqual(
            kinds(result),
            [
                ("/teams", None, "", "path_added", False),
                ("/users", "post", "responses.409", "response_added", False),
                ("/users/{id}", "patch", "", "operation_added", False),
            ],
        )
        self.assertFalse(result.has_breaking_changes)


class TestDeterminism(unittest.TestCase):
    def test_sorted_and_independent_of_key_order(self) -> None:
        candidate = base_spec()
        del candidate["paths"]["/users/{id}"]["delete"]
        candidate["paths"]["/users/{id}"]["patch"] = {"responses": {}}
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "a", "in": "query", "required": True})
        reordered = copy.deepcopy(candidate)
        reordered["paths"] = dict(reversed(list(reordered["paths"].items())))
        for item in reordered["paths"].values():
            item_items = list(item.items())
            item.clear()
            item.update(reversed(item_items))

        first = diff_openapi(base_spec(), candidate)
        second = diff_openapi(base_spec(), reordered)
        self.assertEqual(first, second)
        self.assertEqual(
            kinds(first),
            [
                ("/users", "get", "parameters.query.a", "required_parameter_added", True),
                ("/users", "post", "responses.400", "response_removed", True),
                ("/users/{id}", "delete", "", "operation_removed", True),
                ("/users/{id}", "patch", "", "operation_added", False),
            ],
        )
        self.assertIsInstance(first.changes[0], ApiChange)
        self.assertTrue(first.has_breaking_changes)


if __name__ == "__main__":
    unittest.main()
