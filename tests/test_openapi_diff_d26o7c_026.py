import copy
import unittest

from repo_ready.openapi_diff_d26o7c_026 import (
    CHANGE_KINDS,
    ApiChange,
    OpenApiDiff,
    diff_openapi,
)

JSON = "application/json"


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
                                JSON: {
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
                            JSON: {
                                "schema": {
                                    "type": "object",
                                    "required": ["name"],
                                    "properties": {
                                        "name": {"type": "string"},
                                        "role": {
                                            "type": "string",
                                            "enum": ["admin", "member", "guest"],
                                        },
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
                "parameters": [
                    {"name": "id", "in": "path", "required": True, "schema": {"type": "string"}},
                ],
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


def _kinds(result: OpenApiDiff) -> list[tuple[str, str, str | None, str]]:
    return [(c.kind, c.path, c.method, c.location) for c in result.changes]


def _post_body_schema(spec: dict) -> dict:
    return spec["paths"]["/users"]["post"]["requestBody"]["content"][JSON]["schema"]


class TestIdenticalSpecs(unittest.TestCase):
    def test_no_changes(self) -> None:
        result = diff_openapi(_base_spec(), _base_spec())
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)
        self.assertIs(type(result.has_breaking_changes), bool)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self) -> None:
        candidate = _base_spec()
        del candidate["paths"]["/users/{id}"]
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(_kinds(result), [("path_removed", "/users/{id}", None, "")])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method(self) -> None:
        candidate = _base_spec()
        del candidate["paths"]["/users/{id}"]["delete"]
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(_kinds(result), [("operation_removed", "/users/{id}", "delete", "")])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_response_code(self) -> None:
        candidate = _base_spec()
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(_kinds(result), [("response_removed", "/users", "post", "response[400]")])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_response_property(self) -> None:
        candidate = _base_spec()
        del candidate["components"]["schemas"]["User"]["properties"]["email"]
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(result),
            [("response_property_removed", "/users", "get", f"response[200][{JSON}][].email")],
        )
        self.assertTrue(result.has_breaking_changes)


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self) -> None:
        candidate = _base_spec()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(result),
            [("required_parameter_added", "/users", "get", "parameter[header:tenant]")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_parameter_becoming_required_is_breaking(self) -> None:
        candidate = _base_spec()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(result),
            [("parameter_became_required", "/users", "get", "parameter[query:limit]")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_new_optional_parameter_is_not_breaking(self) -> None:
        candidate = _base_spec()
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(result), [("optional_parameter_added", "/users", "get", "parameter[query:q]")]
        )
        self.assertFalse(result.has_breaking_changes)

    def test_path_level_parameter_applies_to_every_operation(self) -> None:
        candidate = _base_spec()
        candidate["paths"]["/users/{id}"]["parameters"].append(
            {"name": "version", "in": "query", "required": True}
        )
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("required_parameter_added", "/users/{id}", "get", "parameter[query:version]"),
                ("required_parameter_added", "/users/{id}", "delete", "parameter[query:version]"),
            ],
        )


class TestRequestSchema(unittest.TestCase):
    def test_additive_optional_field_is_not_breaking(self) -> None:
        candidate = _base_spec()
        _post_body_schema(candidate)["properties"]["bio"] = {"type": "string"}
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(result),
            [("optional_request_property_added", "/users", "post", f"request[{JSON}].bio")],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_new_required_field_is_breaking(self) -> None:
        candidate = _base_spec()
        schema = _post_body_schema(candidate)
        schema["properties"]["age"] = {"type": "integer"}
        schema["required"].append("age")
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(result),
            [("required_request_property_added", "/users", "post", f"request[{JSON}].age")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_existing_field_becoming_required_is_breaking(self) -> None:
        candidate = _base_spec()
        _post_body_schema(candidate)["required"].append("role")
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(result),
            [("request_property_became_required", "/users", "post", f"request[{JSON}].role")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_narrowed_enum_is_breaking(self) -> None:
        candidate = _base_spec()
        _post_body_schema(candidate)["properties"]["role"]["enum"] = ["admin", "member"]
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(result), [("enum_narrowed", "/users", "post", f"request[{JSON}].role")]
        )
        self.assertIn("'guest'", result.changes[0].message)
        self.assertTrue(result.has_breaking_changes)

    def test_widened_enum_is_not_breaking(self) -> None:
        candidate = _base_spec()
        _post_body_schema(candidate)["properties"]["role"]["enum"].append("owner")
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(result), [("enum_widened", "/users", "post", f"request[{JSON}].role")]
        )
        self.assertFalse(result.has_breaking_changes)

    def test_type_change_is_breaking(self) -> None:
        candidate = _base_spec()
        _post_body_schema(candidate)["properties"]["name"] = {"type": "integer"}
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(result), [("type_changed", "/users", "post", f"request[{JSON}].name")]
        )
        self.assertTrue(result.has_breaking_changes)


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_required_field(self) -> None:
        candidate = _base_spec()
        address = _post_body_schema(candidate)["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(result),
            [("required_request_property_added", "/users", "post", f"request[{JSON}].address.zip")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_nested_response_property_through_ref_and_items(self) -> None:
        candidate = _base_spec()
        profile = candidate["components"]["schemas"]["User"]["properties"]["profile"]
        del profile["properties"]["nickname"]
        profile["properties"]["avatar"] = {"type": "string"}
        result = diff_openapi(_base_spec(), candidate)
        where = f"response[200][{JSON}][].profile"
        self.assertEqual(
            _kinds(result),
            [
                ("response_property_added", "/users", "get", f"{where}.avatar"),
                ("response_property_removed", "/users", "get", f"{where}.nickname"),
            ],
        )
        self.assertEqual([c.breaking for c in result.changes], [False, True])
        self.assertTrue(result.has_breaking_changes)

    def test_recursive_schema_terminates(self) -> None:
        def spec() -> dict:
            node = {
                "type": "object",
                "properties": {"children": {"type": "array", "items": {"$ref": "#/components/schemas/Node"}}},
            }
            return {
                "paths": {
                    "/tree": {
                        "get": {
                            "responses": {
                                "200": {"content": {JSON: {"schema": {"$ref": "#/components/schemas/Node"}}}}
                            }
                        }
                    }
                },
                "components": {"schemas": {"Node": node}},
            }

        candidate = spec()
        candidate["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        result = diff_openapi(spec(), candidate)
        self.assertEqual(
            _kinds(result),
            [("response_property_added", "/tree", "get", f"response[200][{JSON}].label")],
        )


class TestAdditiveEndpoints(unittest.TestCase):
    def test_new_path_method_and_response_are_not_breaking(self) -> None:
        candidate = _base_spec()
        candidate["paths"]["/health"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate["paths"]["/users/{id}"]["patch"] = {"responses": {"200": {"description": "ok"}}}
        candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("path_added", "/health", None, ""),
                ("response_added", "/users", "post", "response[409]"),
                ("operation_added", "/users/{id}", "patch", ""),
            ],
        )
        self.assertFalse(result.has_breaking_changes)


class TestDeterminism(unittest.TestCase):
    def _candidate(self) -> dict:
        candidate = _base_spec()
        del candidate["paths"]["/users/{id}"]["delete"]
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        _post_body_schema(candidate)["properties"]["bio"] = {"type": "string"}
        candidate["paths"]["/a"] = {"get": {}}
        return candidate

    def test_changes_are_sorted_and_repeatable(self) -> None:
        first = diff_openapi(_base_spec(), self._candidate())
        second = diff_openapi(_base_spec(), self._candidate())
        self.assertEqual(first, second)
        self.assertEqual(
            [(c.path, c.method) for c in first.changes],
            [("/a", None), ("/users", "get"), ("/users", "post"), ("/users/{id}", "delete")],
        )

    def test_order_independent_of_dict_insertion(self) -> None:
        candidate = self._candidate()
        reversed_paths = dict(reversed(list(candidate["paths"].items())))
        shuffled = copy.deepcopy(candidate)
        shuffled["paths"] = reversed_paths
        self.assertEqual(diff_openapi(_base_spec(), candidate), diff_openapi(_base_spec(), shuffled))

    def test_breaking_flag_matches_kind_table(self) -> None:
        result = diff_openapi(_base_spec(), self._candidate())
        for change in result.changes:
            self.assertIsInstance(change, ApiChange)
            self.assertEqual(change.breaking, CHANGE_KINDS[change.kind])
            self.assertEqual(change.to_dict()["kind"], change.kind)
        self.assertEqual(len(result.breaking_changes), 2)


class TestErrors(unittest.TestCase):
    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], _base_spec())

    def test_unresolvable_ref(self) -> None:
        candidate = _base_spec()
        candidate["paths"]["/users"]["get"]["responses"]["200"]["content"][JSON]["schema"]["items"] = {
            "$ref": "#/components/schemas/Missing"
        }
        with self.assertRaises(ValueError):
            diff_openapi(_base_spec(), candidate)


if __name__ == "__main__":
    unittest.main()
