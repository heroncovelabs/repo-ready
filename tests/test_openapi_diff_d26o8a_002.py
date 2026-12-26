import copy
import unittest

from repo_ready.openapi_diff_d26o8a_002 import (
    BREAKING,
    NON_BREAKING,
    Change,
    diff_openapi,
)


def _base() -> dict:
    return {
        "openapi": "3.0.3",
        "paths": {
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
                                        "role": {"type": "string", "enum": ["admin", "user"]},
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
                        }
                    },
                    "responses": {"201": {"description": "created"}, "400": {}},
                },
            },
            "/users/{id}": {
                "parameters": [{"name": "id", "in": "path", "required": True}],
                "get": {"responses": {"200": {}}},
                "delete": {"responses": {"204": {}}},
            },
        },
        "components": {
            "schemas": {
                "User": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "name": {"type": "string"},
                        "profile": {
                            "type": "object",
                            "properties": {"bio": {"type": "string"}},
                        },
                    },
                }
            }
        },
    }


def _request_schema(document: dict) -> dict:
    return document["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"][
        "schema"
    ]


def _kinds(result) -> list[tuple[str, str, str, str]]:
    return [(c.path, c.method, c.location, c.kind) for c in result.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self) -> None:
        result = diff_openapi(_base(), _base())
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_empty_documents(self) -> None:
        self.assertEqual(diff_openapi({}, {}).changes, ())


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users/{id}"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(_kinds(result), [("/users/{id}", "", "", "path_removed")])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users/{id}"]["delete"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(_kinds(result), [("/users/{id}", "delete", "", "method_removed")])
        self.assertEqual(result.changes[0].severity, BREAKING)

    def test_removed_response_status(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(_kinds(result), [("/users", "post", "responses.400", "response_removed")])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_response_property(self) -> None:
        candidate = _base()
        del candidate["components"]["schemas"]["User"]["properties"]["name"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "get", "responses.200[application/json][].name", "property_removed")],
        )
        self.assertTrue(result.has_breaking_changes)


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "get", "parameters.header.tenant", "required_parameter_added")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_optional_parameter_became_required(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "get", "parameters.query.limit", "parameter_became_required")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_new_optional_parameter_is_not_breaking(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result), [("/users", "get", "parameters.query.q", "optional_parameter_added")]
        )
        self.assertFalse(result.has_breaking_changes)


class TestRequestSchema(unittest.TestCase):
    def test_new_required_request_field(self) -> None:
        candidate = _base()
        schema = _request_schema(candidate)
        schema["properties"]["email"] = {"type": "string"}
        schema["required"].append("email")
        result = diff_openapi(_base(), candidate)
        self.assertEqual(result.changes[0].kind, "required_property_added")
        self.assertTrue(result.has_breaking_changes)

    def test_existing_request_field_became_required(self) -> None:
        candidate = _base()
        _request_schema(candidate)["required"].append("role")
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "post", "requestBody[application/json].role", "property_became_required")],
        )

    def test_narrowed_enum(self) -> None:
        candidate = _base()
        _request_schema(candidate)["properties"]["role"]["enum"] = ["user"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual([c.kind for c in result.changes], ["enum_narrowed"])
        self.assertIn("'admin'", result.changes[0].message)
        self.assertTrue(result.has_breaking_changes)

    def test_widened_enum_is_not_breaking(self) -> None:
        candidate = _base()
        _request_schema(candidate)["properties"]["role"]["enum"].append("guest")
        result = diff_openapi(_base(), candidate)
        self.assertEqual([c.kind for c in result.changes], ["enum_widened"])
        self.assertFalse(result.has_breaking_changes)

    def test_type_change_is_breaking(self) -> None:
        candidate = _base()
        _request_schema(candidate)["properties"]["name"]["type"] = "integer"
        result = diff_openapi(_base(), candidate)
        self.assertEqual([c.kind for c in result.changes], ["type_changed"])
        self.assertTrue(result.has_breaking_changes)


class TestAdditiveChanges(unittest.TestCase):
    def test_additive_optional_fields_are_not_breaking(self) -> None:
        candidate = _base()
        _request_schema(candidate)["properties"]["nickname"] = {"type": "string"}
        candidate["components"]["schemas"]["User"]["properties"]["email"] = {"type": "string"}
        candidate["paths"]["/users"]["post"]["responses"]["409"] = {}
        candidate["paths"]["/health"] = {"get": {"responses": {"200": {}}}}
        candidate["paths"]["/users/{id}"]["patch"] = {"responses": {"200": {}}}
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/health", "", "", "path_added"),
                ("/users", "get", "responses.200[application/json][].email",
                 "optional_property_added"),
                ("/users", "post", "requestBody[application/json].nickname",
                 "optional_property_added"),
                ("/users", "post", "responses.409", "response_added"),
                ("/users/{id}", "patch", "", "method_added"),
            ],
        )
        self.assertTrue(all(c.severity == NON_BREAKING for c in result.changes))
        self.assertFalse(result.has_breaking_changes)

    def test_removed_request_field_is_not_breaking(self) -> None:
        candidate = _base()
        del _request_schema(candidate)["properties"]["role"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual([c.kind for c in result.changes], ["property_removed"])
        self.assertFalse(result.has_breaking_changes)


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_field_required(self) -> None:
        candidate = _base()
        _request_schema(candidate)["properties"]["address"]["required"] = ["zip"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "post", "requestBody[application/json].address.zip",
              "property_became_required")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_nested_response_property_removed_through_ref_and_items(self) -> None:
        candidate = _base()
        del candidate["components"]["schemas"]["User"]["properties"]["profile"]["properties"][
            "bio"
        ]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "get", "responses.200[application/json][].profile.bio",
              "property_removed")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_nested_additive_field_is_not_breaking(self) -> None:
        candidate = _base()
        _request_schema(candidate)["properties"]["address"]["properties"]["country"] = {
            "type": "string"
        }
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "post", "requestBody[application/json].address.country",
              "optional_property_added")],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_recursive_schema_terminates(self) -> None:
        base = _base()
        base["components"]["schemas"]["User"]["properties"]["manager"] = {
            "$ref": "#/components/schemas/User"
        }
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["User"]["properties"]["email"] = {"type": "string"}
        result = diff_openapi(base, candidate)
        self.assertEqual([c.kind for c in result.changes], ["optional_property_added"])


class TestOrderingAndInputs(unittest.TestCase):
    def test_changes_are_sorted_and_deterministic(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users/{id}"]
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        candidate["paths"]["/a"] = {"get": {}}
        first = diff_openapi(_base(), candidate)
        second = diff_openapi(_base(), copy.deepcopy(candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertEqual([c.path for c in first.changes][0], "/a")
        self.assertIsInstance(first.changes[0], Change)
        self.assertEqual(len(first.breaking_changes), 3)

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], {})

    def test_rejects_remote_ref(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"] = [{"$ref": "other.yaml#/p"}]
        with self.assertRaises(ValueError):
            diff_openapi(_base(), candidate)


if __name__ == "__main__":
    unittest.main()
