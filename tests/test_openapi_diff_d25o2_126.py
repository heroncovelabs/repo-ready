import copy
import unittest

from repo_ready.openapi_diff_d25o2_126 import ApiChange, diff_openapi


def _base() -> dict:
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
                                    "schema": {"type": "array", "items": {"$ref": "#/components/schemas/User"}}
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
                                        "role": {"type": "string", "enum": ["admin", "member", "guest"]},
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
                "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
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
                            "properties": {"nickname": {"type": "string"}, "avatar": {"type": "string"}},
                        },
                    },
                }
            }
        },
    }


def _kinds(changes: tuple[ApiChange, ...]) -> list[tuple[str, str, str, str, bool]]:
    return [(c.path, c.method, c.location, c.kind, c.breaking) for c in changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self) -> None:
        result = diff_openapi(_base(), _base())
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], _base())


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users/{id}"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(_kinds(result.changes), [("/users/{id}", "", "", "path_removed", True)])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_operation(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users"]["post"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(_kinds(result.changes), [("/users", "POST", "", "operation_removed", True)])

    def test_removed_response_status(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(_kinds(result.changes), [("/users", "POST", "responses[400]", "response_removed", True)])

    def test_removed_response_property(self) -> None:
        candidate = _base()
        del candidate["components"]["schemas"]["User"]["properties"]["email"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result.changes),
            [("/users", "GET", "responses[200][application/json]#/items/properties/email", "property_removed", True)],
        )

    def test_removed_parameter(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"] = []
        result = diff_openapi(_base(), candidate)
        self.assertEqual(_kinds(result.changes), [("/users", "GET", "parameters[query:limit]", "parameter_removed", True)])


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True, "schema": {"type": "string"}}
        )
        result = diff_openapi(_base(), candidate)
        self.assertEqual(_kinds(result.changes), [("/users", "GET", "parameters[header:tenant]", "parameter_added", True)])

    def test_parameter_becoming_required_is_breaking(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result.changes), [("/users", "GET", "parameters[query:limit]", "parameter_required_added", True)]
        )

    def test_new_optional_parameter_is_not_breaking(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        result = diff_openapi(_base(), candidate)
        self.assertEqual(_kinds(result.changes), [("/users", "GET", "parameters[query:offset]", "parameter_added", False)])
        self.assertFalse(result.has_breaking_changes)

    def test_path_level_parameters_are_merged(self) -> None:
        candidate = _base()
        candidate["paths"]["/users/{id}"]["delete"]["parameters"] = [
            {"name": "id", "in": "path", "required": True, "schema": {"type": "integer"}}
        ]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result.changes), [("/users/{id}", "DELETE", "parameters[path:id]#", "type_changed", True)]
        )


class TestRequestSchemaFields(unittest.TestCase):
    def _request_schema(self, document: dict) -> dict:
        return document["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]

    def test_additive_optional_field_is_not_breaking(self) -> None:
        candidate = _base()
        self._request_schema(candidate)["properties"]["nickname"] = {"type": "string"}
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result.changes),
            [("/users", "POST", "requestBody[application/json]#/properties/nickname", "property_added", False)],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_newly_required_new_field_is_breaking(self) -> None:
        candidate = _base()
        schema = self._request_schema(candidate)
        schema["properties"]["team"] = {"type": "string"}
        schema["required"].append("team")
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result.changes),
            [("/users", "POST", "requestBody[application/json]#/properties/team", "property_added", True)],
        )

    def test_existing_field_becoming_required_is_breaking(self) -> None:
        candidate = _base()
        self._request_schema(candidate)["required"].append("role")
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result.changes),
            [("/users", "POST", "requestBody[application/json]#/properties/role", "required_added", True)],
        )

    def test_narrowed_enum_is_breaking_and_widened_is_not(self) -> None:
        narrowed = _base()
        self._request_schema(narrowed)["properties"]["role"]["enum"] = ["admin", "member"]
        widened = _base()
        self._request_schema(widened)["properties"]["role"]["enum"].append("owner")
        location = "requestBody[application/json]#/properties/role"
        self.assertEqual(
            _kinds(diff_openapi(_base(), narrowed).changes), [("/users", "POST", location, "enum_narrowed", True)]
        )
        self.assertEqual(
            _kinds(diff_openapi(_base(), widened).changes), [("/users", "POST", location, "enum_widened", False)]
        )

    def test_request_body_becoming_required_is_breaking(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["post"]["requestBody"]["required"] = True
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result.changes), [("/users", "POST", "requestBody", "request_body_required_added", True)]
        )


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_field_becoming_required(self) -> None:
        candidate = _base()
        address = candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"][
            "properties"
        ]["address"]
        address["required"] = ["city"]
        address["properties"]["zip"] = {"type": "string"}
        result = diff_openapi(_base(), candidate)
        prefix = "requestBody[application/json]#/properties/address/properties"
        self.assertEqual(
            _kinds(result.changes),
            [
                ("/users", "POST", f"{prefix}/city", "required_added", True),
                ("/users", "POST", f"{prefix}/zip", "property_added", False),
            ],
        )

    def test_nested_response_property_removed_through_ref(self) -> None:
        candidate = _base()
        del candidate["components"]["schemas"]["User"]["properties"]["profile"]["properties"]["avatar"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result.changes),
            [
                (
                    "/users",
                    "GET",
                    "responses[200][application/json]#/items/properties/profile/properties/avatar",
                    "property_removed",
                    True,
                )
            ],
        )

    def test_additive_response_property_is_not_breaking(self) -> None:
        candidate = _base()
        candidate["components"]["schemas"]["User"]["properties"]["profile"]["properties"]["bio"] = {"type": "string"}
        result = diff_openapi(_base(), candidate)
        self.assertEqual([c.kind for c in result.changes], ["property_added"])
        self.assertFalse(result.has_breaking_changes)

    def test_recursive_ref_terminates(self) -> None:
        base = _base()
        base["components"]["schemas"]["User"]["properties"]["manager"] = {"$ref": "#/components/schemas/User"}
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["User"]["properties"]["email"]["enum"] = ["a@example.com"]
        result = diff_openapi(base, candidate)
        self.assertIn("enum_narrowed", [c.kind for c in result.changes])
        self.assertTrue(result.has_breaking_changes)


class TestDeterminism(unittest.TestCase):
    def test_changes_are_sorted_and_stable(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users/{id}"]
        candidate["paths"]["/teams"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate["paths"]["/users"]["get"]["responses"]["404"] = {"description": "missing"}
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        first = diff_openapi(_base(), candidate)
        reordered = dict(reversed(list(candidate["paths"].items())))
        second = diff_openapi(_base(), {**candidate, "paths": reordered})
        self.assertEqual(first, second)
        self.assertEqual(
            _kinds(first.changes),
            [
                ("/teams", "", "", "path_added", False),
                ("/users", "GET", "responses[404]", "response_added", False),
                ("/users", "POST", "responses[400]", "response_removed", True),
                ("/users/{id}", "", "", "path_removed", True),
            ],
        )
        self.assertTrue(first.to_dict()["has_breaking_changes"])

    def test_integer_status_codes_match_string_codes(self) -> None:
        candidate = _base()
        responses = candidate["paths"]["/users"]["post"]["responses"]
        candidate["paths"]["/users"]["post"]["responses"] = {int(code): value for code, value in responses.items()}
        self.assertEqual(diff_openapi(_base(), candidate).changes, ())


if __name__ == "__main__":
    unittest.main()
