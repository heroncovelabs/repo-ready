import copy
import unittest

from repo_ready.openapi_diff_d26o7c_014 import CHANGE_KINDS, Change, diff_openapi


def _base() -> dict:
    return {
        "openapi": "3.0.3",
        "paths": {
            "/users": {
                "parameters": [{"name": "tenant", "in": "header"}],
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
                                "schema": {"$ref": "#/components/schemas/NewUser"}
                            }
                        }
                    },
                    "responses": {"201": {"description": "created"}, "400": {}},
                },
            },
            "/users/{id}": {
                "delete": {
                    "parameters": [{"name": "id", "in": "path"}],
                    "responses": {"204": {}},
                }
            },
        },
        "components": {
            "schemas": {
                "User": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "name": {"type": "string"},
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


def _kinds(result) -> list[tuple[str, str, str | None, str]]:
    return [(c.kind, c.path, c.method, c.location) for c in result.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self) -> None:
        result = diff_openapi(_base(), _base())
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_missing_paths(self) -> None:
        self.assertEqual(diff_openapi({}, {"paths": {}}).changes, ())

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], {})


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users/{id}"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(_kinds(result), [("path_removed", "/users/{id}", None, "")])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_operation(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users"]["post"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(_kinds(result), [("operation_removed", "/users", "post", "")])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_response_status(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result), [("response_removed", "/users", "post", "response 400")]
        )
        self.assertTrue(result.has_breaking_changes)

    def test_removed_nested_response_property(self) -> None:
        candidate = _base()
        del candidate["components"]["schemas"]["User"]["properties"]["address"]["properties"]["zip"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [(
                "response_property_removed", "/users", "get",
                "response 200 application/json [].address.zip",
            )],
        )
        self.assertTrue(result.has_breaking_changes)


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "org", "in": "query", "required": True}
        )
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [("required_parameter_added", "/users", "get", "parameter query:org")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_optional_parameter_becoming_required(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["parameters"][0]["required"] = True
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("parameter_became_required", "/users", "get", "parameter header:tenant"),
                ("parameter_became_required", "/users", "post", "parameter header:tenant"),
            ],
        )

    def test_new_optional_parameter_is_not_breaking(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [("optional_parameter_added", "/users", "get", "parameter query:q")],
        )
        self.assertFalse(result.has_breaking_changes)


class TestRequestSchema(unittest.TestCase):
    def test_new_required_request_field(self) -> None:
        candidate = _base()
        schema = candidate["components"]["schemas"]["NewUser"]
        schema["properties"]["email"] = {"type": "string"}
        schema["required"].append("email")
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [("request_field_required_added", "/users", "post", "request application/json .email")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_existing_field_becoming_required(self) -> None:
        candidate = _base()
        candidate["components"]["schemas"]["NewUser"]["required"].append("role")
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [("request_field_became_required", "/users", "post", "request application/json .role")],
        )

    def test_request_body_becoming_required(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["post"]["requestBody"]["required"] = True
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result), [("request_body_became_required", "/users", "post", "request")]
        )

    def test_narrowed_enum_is_breaking(self) -> None:
        candidate = _base()
        candidate["components"]["schemas"]["NewUser"]["properties"]["role"]["enum"] = ["admin"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [("request_enum_narrowed", "/users", "post", "request application/json .role")],
        )
        self.assertIn("'guest', 'member'", result.changes[0].message)
        self.assertTrue(result.has_breaking_changes)

    def test_widened_request_enum_is_not_breaking(self) -> None:
        candidate = _base()
        candidate["components"]["schemas"]["NewUser"]["properties"]["role"]["enum"].append("owner")
        result = diff_openapi(_base(), candidate)
        self.assertEqual([c.kind for c in result.changes], ["request_enum_widened"])
        self.assertFalse(result.has_breaking_changes)

    def test_nested_required_field(self) -> None:
        candidate = _base()
        address = candidate["components"]["schemas"]["NewUser"]["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [(
                "request_field_required_added", "/users", "post",
                "request application/json .address.zip",
            )],
        )

    def test_type_change(self) -> None:
        candidate = _base()
        candidate["components"]["schemas"]["NewUser"]["properties"]["name"]["type"] = "integer"
        result = diff_openapi(_base(), candidate)
        self.assertEqual([c.kind for c in result.changes], ["schema_type_changed"])
        self.assertTrue(result.has_breaking_changes)


class TestAdditiveChanges(unittest.TestCase):
    def test_additive_optional_fields_are_not_breaking(self) -> None:
        candidate = _base()
        schemas = candidate["components"]["schemas"]
        schemas["NewUser"]["properties"]["address"]["properties"]["street"] = {"type": "string"}
        schemas["User"]["properties"]["email"] = {"type": "string"}
        candidate["paths"]["/users"]["post"]["responses"]["409"] = {}
        candidate["paths"]["/users"]["put"] = {"responses": {"200": {}}}
        candidate["paths"]["/teams"] = {"get": {"responses": {"200": {}}}}
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("path_added", "/teams", None, ""),
                ("response_property_added", "/users", "get", "response 200 application/json [].email"),
                ("operation_added", "/users", "put", ""),
                ("request_field_optional_added", "/users", "post",
                 "request application/json .address.street"),
                ("response_added", "/users", "post", "response 409"),
            ],
        )
        self.assertFalse(result.has_breaking_changes)
        self.assertTrue(all(not change.breaking for change in result.changes))


class TestDeterminism(unittest.TestCase):
    def test_sorted_and_order_independent(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users/{id}"]
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "org", "in": "query", "required": True}
        )
        candidate["components"]["schemas"]["User"]["properties"]["nickname"] = {"type": "string"}
        reordered = copy.deepcopy(candidate)
        reordered["paths"] = dict(reversed(list(reordered["paths"].items())))

        first = diff_openapi(_base(), candidate)
        second = diff_openapi(_base(), reordered)
        self.assertEqual(first, second)
        self.assertEqual(
            [c.kind for c in first.changes],
            ["required_parameter_added", "response_property_added", "path_removed"],
        )
        self.assertTrue(first.has_breaking_changes)

    def test_to_dict(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users/{id}"]
        payload = diff_openapi(_base(), candidate).to_dict()
        self.assertEqual(
            payload,
            {
                "has_breaking_changes": True,
                "changes": [{
                    "kind": "path_removed", "path": "/users/{id}", "method": None,
                    "location": "", "message": "path /users/{id} was removed",
                    "breaking": True,
                }],
            },
        )

    def test_every_kind_has_a_severity(self) -> None:
        self.assertTrue(all(isinstance(value, bool) for value in CHANGE_KINDS.values()))
        self.assertTrue(Change("path_removed", "/x", None, "", "").breaking)


class TestRefs(unittest.TestCase):
    def test_recursive_schema_terminates(self) -> None:
        document = _base()
        document["components"]["schemas"]["User"]["properties"]["manager"] = {
            "$ref": "#/components/schemas/User"
        }
        self.assertEqual(diff_openapi(document, copy.deepcopy(document)).changes, ())

    def test_remote_ref_is_rejected(self) -> None:
        document = _base()
        document["paths"]["/users"]["post"]["requestBody"] = {"$ref": "other.yaml#/Body"}
        with self.assertRaises(ValueError):
            diff_openapi(document, document)


if __name__ == "__main__":
    unittest.main()
