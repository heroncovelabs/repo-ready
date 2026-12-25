import copy
import unittest

from repo_ready.openapi_diff_d25o1_033 import ApiChange, diff_openapi


def spec() -> dict:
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


def kinds(diff) -> list[tuple[str, str, str | None, str]]:
    return [(c.kind, c.path, c.method, c.location) for c in diff.changes]


class TestIdentical(unittest.TestCase):
    def test_no_changes(self) -> None:
        diff = diff_openapi(spec(), spec())
        self.assertEqual(diff.changes, ())
        self.assertFalse(diff.has_breaking_changes)

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], spec())


class TestBreakingRemovals(unittest.TestCase):
    def test_path_removed(self) -> None:
        candidate = spec()
        del candidate["paths"]["/users/{id}"]
        diff = diff_openapi(spec(), candidate)
        self.assertEqual(kinds(diff), [("path_removed", "/users/{id}", None, "")])
        self.assertTrue(diff.has_breaking_changes)

    def test_operation_removed(self) -> None:
        candidate = spec()
        del candidate["paths"]["/users"]["post"]
        diff = diff_openapi(spec(), candidate)
        self.assertEqual(kinds(diff), [("operation_removed", "/users", "post", "")])
        self.assertTrue(diff.has_breaking_changes)

    def test_response_status_removed(self) -> None:
        candidate = spec()
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        diff = diff_openapi(spec(), candidate)
        self.assertEqual(kinds(diff), [("response_removed", "/users", "post", "response[400]")])
        self.assertTrue(diff.has_breaking_changes)

    def test_response_property_removed(self) -> None:
        candidate = spec()
        del candidate["components"]["schemas"]["User"]["properties"]["id"]
        diff = diff_openapi(spec(), candidate)
        self.assertEqual(
            kinds(diff),
            [("response_property_removed", "/users", "get", "response[200][application/json][].id")],
        )
        self.assertTrue(diff.has_breaking_changes)


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter(self) -> None:
        candidate = spec()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "X-Tenant", "in": "header", "required": True}
        )
        diff = diff_openapi(spec(), candidate)
        self.assertEqual(
            kinds(diff), [("required_parameter_added", "/users", "get", "parameter[header].X-Tenant")]
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_parameter_became_required(self) -> None:
        candidate = spec()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        diff = diff_openapi(spec(), candidate)
        self.assertEqual(
            kinds(diff), [("parameter_became_required", "/users", "get", "parameter[query].limit")]
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_new_optional_parameter_is_not_breaking(self) -> None:
        candidate = spec()
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        diff = diff_openapi(spec(), candidate)
        self.assertEqual(
            kinds(diff), [("optional_parameter_added", "/users", "get", "parameter[query].offset")]
        )
        self.assertFalse(diff.has_breaking_changes)


class TestRequestFields(unittest.TestCase):
    def body(self, document: dict) -> dict:
        return document["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]

    def test_new_required_request_field(self) -> None:
        candidate = spec()
        self.body(candidate)["properties"]["email"] = {"type": "string"}
        self.body(candidate)["required"].append("email")
        diff = diff_openapi(spec(), candidate)
        self.assertEqual(
            kinds(diff),
            [("required_request_field_added", "/users", "post", "request[application/json].email")],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_existing_request_field_became_required(self) -> None:
        candidate = spec()
        self.body(candidate)["required"].append("role")
        diff = diff_openapi(spec(), candidate)
        self.assertEqual(
            kinds(diff),
            [("request_field_became_required", "/users", "post", "request[application/json].role")],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_narrowed_enum_is_breaking(self) -> None:
        candidate = spec()
        self.body(candidate)["properties"]["role"]["enum"] = ["member"]
        diff = diff_openapi(spec(), candidate)
        self.assertEqual(
            kinds(diff), [("enum_narrowed", "/users", "post", "request[application/json].role")]
        )
        self.assertIn("'admin'", diff.changes[0].message)
        self.assertTrue(diff.has_breaking_changes)

    def test_widened_enum_is_not_breaking(self) -> None:
        candidate = spec()
        self.body(candidate)["properties"]["role"]["enum"].append("guest")
        diff = diff_openapi(spec(), candidate)
        self.assertEqual(
            kinds(diff), [("enum_widened", "/users", "post", "request[application/json].role")]
        )
        self.assertFalse(diff.has_breaking_changes)


class TestAdditiveChanges(unittest.TestCase):
    def test_additive_optional_fields_are_not_breaking(self) -> None:
        candidate = spec()
        body = candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]
        body["schema"]["properties"]["nickname"] = {"type": "string"}
        candidate["components"]["schemas"]["User"]["properties"]["created"] = {"type": "string"}
        candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        candidate["paths"]["/users/{id}"]["get"] = {"responses": {"200": {"description": "ok"}}}
        candidate["paths"]["/health"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        diff = diff_openapi(spec(), candidate)
        self.assertEqual(
            kinds(diff),
            [
                ("path_added", "/health", None, ""),
                ("response_property_added", "/users", "get", "response[200][application/json][].created"),
                ("optional_request_field_added", "/users", "post", "request[application/json].nickname"),
                ("response_added", "/users", "post", "response[409]"),
                ("operation_added", "/users/{id}", "get", ""),
            ],
        )
        self.assertFalse(diff.has_breaking_changes)
        self.assertTrue(all(not change.breaking for change in diff.changes))


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_field_required(self) -> None:
        candidate = spec()
        address = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        diff = diff_openapi(spec(), candidate)
        self.assertEqual(
            kinds(diff),
            [("required_request_field_added", "/users", "post", "request[application/json].address.zip")],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_nested_response_property_removed_through_ref(self) -> None:
        candidate = spec()
        del candidate["components"]["schemas"]["User"]["properties"]["profile"]["properties"]["email"]
        diff = diff_openapi(spec(), candidate)
        self.assertEqual(
            kinds(diff),
            [(
                "response_property_removed", "/users", "get",
                "response[200][application/json][].profile.email",
            )],
        )

    def test_recursive_schema_terminates(self) -> None:
        base = spec()
        user = base["components"]["schemas"]["User"]
        user["properties"]["manager"] = {"$ref": "#/components/schemas/User"}
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["User"]["properties"]["name"] = {"type": "string"}
        diff = diff_openapi(base, candidate)
        self.assertEqual(
            kinds(diff),
            [("response_property_added", "/users", "get", "response[200][application/json][].name")],
        )


class TestOrderingAndSerialisation(unittest.TestCase):
    def test_changes_sorted_deterministically(self) -> None:
        candidate = spec()
        del candidate["paths"]["/users/{id}"]
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        candidate["paths"]["/a"] = {"get": {"responses": {}}}
        reordered = dict(reversed(list(candidate["paths"].items())))
        first = diff_openapi(spec(), candidate)
        second = diff_openapi(spec(), {**candidate, "paths": reordered})
        self.assertEqual(first, second)
        self.assertEqual(
            kinds(first),
            [
                ("path_added", "/a", None, ""),
                ("parameter_became_required", "/users", "get", "parameter[query].limit"),
                ("response_removed", "/users", "post", "response[400]"),
                ("path_removed", "/users/{id}", None, ""),
            ],
        )

    def test_to_dict(self) -> None:
        candidate = spec()
        del candidate["paths"]["/users/{id}"]
        payload = diff_openapi(spec(), candidate).to_dict()
        self.assertEqual(
            payload,
            {
                "has_breaking_changes": True,
                "changes": [
                    {
                        "kind": "path_removed",
                        "path": "/users/{id}",
                        "method": None,
                        "location": "",
                        "message": "path /users/{id} was removed",
                        "breaking": True,
                    }
                ],
            },
        )
        self.assertIsInstance(ApiChange("path_added", "/x", None, "", "m").breaking, bool)


if __name__ == "__main__":
    unittest.main()
