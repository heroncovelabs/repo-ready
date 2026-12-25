import copy
import unittest

from repo_ready.openapi_diff_d25o2_050 import (
    BREAKING,
    CHANGE_SEVERITY,
    NON_BREAKING,
    ApiChange,
    diff_openapi,
)


def _json(schema):
    return {"content": {"application/json": {"schema": schema}}}


BASE = {
    "openapi": "3.0.3",
    "info": {"title": "t", "version": "1"},
    "paths": {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query"}],
                "responses": {
                    "200": _json({"type": "array", "items": {"$ref": "#/components/schemas/User"}}),
                },
            },
            "post": {
                "requestBody": _json(
                    {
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
                ),
                "responses": {"201": _json({"$ref": "#/components/schemas/User"}), "400": {}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": _json({"$ref": "#/components/schemas/User"})}},
            "delete": {"responses": {"204": {}}},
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
                        "properties": {"email": {"type": "string"}, "bio": {"type": "string"}},
                    },
                },
            }
        }
    },
}


def _records(diff):
    return [(c.kind, c.path, c.method, c.location) for c in diff.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self) -> None:
        diff = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(diff.changes, ())
        self.assertFalse(diff.has_breaking_changes)

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi(BASE, "not a spec")


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(_records(diff), [("path_removed", "/users/{id}", None, None)])
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_operation(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]["delete"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(_records(diff), [("operation_removed", "/users/{id}", "delete", None)])
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_response_status(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(_records(diff), [("response_removed", "/users", "post", "response 400")])
        self.assertTrue(diff.has_breaking_changes)

    def test_narrowed_enum(self) -> None:
        candidate = copy.deepcopy(BASE)
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["role"]["enum"] = ["admin", "member"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(_records(diff), [("enum_narrowed", "/users", "post", "request role")])
        self.assertIn("'guest'", diff.changes[0].message)
        self.assertTrue(diff.has_breaking_changes)

    def test_type_change(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["components"]["schemas"]["User"]["properties"]["id"] = {"type": "integer"}
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [
                ("type_changed", "/users", "get", "response 200 [].id"),
                ("type_changed", "/users", "post", "response 201 id"),
                ("type_changed", "/users/{id}", "get", "response 200 id"),
            ],
        )


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "X-Tenant", "in": "header", "required": True}
        )
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [("required_parameter_added", "/users", "get", "parameter header:X-Tenant")],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_optional_parameter_becomes_required(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [("parameter_became_required", "/users", "get", "parameter query:limit")],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_new_optional_parameter_is_not_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [("optional_parameter_added", "/users", "get", "parameter query:offset")],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_new_required_request_field(self) -> None:
        candidate = copy.deepcopy(BASE)
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["email"] = {"type": "string"}
        schema["required"].append("email")
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff), [("required_request_field_added", "/users", "post", "request email")]
        )
        self.assertTrue(diff.has_breaking_changes)


class TestAdditiveChanges(unittest.TestCase):
    def test_additive_changes_are_not_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        users = candidate["paths"]["/users"]
        schema = users["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["nickname"] = {"type": "string"}
        schema["properties"]["role"]["enum"].append("owner")
        users["post"]["responses"]["409"] = {}
        users["put"] = {}
        candidate["components"]["schemas"]["User"]["properties"]["created"] = {"type": "string"}
        candidate["paths"]["/health"] = {"get": {}}

        diff = diff_openapi(BASE, candidate)
        self.assertFalse(diff.has_breaking_changes)
        self.assertEqual(diff.breaking_changes, ())
        self.assertEqual(
            _records(diff),
            [
                ("path_added", "/health", None, None),
                ("response_property_added", "/users", "get", "response 200 [].created"),
                ("operation_added", "/users", "put", None),
                ("optional_request_field_added", "/users", "post", "request nickname"),
                ("enum_widened", "/users", "post", "request role"),
                ("response_property_added", "/users", "post", "response 201 created"),
                ("response_added", "/users", "post", "response 409"),
                ("response_property_added", "/users/{id}", "get", "response 200 created"),
            ],
        )
        self.assertTrue(all(c.severity == NON_BREAKING for c in diff.changes))


class TestNestedSchemas(unittest.TestCase):
    def test_removed_nested_response_property(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["components"]["schemas"]["User"]["properties"]["profile"]["properties"]["bio"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [
                ("response_property_removed", "/users", "get", "response 200 [].profile.bio"),
                ("response_property_removed", "/users", "post", "response 201 profile.bio"),
                ("response_property_removed", "/users/{id}", "get", "response 200 profile.bio"),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_nested_request_field_becomes_required(self) -> None:
        candidate = copy.deepcopy(BASE)
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        address = schema["properties"]["address"]
        address["required"] = ["city", "zip"]
        address["properties"]["zip"] = {"type": "string"}
        address["properties"]["country"] = {"type": "string"}
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [
                ("request_field_became_required", "/users", "post", "request address.city"),
                ("optional_request_field_added", "/users", "post", "request address.country"),
                ("required_request_field_added", "/users", "post", "request address.zip"),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_recursive_schema_terminates(self) -> None:
        def spec(extra):
            node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}, **extra}}
            return {
                "paths": {"/tree": {"get": {"responses": {"200": _json({"$ref": "#/components/schemas/Node"})}}}},
                "components": {"schemas": {"Node": node}},
            }

        diff = diff_openapi(spec({"name": {"type": "string"}}), spec({}))
        self.assertEqual(
            _records(diff),
            [("response_property_removed", "/tree", "get", "response 200 name")],
        )


class TestDeterminism(unittest.TestCase):
    def test_order_is_independent_of_insertion_order(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]
        candidate["paths"]["/a"] = {"get": {}}
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        reordered = copy.deepcopy(candidate)
        reordered["paths"] = dict(reversed(list(candidate["paths"].items())))

        first, second = diff_openapi(BASE, candidate), diff_openapi(BASE, reordered)
        self.assertEqual(first, second)
        self.assertEqual(
            _records(first),
            [
                ("path_added", "/a", None, None),
                ("optional_parameter_added", "/users", "get", "parameter query:q"),
                ("path_removed", "/users/{id}", None, None),
            ],
        )

    def test_to_dict_and_severity_table(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]
        payload = diff_openapi(BASE, candidate).to_dict()
        self.assertEqual(
            payload,
            {
                "has_breaking_changes": True,
                "changes": [
                    {
                        "path": "/users/{id}",
                        "method": None,
                        "location": None,
                        "kind": "path_removed",
                        "message": "path /users/{id} was removed",
                        "severity": BREAKING,
                    }
                ],
            },
        )
        self.assertEqual(set(CHANGE_SEVERITY.values()), {BREAKING, NON_BREAKING})
        self.assertTrue(ApiChange("/x", None, None, "path_removed", "m").breaking)


if __name__ == "__main__":
    unittest.main()
