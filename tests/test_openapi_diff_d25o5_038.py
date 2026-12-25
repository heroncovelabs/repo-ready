import copy
import unittest

from repo_ready.openapi_diff_d25o5_038 import BREAKING, NON_BREAKING, Change, diff_openapi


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
                                "properties": {
                                    "city": {"type": "string"},
                                    "zip": {"type": "string"},
                                },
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
        "/health": {"get": {"responses": {"200": {}}}},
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
                        "properties": {"bio": {"type": "string"}, "avatar": {"type": "string"}},
                    },
                },
            }
        }
    },
}


def _records(result):
    return [(c.severity, c.kind, c.path, c.method, c.location) for c in result.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self) -> None:
        result = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_documents_without_paths(self) -> None:
        self.assertEqual(diff_openapi({}, {"paths": {}}).changes, ())

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi(BASE, ["not", "a", "spec"])


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_records(result), [(BREAKING, "endpoint_removed", "/health", "", "")])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]["delete"]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [(BREAKING, "operation_removed", "/users/{id}", "delete", "")],
        )

    def test_removed_response_status(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [(BREAKING, "response_status_removed", "/users", "post", "response 400")],
        )

    def test_removed_response_property_through_ref(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["components"]["schemas"]["User"]["properties"]["name"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(result),
            [
                (BREAKING, "response_property_removed", "/users", "get",
                 "response 200 application/json $[].name"),
                (BREAKING, "response_property_removed", "/users", "post",
                 "response 201 application/json $.name"),
                (BREAKING, "response_property_removed", "/users/{id}", "get",
                 "response 200 application/json $.name"),
            ],
        )

    def test_removed_request_property_is_not_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        del schema["properties"]["role"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(result),
            [(NON_BREAKING, "request_property_removed", "/users", "post",
              "request application/json $.role")],
        )
        self.assertFalse(result.has_breaking_changes)


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "X-Tenant", "in": "header", "required": True}
        )
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(result),
            [(BREAKING, "required_parameter_added", "/users", "get", "parameter header:X-Tenant")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_optional_parameter_became_required(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [(BREAKING, "parameter_became_required", "/users", "get", "parameter query:limit")],
        )

    def test_path_level_parameter_applies_to_every_operation(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users/{id}"]["parameters"].append(
            {"name": "version", "in": "query", "required": True}
        )
        self.assertEqual(
            [(c.kind, c.method) for c in diff_openapi(BASE, candidate).changes],
            [("required_parameter_added", "delete"), ("required_parameter_added", "get")],
        )

    def test_new_optional_parameter_is_not_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(result),
            [(NON_BREAKING, "optional_parameter_added", "/users", "get", "parameter query:offset")],
        )
        self.assertFalse(result.has_breaking_changes)


class TestRequestFields(unittest.TestCase):
    def _request_schema(self, document):
        return document["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]

    def test_additive_optional_field_is_not_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        self._request_schema(candidate)["properties"]["nickname"] = {"type": "string"}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(result),
            [(NON_BREAKING, "request_property_added", "/users", "post",
              "request application/json $.nickname")],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_new_required_field(self) -> None:
        candidate = copy.deepcopy(BASE)
        schema = self._request_schema(candidate)
        schema["properties"]["email"] = {"type": "string"}
        schema["required"].append("email")
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [(BREAKING, "request_required_property_added", "/users", "post",
              "request application/json $.email")],
        )

    def test_existing_field_became_required(self) -> None:
        candidate = copy.deepcopy(BASE)
        self._request_schema(candidate)["required"].append("role")
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [(BREAKING, "request_property_became_required", "/users", "post",
              "request application/json $.role")],
        )

    def test_narrowed_enum_is_breaking_and_widened_is_not(self) -> None:
        narrowed = copy.deepcopy(BASE)
        self._request_schema(narrowed)["properties"]["role"]["enum"] = ["admin", "member"]
        result = diff_openapi(BASE, narrowed)
        self.assertEqual([c.kind for c in result.changes], ["enum_narrowed"])
        self.assertIn("'guest'", result.changes[0].message)
        self.assertTrue(result.has_breaking_changes)

        widened = copy.deepcopy(BASE)
        self._request_schema(widened)["properties"]["role"]["enum"].append("owner")
        result = diff_openapi(BASE, widened)
        self.assertEqual(
            [(c.severity, c.kind) for c in result.changes], [(NON_BREAKING, "enum_widened")]
        )

    def test_changed_type_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        self._request_schema(candidate)["properties"]["name"]["type"] = "integer"
        self.assertEqual(
            [(c.severity, c.kind) for c in diff_openapi(BASE, candidate).changes],
            [(BREAKING, "type_changed")],
        )


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_required_field(self) -> None:
        candidate = copy.deepcopy(BASE)
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        address = schema["properties"]["address"]
        address["properties"]["country"] = {"type": "string"}
        address["required"] = ["country", "city"]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                (BREAKING, "request_property_became_required", "/users", "post",
                 "request application/json $.address.city"),
                (BREAKING, "request_required_property_added", "/users", "post",
                 "request application/json $.address.country"),
            ],
        )

    def test_nested_response_property_removed_and_added(self) -> None:
        candidate = copy.deepcopy(BASE)
        profile = candidate["components"]["schemas"]["User"]["properties"]["profile"]
        del profile["properties"]["avatar"]
        profile["properties"]["website"] = {"type": "string"}
        result = diff_openapi(BASE, candidate)
        by_location = {(c.path, c.method, c.location): (c.severity, c.kind) for c in result.changes}
        self.assertEqual(
            by_location[("/users/{id}", "get", "response 200 application/json $.profile.avatar")],
            (BREAKING, "response_property_removed"),
        )
        self.assertEqual(
            by_location[("/users", "get", "response 200 application/json $[].profile.website")],
            (NON_BREAKING, "response_property_added"),
        )
        self.assertEqual(len(result.changes), 6)
        self.assertTrue(result.has_breaking_changes)

    def test_recursive_schema_terminates(self) -> None:
        def spec(extra):
            node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}, **extra}}
            return {
                "paths": {"/tree": {"get": {"responses": {"200": _json({"$ref": "#/components/schemas/Node"})}}}},
                "components": {"schemas": {"Node": node}},
            }

        result = diff_openapi(spec({"label": {"type": "string"}}), spec({}))
        self.assertEqual(
            [c.location for c in result.changes], ["response 200 application/json $.label"]
        )


class TestAdditionsAndOrdering(unittest.TestCase):
    def test_additions_are_not_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/metrics"] = {"get": {}}
        candidate["paths"]["/health"]["head"] = {}
        candidate["paths"]["/health"]["get"]["responses"]["503"] = {}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(result),
            [
                (NON_BREAKING, "response_status_added", "/health", "get", "response 503"),
                (NON_BREAKING, "operation_added", "/health", "head", ""),
                (NON_BREAKING, "endpoint_added", "/metrics", "", ""),
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_changes_are_sorted_and_deterministic(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        del candidate["paths"]["/users/{id}"]["delete"]
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "query", "required": True}
        )
        first = diff_openapi(BASE, candidate)
        reordered = copy.deepcopy(candidate)
        reordered["paths"] = dict(reversed(list(candidate["paths"].items())))
        self.assertEqual(first, diff_openapi(BASE, reordered))
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertEqual(
            [(c.path, c.kind) for c in first.changes],
            [
                ("/health", "endpoint_removed"),
                ("/users", "required_parameter_added"),
                ("/users/{id}", "operation_removed"),
            ],
        )
        self.assertEqual(len(first.breaking_changes), 3)
        self.assertIsInstance(first.changes[0], Change)

    def test_integer_status_codes_match_strings(self) -> None:
        base = {"paths": {"/a": {"get": {"responses": {200: {}}}}}}
        candidate = {"paths": {"/a": {"get": {"responses": {"200": {}}}}}}
        self.assertEqual(diff_openapi(base, candidate).changes, ())


if __name__ == "__main__":
    unittest.main()
