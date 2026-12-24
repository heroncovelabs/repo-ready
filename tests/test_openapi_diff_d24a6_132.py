import copy
import unittest

from repo_ready.openapi_diff_d24a6_132 import (
    BREAKING,
    NON_BREAKING,
    ChangeRecord,
    diff_openapi,
)

USER_SCHEMA = {
    "type": "object",
    "required": ["name"],
    "properties": {
        "name": {"type": "string"},
        "role": {"type": "string", "enum": ["admin", "member", "guest"]},
        "address": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
        },
    },
}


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
                    "200": {
                        "description": "ok",
                        **_json({"type": "array", "items": {"$ref": "#/components/schemas/User"}}),
                    }
                },
            },
            "post": {
                "requestBody": _json({"$ref": "#/components/schemas/User"}),
                "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {
                "responses": {"200": {"description": "ok", **_json(copy.deepcopy(USER_SCHEMA))}}
            },
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
    },
    "components": {"schemas": {"User": USER_SCHEMA}},
}


def _records(diff):
    return [(c.path, c.method, c.location, c.kind, c.severity) for c in diff.changes]


class TestIdentical(unittest.TestCase):
    def test_no_changes(self) -> None:
        diff = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(diff.changes, ())
        self.assertFalse(diff.has_breaking_changes)

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi(BASE, "nope")


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(_records(diff), [("/users/{id}", None, "", "path_removed", BREAKING)])
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_method(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]["delete"]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("/users/{id}", "delete", "", "method_removed", BREAKING)],
        )

    def test_removed_response_status(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("/users", "post", "responses.400", "response_removed", BREAKING)],
        )

    def test_removed_response_property(self) -> None:
        candidate = copy.deepcopy(BASE)
        schema = candidate["paths"]["/users/{id}"]["get"]["responses"]["200"]["content"]
        del schema["application/json"]["schema"]["properties"]["role"]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                (
                    "/users/{id}", "get", "responses.200.application/json.role",
                    "property_removed", BREAKING,
                )
            ],
        )

    def test_removed_request_property_is_not_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["components"]["schemas"]["User"]["properties"]["role"]
        diff = diff_openapi(BASE, candidate)
        request = [c for c in diff.changes if c.location.startswith("requestBody")]
        self.assertEqual(
            [(c.location, c.kind, c.severity) for c in request],
            [("requestBody.application/json.role", "property_removed", NON_BREAKING)],
        )
        # The same shared schema is also a response schema, so the gate trips.
        self.assertTrue(diff.has_breaking_changes)


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("/users", "get", "parameters.header.tenant", "required_parameter_added", BREAKING)],
        )

    def test_optional_parameter_became_required(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [("/users", "get", "parameters.query.limit", "parameter_became_required", BREAKING)],
        )

    def test_new_optional_parameter(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [("/users", "get", "parameters.query.q", "optional_parameter_added", NON_BREAKING)],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_parameter_ref_resolved(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["components"]["parameters"] = {
            "Tenant": {"name": "tenant", "in": "header", "required": True}
        }
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"$ref": "#/components/parameters/Tenant"}
        )
        self.assertTrue(diff_openapi(BASE, candidate).has_breaking_changes)


class TestRequestFields(unittest.TestCase):
    def _post_schema(self, candidate):
        return candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]

    def test_additive_optional_field(self) -> None:
        candidate = copy.deepcopy(BASE)
        self._post_schema(candidate)["schema"] = copy.deepcopy(USER_SCHEMA)
        self._post_schema(candidate)["schema"]["properties"]["nickname"] = {"type": "string"}
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [
                (
                    "/users", "post", "requestBody.application/json.nickname",
                    "optional_property_added", NON_BREAKING,
                )
            ],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_new_required_field(self) -> None:
        candidate = copy.deepcopy(BASE)
        schema = copy.deepcopy(USER_SCHEMA)
        schema["properties"]["email"] = {"type": "string"}
        schema["required"].append("email")
        self._post_schema(candidate)["schema"] = schema
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                (
                    "/users", "post", "requestBody.application/json.email",
                    "required_property_added", BREAKING,
                )
            ],
        )

    def test_existing_field_became_required(self) -> None:
        candidate = copy.deepcopy(BASE)
        schema = copy.deepcopy(USER_SCHEMA)
        schema["required"].append("role")
        self._post_schema(candidate)["schema"] = schema
        self.assertEqual(
            [c.kind for c in diff_openapi(BASE, candidate).breaking],
            ["property_became_required"],
        )

    def test_request_body_became_required(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["post"]["requestBody"]["required"] = True
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("/users", "post", "requestBody", "request_body_became_required", BREAKING)],
        )


class TestEnums(unittest.TestCase):
    def test_narrowed_enum_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["components"]["schemas"]["User"]["properties"]["role"]["enum"] = [
            "admin",
            "member",
        ]
        diff = diff_openapi(BASE, candidate)
        self.assertTrue(diff.breaking)
        self.assertEqual({c.kind for c in diff.changes}, {"enum_narrowed"})
        self.assertIn("guest", diff.changes[0].message)

    def test_widened_enum_is_not_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["components"]["schemas"]["User"]["properties"]["role"]["enum"].append("owner")
        diff = diff_openapi(BASE, candidate)
        self.assertFalse(diff.has_breaking_changes)
        self.assertEqual({c.kind for c in diff.changes}, {"enum_widened"})

    def test_parameter_enum_narrowed(self) -> None:
        base = copy.deepcopy(BASE)
        base["paths"]["/users"]["get"]["parameters"][0]["schema"] = {"enum": [10, 50]}
        candidate = copy.deepcopy(base)
        candidate["paths"]["/users"]["get"]["parameters"][0]["schema"] = {"enum": [10]}
        self.assertEqual(
            _records(diff_openapi(base, candidate)),
            [("/users", "get", "parameters.query.limit", "enum_narrowed", BREAKING)],
        )


class TestNestedSchemas(unittest.TestCase):
    def test_nested_response_property_removed_through_array_and_ref(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["components"]["schemas"]["User"]["properties"]["address"]["properties"].pop(
            "zip"
        )
        diff = diff_openapi(BASE, candidate)
        self.assertIn(
            (
                "/users", "get", "responses.200.application/json[].address.zip",
                "property_removed", BREAKING,
            ),
            _records(diff),
        )
        self.assertIn(
            (
                "/users", "post", "requestBody.application/json.address.zip",
                "property_removed", NON_BREAKING,
            ),
            _records(diff),
        )

    def test_nested_type_change(self) -> None:
        candidate = copy.deepcopy(BASE)
        city = candidate["paths"]["/users/{id}"]["get"]["responses"]["200"]["content"][
            "application/json"
        ]["schema"]["properties"]["address"]["properties"]["city"]
        city["type"] = "integer"
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                (
                    "/users/{id}", "get", "responses.200.application/json.address.city",
                    "type_changed", BREAKING,
                )
            ],
        )

    def test_nested_additive_response_field(self) -> None:
        candidate = copy.deepcopy(BASE)
        address = candidate["paths"]["/users/{id}"]["get"]["responses"]["200"]["content"][
            "application/json"
        ]["schema"]["properties"]["address"]
        address["properties"]["country"] = {"type": "string"}
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [
                (
                    "/users/{id}", "get", "responses.200.application/json.address.country",
                    "optional_property_added", NON_BREAKING,
                )
            ],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_recursive_schema_terminates(self) -> None:
        ref = {"$ref": "#/components/schemas/Node"}
        node = {"type": "object", "properties": {"child": ref}}
        base = {
            "paths": {"/tree": {"get": {"responses": {"200": _json(ref)}}}},
            "components": {"schemas": {"Node": node}},
        }
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        kinds = [c.kind for c in diff_openapi(base, candidate).changes]
        self.assertIn("optional_property_added", kinds)


class TestOrderingAndAdditions(unittest.TestCase):
    def test_sorted_deterministic_records(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]["delete"]
        candidate["paths"]["/health"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate["paths"]["/users"]["put"] = {"responses": {"200": {"description": "ok"}}}
        candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [
                ("/health", None, "", "path_added", NON_BREAKING),
                ("/users", "get", "parameters.header.tenant", "required_parameter_added", BREAKING),
                ("/users", "put", "", "method_added", NON_BREAKING),
                ("/users", "post", "responses.409", "response_added", NON_BREAKING),
                ("/users/{id}", "delete", "", "method_removed", BREAKING),
            ],
        )
        self.assertEqual(diff, diff_openapi(BASE, copy.deepcopy(candidate)))
        self.assertTrue(diff.has_breaking_changes)
        self.assertEqual(len(diff.breaking) + len(diff.non_breaking), len(diff.changes))

    def test_to_dict(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]
        payload = diff_openapi(BASE, candidate).to_dict()
        self.assertIs(payload["has_breaking_changes"], True)
        self.assertEqual(
            payload["changes"],
            [
                ChangeRecord(
                    "/users/{id}", None, "", "path_removed", BREAKING,
                    "path /users/{id} was removed",
                ).to_dict()
            ],
        )


if __name__ == "__main__":
    unittest.main()
