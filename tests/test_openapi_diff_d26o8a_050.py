import copy
import unittest

from repo_ready.openapi_diff_d26o8a_050 import (
    BREAKING,
    CHANGE_SEVERITY,
    NON_BREAKING,
    OpenApiChange,
    diff_openapi,
)

JSON = "application/json"


def _body(schema):
    return {"content": {JSON: {"schema": schema}}}


BASE = {
    "openapi": "3.0.3",
    "info": {"title": "t", "version": "1"},
    "paths": {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                "responses": {
                    "200": _body({"type": "array", "items": {"$ref": "#/components/schemas/User"}}),
                },
            },
            "post": {
                "requestBody": _body(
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
                "responses": {"201": _body({"$ref": "#/components/schemas/User"}), "400": {}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": _body({"$ref": "#/components/schemas/User"})}},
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


def _candidate():
    return copy.deepcopy(BASE)


def _records(diff):
    return [(c.path, c.method, c.location, c.kind) for c in diff.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self) -> None:
        diff = diff_openapi(BASE, _candidate())
        self.assertEqual(diff.changes, ())
        self.assertFalse(diff.has_breaking_changes)

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi(BASE, "not a spec")


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_reports_each_endpoint(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [
                ("/users/{id}", "delete", "", "endpoint_removed"),
                ("/users/{id}", "get", "", "endpoint_removed"),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_method(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]["delete"]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("/users/{id}", "delete", "", "endpoint_removed")],
        )

    def test_removed_response_status(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(_records(diff), [("/users", "post", "responses[400]", "response_status_removed")])
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_response_property_through_ref(self) -> None:
        candidate = _candidate()
        del candidate["components"]["schemas"]["User"]["properties"]["id"]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                ("/users", "get", "responses[200][application/json][].id", "response_property_removed"),
                ("/users", "post", "responses[201][application/json].id", "response_property_removed"),
                ("/users/{id}", "get", "responses[200][application/json].id", "response_property_removed"),
            ],
        )


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff), [("/users", "get", "parameters[header:tenant]", "parameter_required_added")]
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_optional_parameter_becomes_required(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("/users", "get", "parameters[query:limit]", "parameter_required_added")],
        )

    def test_new_optional_parameter_is_not_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(_records(diff), [("/users", "get", "parameters[query:q]", "parameter_added")])
        self.assertFalse(diff.has_breaking_changes)


class TestRequestSchema(unittest.TestCase):
    def _post_schema(self, candidate):
        return candidate["paths"]["/users"]["post"]["requestBody"]["content"][JSON]["schema"]

    def test_additive_optional_field_is_not_breaking(self) -> None:
        candidate = _candidate()
        self._post_schema(candidate)["properties"]["nickname"] = {"type": "string"}
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [("/users", "post", "requestBody[application/json].nickname", "request_field_added")],
        )
        self.assertFalse(diff.has_breaking_changes)
        self.assertEqual(diff.changes[0].severity, NON_BREAKING)

    def test_new_required_field(self) -> None:
        candidate = _candidate()
        schema = self._post_schema(candidate)
        schema["properties"]["email"] = {"type": "string"}
        schema["required"].append("email")
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [("/users", "post", "requestBody[application/json].email", "request_field_required_added")],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_existing_field_becomes_required(self) -> None:
        candidate = _candidate()
        self._post_schema(candidate)["required"].append("role")
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("/users", "post", "requestBody[application/json].role", "request_field_required_added")],
        )

    def test_narrowed_enum_is_breaking(self) -> None:
        candidate = _candidate()
        self._post_schema(candidate)["properties"]["role"]["enum"] = ["admin", "member"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [("/users", "post", "requestBody[application/json].role", "request_enum_narrowed")],
        )
        self.assertIn("'guest'", diff.changes[0].message)
        self.assertTrue(diff.has_breaking_changes)

    def test_widened_request_enum_is_not_breaking(self) -> None:
        candidate = _candidate()
        self._post_schema(candidate)["properties"]["role"]["enum"].append("owner")
        diff = diff_openapi(BASE, candidate)
        self.assertEqual([c.kind for c in diff.changes], ["request_enum_widened"])
        self.assertFalse(diff.has_breaking_changes)

    def test_enum_added_to_parameter_is_narrowing(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"][0]["schema"]["enum"] = [10, 50]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("/users", "get", "parameters[query:limit]", "request_enum_narrowed")],
        )


class TestNestedSchemas(unittest.TestCase):
    def test_nested_required_request_field(self) -> None:
        candidate = _candidate()
        address = candidate["paths"]["/users"]["post"]["requestBody"]["content"][JSON]["schema"][
            "properties"
        ]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        address["properties"]["city"]["type"] = "integer"
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                ("/users", "post", "requestBody[application/json].address.city", "type_changed"),
                ("/users", "post", "requestBody[application/json].address.zip", "request_field_required_added"),
            ],
        )

    def test_nested_response_property_removed_and_added(self) -> None:
        candidate = _candidate()
        profile = candidate["components"]["schemas"]["User"]["properties"]["profile"]
        del profile["properties"]["bio"]
        profile["properties"]["avatar"] = {"type": "string"}
        diff = diff_openapi(BASE, candidate)
        get_item = [r for r in _records(diff) if r[:2] == ("/users/{id}", "get")]
        self.assertEqual(
            get_item,
            [
                ("/users/{id}", "get", "responses[200][application/json].profile.avatar", "response_property_added"),
                ("/users/{id}", "get", "responses[200][application/json].profile.bio", "response_property_removed"),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_recursive_schema_terminates(self) -> None:
        ref = {"$ref": "#/components/schemas/Node"}

        def spec(extra):
            children = {"type": "array", "items": ref}
            node = {"type": "object", "properties": {"children": children, **extra}}
            return {
                "paths": {"/tree": {"get": {"responses": {"200": _body(ref)}}}},
                "components": {"schemas": {"Node": node}},
            }

        diff = diff_openapi(spec({"label": {"type": "string"}}), spec({}))
        self.assertEqual(
            [(c.location, c.kind) for c in diff.changes],
            [("responses[200][application/json].label", "response_property_removed")],
        )


class TestVerdictAndOrdering(unittest.TestCase):
    def test_additions_only_pass_the_gate(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/health"] = {"get": {"responses": {"200": {}}}}
        candidate["paths"]["/users"]["post"]["responses"]["409"] = {}
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [
                ("/health", "get", "", "endpoint_added"),
                ("/users", "post", "responses[409]", "response_status_added"),
            ],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_changes_are_sorted_and_deterministic(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        candidate["paths"]["/a"] = {"get": {}}
        first = diff_openapi(BASE, candidate)
        reordered = dict(reversed(list(candidate["paths"].items())))
        second = diff_openapi(BASE, {**candidate, "paths": reordered})
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertTrue(all(isinstance(c, OpenApiChange) for c in first.changes))
        self.assertEqual(first.changes[0].path, "/a")

    def test_every_kind_has_a_severity(self) -> None:
        self.assertTrue(set(CHANGE_SEVERITY.values()) <= {BREAKING, NON_BREAKING})


if __name__ == "__main__":
    unittest.main()
