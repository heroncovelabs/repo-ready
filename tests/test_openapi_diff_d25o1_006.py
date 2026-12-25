import copy
import unittest

from repo_ready.openapi_diff_d25o1_006 import (
    BREAKING,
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
                    "200": _json(
                        {
                            "type": "array",
                            "items": {"$ref": "#/components/schemas/User"},
                        }
                    )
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
                "responses": {"201": _json({"$ref": "#/components/schemas/User"})},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": {}, "404": {}}},
            "delete": {"responses": {"204": {}}},
        },
    },
    "components": {
        "schemas": {
            "User": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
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


def _candidate():
    return copy.deepcopy(BASE)


def _summary(diff):
    return [(c.path, c.method, c.location, c.kind, c.severity) for c in diff.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self) -> None:
        diff = diff_openapi(BASE, _candidate())
        self.assertEqual(diff.changes, ())
        self.assertFalse(diff.has_breaking_changes)

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi(BASE, ["not", "a", "spec"])


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(_summary(diff), [("/users/{id}", "", "", "path_removed", BREAKING)])
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_method(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]["delete"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff), [("/users/{id}", "delete", "", "operation_removed", BREAKING)]
        )

    def test_removed_status_code(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]["get"]["responses"]["404"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff), [("/users/{id}", "get", "response 404", "response_removed", BREAKING)]
        )

    def test_removed_response_property_via_shared_ref(self) -> None:
        candidate = _candidate()
        del candidate["components"]["schemas"]["User"]["properties"]["name"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff),
            [
                ("/users", "get", "response 200 application/json",
                 "response_property_removed", BREAKING),
                ("/users", "post", "response 201 application/json",
                 "response_property_removed", BREAKING),
            ],
        )
        self.assertIn("'[].name'", diff.changes[0].message)


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff),
            [("/users", "get", "parameter header:tenant", "required_parameter_added", BREAKING)],
        )

    def test_optional_parameter_became_required(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff),
            [("/users", "get", "parameter query:limit", "parameter_became_required", BREAKING)],
        )

    def test_new_optional_parameter_is_not_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff),
            [("/users", "get", "parameter query:q", "optional_parameter_added", NON_BREAKING)],
        )
        self.assertFalse(diff.has_breaking_changes)


class TestRequestSchemaFields(unittest.TestCase):
    def _body(self, candidate):
        return candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]

    def test_new_required_request_field(self) -> None:
        candidate = _candidate()
        body = self._body(candidate)
        body["properties"]["email"] = {"type": "string"}
        body["required"].append("email")
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff),
            [("/users", "post", "request application/json",
              "required_request_field_added", BREAKING)],
        )

    def test_existing_request_field_became_required(self) -> None:
        candidate = _candidate()
        self._body(candidate)["required"].append("role")
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            [c.kind for c in diff.changes], ["request_field_became_required"]
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_additive_optional_field_is_not_breaking(self) -> None:
        candidate = _candidate()
        self._body(candidate)["properties"]["nickname"] = {"type": "string"}
        candidate["components"]["schemas"]["User"]["properties"]["created"] = {"type": "string"}
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff),
            [
                ("/users", "get", "response 200 application/json",
                 "response_field_added", NON_BREAKING),
                ("/users", "post", "request application/json",
                 "request_field_added", NON_BREAKING),
                ("/users", "post", "response 201 application/json",
                 "response_field_added", NON_BREAKING),
            ],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_narrowed_enum_is_breaking_and_widened_is_not(self) -> None:
        candidate = _candidate()
        self._body(candidate)["properties"]["role"]["enum"] = ["admin", "member", "owner"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            [(c.kind, c.severity) for c in diff.changes],
            [("enum_narrowed", BREAKING), ("enum_widened", NON_BREAKING)],
        )
        self.assertIn("['guest']", diff.changes[0].message)
        self.assertIn("['owner']", diff.changes[1].message)

    def test_type_change_is_breaking(self) -> None:
        candidate = _candidate()
        self._body(candidate)["properties"]["name"] = {"type": "integer"}
        diff = diff_openapi(BASE, candidate)
        self.assertEqual([c.kind for c in diff.changes], ["type_changed"])
        self.assertTrue(diff.has_breaking_changes)


class TestNestedSchemaDiffs(unittest.TestCase):
    def test_nested_request_field_added_as_required(self) -> None:
        candidate = _candidate()
        address = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual([c.kind for c in diff.changes], ["required_request_field_added"])
        self.assertIn("'address.zip'", diff.changes[0].message)

    def test_nested_response_property_removed(self) -> None:
        candidate = _candidate()
        del candidate["components"]["schemas"]["User"]["properties"]["profile"]["properties"][
            "avatar"
        ]
        diff = diff_openapi(BASE, candidate)
        messages = [c.message for c in diff.changes]
        self.assertEqual(
            messages,
            [
                "response property '[].profile.avatar' was removed",
                "response property 'profile.avatar' was removed",
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_recursive_schema_terminates(self) -> None:
        base = copy.deepcopy(BASE)
        base["components"]["schemas"]["User"]["properties"]["manager"] = {
            "$ref": "#/components/schemas/User"
        }
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["User"]["properties"]["email"] = {"type": "string"}
        diff = diff_openapi(base, candidate)
        self.assertEqual(
            [c.kind for c in diff.changes], ["response_field_added", "response_field_added"]
        )


class TestAdditionsAndOrdering(unittest.TestCase):
    def test_added_path_method_and_status_are_not_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/health"] = {"get": {"responses": {"200": {}}}}
        candidate["paths"]["/users/{id}"]["patch"] = {"responses": {"200": {}}}
        candidate["paths"]["/users/{id}"]["get"]["responses"]["410"] = {}
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff),
            [
                ("/health", "", "", "path_added", NON_BREAKING),
                ("/users/{id}", "get", "response 410", "response_added", NON_BREAKING),
                ("/users/{id}", "patch", "", "operation_added", NON_BREAKING),
            ],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_result_is_sorted_and_deterministic(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]
        candidate["paths"]["/admin"] = {"get": {}}
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        first = diff_openapi(BASE, candidate)
        second = diff_openapi(copy.deepcopy(BASE), copy.deepcopy(candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertEqual(
            [c.path for c in first.changes], ["/admin", "/users", "/users/{id}"]
        )
        self.assertIsInstance(first.changes[0], ApiChange)
        self.assertEqual(first.changes[0].to_dict()["kind"], "path_added")
        self.assertTrue(first.has_breaking_changes)


if __name__ == "__main__":
    unittest.main()
