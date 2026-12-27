import copy
import unittest

from repo_ready.openapi_diff_d27o10c_012 import (
    BREAKING,
    CHANGE_SEVERITY,
    NON_BREAKING,
    compare_openapi,
)


def _json(schema):
    return {"content": {"application/json": {"schema": schema}}}


BASE = {
    "openapi": "3.0.3",
    "info": {"title": "t", "version": "1"},
    "paths": {
        "/users": {
            "get": {
                "parameters": [
                    {"name": "limit", "in": "query", "schema": {"type": "integer"}},
                    {
                        "name": "sort",
                        "in": "query",
                        "schema": {"type": "string", "enum": ["asc", "desc"]},
                    },
                ],
                "responses": {
                    "200": _json(
                        {"type": "array", "items": {"$ref": "#/components/schemas/User"}}
                    ),
                },
            },
            "post": {
                "requestBody": _json(
                    {
                        "type": "object",
                        "required": ["name"],
                        "properties": {
                            "name": {"type": "string"},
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
    },
    "components": {
        "schemas": {
            "User": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "name": {"type": "string"},
                    "role": {"type": "string", "enum": ["admin", "member"]},
                    "manager": {"$ref": "#/components/schemas/User"},
                },
            }
        }
    },
}


def _records(diff):
    return [(c.path, c.method, c.location, c.kind, c.severity) for c in diff.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self) -> None:
        diff = compare_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(diff.changes, ())
        self.assertFalse(diff.has_breaking_changes)

    def test_empty_documents(self) -> None:
        self.assertEqual(compare_openapi({}, {}).changes, ())


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(_records(diff), [("/users/{id}", "", "", "path_removed", BREAKING)])
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_method(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]["delete"]
        self.assertEqual(
            _records(compare_openapi(BASE, candidate)),
            [("/users/{id}", "delete", "", "method_removed", BREAKING)],
        )

    def test_removed_response_status(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        self.assertEqual(
            _records(compare_openapi(BASE, candidate)),
            [("/users", "post", "responses.400", "response_status_removed", BREAKING)],
        )

    def test_removed_response_property_through_ref(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["components"]["schemas"]["User"]["properties"]["name"]
        diff = compare_openapi(BASE, candidate)
        self.assertIn(
            ("/users", "get", "responses.200[].name", "response_property_removed", BREAKING),
            _records(diff),
        )
        self.assertIn(
            ("/users/{id}", "get", "responses.200.name", "response_property_removed", BREAKING),
            _records(diff),
        )
        self.assertTrue(diff.has_breaking_changes)


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [("/users", "get", "header.tenant", "required_parameter_added", BREAKING)],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_optional_parameter_became_required(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        self.assertEqual(
            _records(compare_openapi(BASE, candidate)),
            [("/users", "get", "query.limit", "parameter_became_required", BREAKING)],
        )

    def test_new_optional_parameter_is_not_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [("/users", "get", "query.q", "optional_parameter_added", NON_BREAKING)],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_narrowed_parameter_enum(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][1]["schema"]["enum"] = ["asc"]
        self.assertEqual(
            _records(compare_openapi(BASE, candidate)),
            [("/users", "get", "query.sort", "enum_narrowed", BREAKING)],
        )


class TestRequestFields(unittest.TestCase):
    def _body(self, document):
        return document["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]

    def test_additive_optional_field_is_not_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        self._body(candidate)["properties"]["nickname"] = {"type": "string"}
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [("/users", "post", "requestBody.nickname", "request_field_optional_added", NON_BREAKING)],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_new_required_field(self) -> None:
        candidate = copy.deepcopy(BASE)
        body = self._body(candidate)
        body["properties"]["email"] = {"type": "string"}
        body["required"].append("email")
        self.assertEqual(
            _records(compare_openapi(BASE, candidate)),
            [("/users", "post", "requestBody.email", "request_field_required_added", BREAKING)],
        )

    def test_existing_field_became_required(self) -> None:
        candidate = copy.deepcopy(BASE)
        self._body(candidate)["properties"]["address"]["required"] = ["zip"]
        self.assertEqual(
            _records(compare_openapi(BASE, candidate)),
            [("/users", "post", "requestBody.address.zip", "request_field_became_required", BREAKING)],
        )

    def test_type_change(self) -> None:
        candidate = copy.deepcopy(BASE)
        self._body(candidate)["properties"]["address"]["properties"]["zip"]["type"] = "integer"
        self.assertEqual(
            _records(compare_openapi(BASE, candidate)),
            [("/users", "post", "requestBody.address.zip", "type_changed", BREAKING)],
        )


class TestNestedSchemaDiffs(unittest.TestCase):
    def test_nested_request_and_response_changes(self) -> None:
        candidate = copy.deepcopy(BASE)
        address = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["address"]
        address["properties"]["country"] = {"type": "string"}
        address["properties"]["geo"] = {
            "type": "object",
            "required": ["lat"],
            "properties": {"lat": {"type": "number"}},
        }
        address["required"] = ["geo"]
        del address["properties"]["city"]
        user = candidate["components"]["schemas"]["User"]
        user["properties"]["role"]["enum"] = ["admin", "member", "guest"]
        user["properties"]["created"] = {"type": "string"}

        self.assertEqual(
            _records(compare_openapi(BASE, candidate)),
            [
                ("/users", "get", "responses.200[].created", "response_property_added", NON_BREAKING),
                ("/users", "get", "responses.200[].role", "enum_widened", NON_BREAKING),
                ("/users", "post", "requestBody.address.city", "request_field_removed", NON_BREAKING),
                ("/users", "post", "requestBody.address.country", "request_field_optional_added", NON_BREAKING),
                ("/users", "post", "requestBody.address.geo", "request_field_required_added", BREAKING),
                ("/users", "post", "responses.201.created", "response_property_added", NON_BREAKING),
                ("/users", "post", "responses.201.role", "enum_widened", NON_BREAKING),
                ("/users/{id}", "get", "responses.200.created", "response_property_added", NON_BREAKING),
                ("/users/{id}", "get", "responses.200.role", "enum_widened", NON_BREAKING),
            ],
        )

    def test_narrowed_nested_enum_in_response(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["components"]["schemas"]["User"]["properties"]["role"]["enum"] = ["admin"]
        diff = compare_openapi(BASE, candidate)
        self.assertIn(
            ("/users/{id}", "get", "responses.200.role", "enum_narrowed", BREAKING), _records(diff)
        )
        self.assertTrue(diff.has_breaking_changes)


class TestAdditionsAndDeterminism(unittest.TestCase):
    def test_additions_are_not_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/health"] = {"get": {}}
        candidate["paths"]["/users/{id}"]["patch"] = {}
        candidate["paths"]["/users/{id}"]["delete"]["responses"]["404"] = {}
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [
                ("/health", "", "", "path_added", NON_BREAKING),
                ("/users/{id}", "delete", "responses.404", "response_status_added", NON_BREAKING),
                ("/users/{id}", "patch", "", "method_added", NON_BREAKING),
            ],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_order_independent_of_insertion(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]["post"]
        candidate["paths"]["/a"] = {}
        reordered = dict(reversed(list(candidate["paths"].items())))
        shuffled = {**candidate, "paths": reordered}
        self.assertEqual(compare_openapi(BASE, candidate), compare_openapi(BASE, shuffled))
        self.assertEqual([c.path for c in compare_openapi(BASE, candidate).changes], ["/a", "/users"])

    def test_every_kind_has_a_severity(self) -> None:
        self.assertEqual(set(CHANGE_SEVERITY.values()), {BREAKING, NON_BREAKING})

    def test_non_local_ref_rejected(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users/{id}"]["get"]["responses"]["200"] = _json(
            {"$ref": "other.yaml#/User"}
        )
        with self.assertRaises(ValueError):
            compare_openapi(BASE, candidate)


if __name__ == "__main__":
    unittest.main()
