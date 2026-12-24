import copy
import unittest

from repo_ready.openapi_diff_d24a6_083 import (
    BREAKING,
    NON_BREAKING,
    Change,
    DiffResult,
    diff_openapi,
)


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _json(schema):
    return {"content": {"application/json": {"schema": schema}}}


BASE = _spec(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                "responses": {
                    "200": _json(
                        {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "required": ["id"],
                                "properties": {
                                    "id": {"type": "string"},
                                    "name": {"type": "string"},
                                },
                            },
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
    components={
        "schemas": {
            "User": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "email": {"type": "string"},
                    "status": {"type": "string", "enum": ["active", "disabled"]},
                },
            }
        }
    },
)


def _records(result):
    return [(c.path, c.method, c.location, c.kind, c.severity) for c in result.changes]


def _candidate():
    return copy.deepcopy(BASE)


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self) -> None:
        result = diff_openapi(BASE, _candidate())
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_documents_without_paths(self) -> None:
        self.assertEqual(diff_openapi({}, {"paths": {}}).changes, ())

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi("{}", {})


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/health"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_records(result), [("/health", "", "", "path_removed", BREAKING)])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]["delete"]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("/users/{id}", "delete", "", "operation_removed", BREAKING)],
        )

    def test_removed_response_status(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("/users", "post", "response[400]", "response_removed", BREAKING)],
        )

    def test_removed_response_property_through_ref(self) -> None:
        candidate = _candidate()
        del candidate["components"]["schemas"]["User"]["properties"]["email"]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                ("/users", "post", "response[201][application/json].email",
                 "response_property_removed", BREAKING),
                ("/users/{id}", "get", "response[200][application/json].email",
                 "response_property_removed", BREAKING),
            ],
        )

    def test_removed_optional_request_field_is_not_breaking(self) -> None:
        candidate = _candidate()
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]
        del schema["properties"]["role"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(result),
            [("/users", "post", "request[application/json].role",
              "request_property_removed", NON_BREAKING)],
        )
        self.assertFalse(result.has_breaking_changes)


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("/users", "get", "parameter[header:tenant]", "required_parameter_added", BREAKING)],
        )

    def test_optional_parameter_became_required(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("/users", "get", "parameter[query:limit]", "parameter_became_required", BREAKING)],
        )

    def test_new_optional_parameter_is_not_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(result),
            [("/users", "get", "parameter[query:q]", "parameter_added", NON_BREAKING)],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_path_level_parameter_is_inherited(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users/{id}"]["parameters"].append(
            {"$ref": "#/components/parameters/Version"}
        )
        candidate["components"]["parameters"] = {
            "Version": {"name": "version", "in": "query", "required": True}
        }
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                ("/users/{id}", "delete", "parameter[query:version]",
                 "required_parameter_added", BREAKING),
                ("/users/{id}", "get", "parameter[query:version]",
                 "required_parameter_added", BREAKING),
            ],
        )

    def test_parameter_type_change(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"][0]["schema"]["type"] = "string"
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("/users", "get", "parameter[query:limit]", "type_changed", BREAKING)],
        )


class TestRequestFields(unittest.TestCase):
    def _request_schema(self, document):
        return document["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]

    def test_additive_optional_field_is_not_breaking(self) -> None:
        candidate = _candidate()
        self._request_schema(candidate)["properties"]["nickname"] = {"type": "string"}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(result),
            [("/users", "post", "request[application/json].nickname",
              "request_property_added", NON_BREAKING)],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_new_required_field(self) -> None:
        candidate = _candidate()
        schema = self._request_schema(candidate)
        schema["properties"]["email"] = {"type": "string"}
        schema["required"].append("email")
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("/users", "post", "request[application/json].email",
              "required_request_property_added", BREAKING)],
        )

    def test_existing_field_became_required(self) -> None:
        candidate = _candidate()
        self._request_schema(candidate)["required"].append("role")
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("/users", "post", "request[application/json].role",
              "request_property_became_required", BREAKING)],
        )

    def test_narrowed_request_enum(self) -> None:
        candidate = _candidate()
        self._request_schema(candidate)["properties"]["role"]["enum"] = ["admin", "member"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(result),
            [("/users", "post", "request[application/json].role", "enum_narrowed", BREAKING)],
        )
        self.assertIn("'guest'", result.changes[0].message)

    def test_widened_request_enum_is_not_breaking(self) -> None:
        candidate = _candidate()
        self._request_schema(candidate)["properties"]["role"]["enum"].append("owner")
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("/users", "post", "request[application/json].role", "enum_widened", NON_BREAKING)],
        )

    def test_request_body_became_required(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["post"]["requestBody"]["required"] = True
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("/users", "post", "request", "request_body_became_required", BREAKING)],
        )


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_field_became_required(self) -> None:
        candidate = _candidate()
        address = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]["properties"]["address"]
        address["required"] = ["zip"]
        address["properties"]["country"] = {"type": "string"}
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                ("/users", "post", "request[application/json].address.country",
                 "request_property_added", NON_BREAKING),
                ("/users", "post", "request[application/json].address.zip",
                 "request_property_became_required", BREAKING),
            ],
        )

    def test_array_item_property_removed_and_added(self) -> None:
        candidate = _candidate()
        item = candidate["paths"]["/users"]["get"]["responses"]["200"]["content"][
            "application/json"]["schema"]["items"]
        del item["properties"]["name"]
        item["properties"]["avatar"] = {"type": "string"}
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                ("/users", "get", "response[200][application/json][].avatar",
                 "response_property_added", NON_BREAKING),
                ("/users", "get", "response[200][application/json][].name",
                 "response_property_removed", BREAKING),
            ],
        )

    def test_widened_response_enum_through_ref(self) -> None:
        candidate = _candidate()
        candidate["components"]["schemas"]["User"]["properties"]["status"]["enum"].append(
            "banned"
        )
        self.assertEqual(
            [r[3:] for r in _records(diff_openapi(BASE, candidate))],
            [("enum_widened", BREAKING), ("enum_widened", BREAKING)],
        )

    def test_recursive_schema_terminates(self) -> None:
        children = {"type": "array", "items": {"$ref": "#/components/schemas/Node"}}
        node = {"type": "object", "properties": {"children": children}}
        base = _spec(
            {"/tree": {"get": {"responses": {"200": _json({"$ref": "#/components/schemas/Node"})}}}},
            components={"schemas": {"Node": node}},
        )
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        self.assertEqual(
            _records(diff_openapi(base, candidate)),
            [("/tree", "get", "response[200][application/json].label",
              "response_property_added", NON_BREAKING)],
        )


class TestResultShape(unittest.TestCase):
    def test_changes_are_sorted_and_deterministic(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/health"]
        candidate["paths"]["/admin"] = {"get": {}}
        candidate["paths"]["/users"]["patch"] = {}
        candidate["paths"]["/users"]["get"]["responses"]["404"] = {}
        first = diff_openapi(BASE, candidate)
        second = diff_openapi(copy.deepcopy(BASE), copy.deepcopy(candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertEqual(
            _records(first),
            [
                ("/admin", "", "", "path_added", NON_BREAKING),
                ("/health", "", "", "path_removed", BREAKING),
                ("/users", "get", "response[404]", "response_added", NON_BREAKING),
                ("/users", "patch", "", "operation_added", NON_BREAKING),
            ],
        )
        self.assertEqual(first.breaking_changes, (first.changes[1],))

    def test_to_dict(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/health"]
        payload = diff_openapi(BASE, candidate).to_dict()
        self.assertIs(payload["has_breaking_changes"], True)
        self.assertEqual(payload["changes"][0]["kind"], "path_removed")
        self.assertIsInstance(DiffResult(()).has_breaking_changes, bool)
        self.assertIsInstance(Change("/", "", "", "k", BREAKING, "m").to_dict(), dict)


if __name__ == "__main__":
    unittest.main()
