import copy
import unittest

from repo_ready.openapi_diff_d24e1_368 import (
    BREAKING,
    NON_BREAKING,
    OpenApiChange,
    diff_openapi,
)


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _json(schema):
    return {"content": {"application/json": {"schema": schema}}}


USER = {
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

BASE = _spec(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query"}],
                "responses": {"200": _json({"type": "array", "items": {"$ref": "#/components/schemas/User"}})},
            },
            "post": {
                "requestBody": _json({"$ref": "#/components/schemas/User"}),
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
    components={"schemas": {"User": USER}},
)


def _records(diff):
    return [(c.path, c.method, c.subject, c.kind, c.severity) for c in diff.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self) -> None:
        diff = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(diff.changes, ())
        self.assertFalse(diff.has_breaking_changes)

    def test_missing_paths(self) -> None:
        self.assertEqual(diff_openapi({}, {"paths": {}}).changes, ())


class TestEndpoints(unittest.TestCase):
    def test_removed_path_and_operation_are_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        del candidate["paths"]["/users/{id}"]["delete"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [
                ("/health", None, "", "endpoint_removed", BREAKING),
                ("/users/{id}", "delete", "", "operation_removed", BREAKING),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_added_path_and_operation_are_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/status"] = {"get": {}}
        candidate["paths"]["/health"]["head"] = {}
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [
                ("/health", "head", "", "operation_added", NON_BREAKING),
                ("/status", None, "", "endpoint_added", NON_BREAKING),
            ],
        )
        self.assertFalse(diff.has_breaking_changes)


class TestParameters(unittest.TestCase):
    def test_newly_required_parameters_are_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        get = candidate["paths"]["/users"]["get"]
        get["parameters"] = [
            {"name": "limit", "in": "query", "required": True},
            {"name": "X-Tenant", "in": "header", "required": True},
        ]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                ("/users", "get", "parameters.header.X-Tenant", "parameter_required", BREAKING),
                ("/users", "get", "parameters.query.limit", "parameter_required", BREAKING),
            ],
        )

    def test_optional_parameter_added_is_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "cursor", "in": "query"})
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [("/users", "get", "parameters.query.cursor", "parameter_added", NON_BREAKING)],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_parameter_enum_narrowed(self) -> None:
        base = copy.deepcopy(BASE)
        base["paths"]["/users"]["get"]["parameters"][0]["schema"] = {"enum": [10, 50, 100]}
        candidate = copy.deepcopy(base)
        candidate["paths"]["/users"]["get"]["parameters"][0]["schema"] = {"enum": [10, 50]}
        self.assertEqual(
            _records(diff_openapi(base, candidate)),
            [("/users", "get", "parameters.query.limit", "enum_narrowed", BREAKING)],
        )


class TestRequestSchema(unittest.TestCase):
    def test_additive_optional_field_is_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["components"]["schemas"]["User"]["properties"]["nickname"] = {"type": "string"}
        diff = diff_openapi(BASE, candidate)
        self.assertIn(
            ("/users", "post", "requestBody.application/json.nickname", "request_field_added", NON_BREAKING),
            _records(diff),
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_newly_required_fields_are_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        user = candidate["components"]["schemas"]["User"]
        user["required"] = ["name", "role", "email"]
        user["properties"]["email"] = {"type": "string"}
        records = _records(diff_openapi(BASE, candidate))
        self.assertIn(
            ("/users", "post", "requestBody.application/json.email", "request_field_required", BREAKING),
            records,
        )
        self.assertIn(
            ("/users", "post", "requestBody.application/json.role", "request_field_required", BREAKING),
            records,
        )

    def test_nested_field_required_and_enum_narrowed(self) -> None:
        candidate = copy.deepcopy(BASE)
        user = candidate["components"]["schemas"]["User"]
        user["properties"]["address"]["required"] = ["zip"]
        user["properties"]["role"]["enum"] = ["admin", "member"]
        post_records = [r for r in _records(diff_openapi(BASE, candidate)) if r[1] == "post"]
        self.assertEqual(
            post_records,
            [
                ("/users", "post", "requestBody.application/json.address.zip", "request_field_required", BREAKING),
                ("/users", "post", "requestBody.application/json.role", "enum_narrowed", BREAKING),
            ],
        )

    def test_request_body_becomes_required(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["post"]["requestBody"] = {
            "required": True,
            **_json({"$ref": "#/components/schemas/User"}),
        }
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("/users", "post", "requestBody", "request_body_required", BREAKING)],
        )


class TestResponses(unittest.TestCase):
    def test_removed_status_code_is_breaking_added_is_not(self) -> None:
        candidate = copy.deepcopy(BASE)
        responses = candidate["paths"]["/users"]["post"]["responses"]
        del responses["400"]
        responses["409"] = {}
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                ("/users", "post", "responses.400", "response_removed", BREAKING),
                ("/users", "post", "responses.409", "response_added", NON_BREAKING),
            ],
        )

    def test_nested_response_property_removed_through_array_items(self) -> None:
        base = copy.deepcopy(BASE)
        base["paths"]["/users"]["get"]["responses"]["200"] = _json(
            {"type": "array", "items": copy.deepcopy(USER)}
        )
        candidate = copy.deepcopy(base)
        items = candidate["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["items"]
        del items["properties"]["address"]["properties"]["zip"]
        items["properties"]["id"] = {"type": "string"}
        diff = diff_openapi(base, candidate)
        self.assertEqual(
            _records(diff),
            [
                ("/users", "get", "responses.200.application/json.[].address.zip",
                 "response_property_removed", BREAKING),
                ("/users", "get", "responses.200.application/json.[].id",
                 "response_property_added", NON_BREAKING),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)


class TestDeterminism(unittest.TestCase):
    def test_order_is_independent_of_key_order(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        del candidate["components"]["schemas"]["User"]["properties"]["name"]
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        reversed_candidate = dict(candidate)
        reversed_candidate["paths"] = dict(reversed(list(candidate["paths"].items())))
        first = diff_openapi(BASE, candidate)
        self.assertEqual(first, diff_openapi(BASE, reversed_candidate))
        self.assertTrue(all(isinstance(c, OpenApiChange) for c in first.changes))
        self.assertEqual(
            _records(first),
            [
                ("/health", None, "", "endpoint_removed", BREAKING),
                ("/users", "get", "parameters.query.limit", "parameter_required", BREAKING),
                ("/users", "get", "responses.200.application/json.[].name",
                 "response_property_removed", BREAKING),
                ("/users", "post", "responses.201.application/json.name",
                 "response_property_removed", BREAKING),
                ("/users/{id}", "get", "responses.200.application/json.name",
                 "response_property_removed", BREAKING),
            ],
        )

    def test_to_dict(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        self.assertEqual(
            diff_openapi(BASE, candidate).to_dict(),
            {
                "has_breaking_changes": True,
                "changes": [
                    {
                        "path": "/health",
                        "method": None,
                        "subject": "",
                        "kind": "endpoint_removed",
                        "severity": BREAKING,
                        "message": "path /health was removed",
                    }
                ],
            },
        )


class TestErrors(unittest.TestCase):
    def test_non_mapping_document(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], BASE)

    def test_unresolved_ref(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["components"]
        with self.assertRaises(ValueError):
            diff_openapi(BASE, candidate)

    def test_recursive_schema_terminates(self) -> None:
        node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        spec = _spec(
            {"/tree": {"get": {"responses": {"200": _json({"$ref": "#/components/schemas/Node"})}}}},
            components={"schemas": {"Node": node}},
        )
        self.assertEqual(diff_openapi(spec, copy.deepcopy(spec)).changes, ())


if __name__ == "__main__":
    unittest.main()
