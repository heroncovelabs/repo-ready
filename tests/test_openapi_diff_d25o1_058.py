import copy
import unittest

from repo_ready.openapi_diff_d25o1_058 import (
    BREAKING,
    NON_BREAKING,
    ApiChange,
    OpenApiDiff,
    diff_openapi,
)


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _json(schema):
    return {"content": {"application/json": {"schema": schema}}}


USER = {
    "type": "object",
    "required": ["id"],
    "properties": {
        "id": {"type": "string"},
        "status": {"type": "string", "enum": ["active", "disabled"]},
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
                "responses": {
                    "200": _json({"type": "array", "items": {"$ref": "#/components/schemas/User"}})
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
                            "profile": {
                                "type": "object",
                                "properties": {"bio": {"type": "string"}},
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
    components={"schemas": {"User": USER}},
)


def _records(result):
    return [(c.severity, c.kind, c.path, c.method, c.location) for c in result.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self) -> None:
        result = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_documents_without_paths(self) -> None:
        self.assertEqual(diff_openapi({}, {"paths": {}}).changes, ())

    def test_rejects_non_mapping_document(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], BASE)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_records(result), [(BREAKING, "path_removed", "/health", "", "")])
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
            [(BREAKING, "response_removed", "/users", "post", "responses.400")],
        )

    def test_removed_response_property(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["components"]["schemas"]["User"]["properties"]["status"]
        result = diff_openapi(BASE, candidate)
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(
            _records(result),
            [
                (BREAKING, "property_removed", "/users", "get",
                 "responses.200.application/json.items.properties.status"),
                (BREAKING, "property_removed", "/users", "post",
                 "responses.201.application/json.properties.status"),
                (BREAKING, "property_removed", "/users/{id}", "get",
                 "responses.200.application/json.properties.status"),
            ],
        )


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/health"]["get"]["parameters"] = [
            {"name": "X-Token", "in": "header", "required": True}
        ]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [(BREAKING, "required_parameter_added", "/health", "get", "parameters.header.X-Token")],
        )

    def test_optional_parameter_becomes_required(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [(BREAKING, "parameter_became_required", "/users", "get", "parameters.query.limit")],
        )

    def test_new_optional_parameter_is_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(result),
            [(NON_BREAKING, "optional_parameter_added", "/users", "get", "parameters.query.offset")],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_path_level_parameter_applies_to_every_method(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users/{id}"]["parameters"].append(
            {"name": "tenant", "in": "query", "required": True}
        )
        self.assertEqual(
            [(c.method, c.kind) for c in diff_openapi(BASE, candidate).changes],
            [("delete", "required_parameter_added"), ("get", "required_parameter_added")],
        )

    def test_parameter_enum_narrowed(self) -> None:
        base = copy.deepcopy(BASE)
        base["paths"]["/users"]["get"]["parameters"][0]["schema"] = {
            "type": "integer", "enum": [10, 50, 100]
        }
        candidate = copy.deepcopy(base)
        candidate["paths"]["/users"]["get"]["parameters"][0]["schema"]["enum"] = [10, 50]
        self.assertEqual(
            _records(diff_openapi(base, candidate)),
            [(BREAKING, "enum_narrowed", "/users", "get", "parameters.query.limit.schema")],
        )


class TestRequestSchema(unittest.TestCase):
    def _body(self, document):
        return document["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]

    def test_additive_optional_field_is_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        self._body(candidate)["properties"]["nickname"] = {"type": "string"}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(result),
            [(NON_BREAKING, "property_added", "/users", "post",
              "requestBody.application/json.properties.nickname")],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_new_required_field(self) -> None:
        candidate = copy.deepcopy(BASE)
        body = self._body(candidate)
        body["properties"]["email"] = {"type": "string"}
        body["required"].append("email")
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [(BREAKING, "required_property_added", "/users", "post",
              "requestBody.application/json.properties.email")],
        )

    def test_existing_field_becomes_required(self) -> None:
        candidate = copy.deepcopy(BASE)
        self._body(candidate)["required"].append("role")
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [(BREAKING, "property_became_required", "/users", "post",
              "requestBody.application/json.properties.role")],
        )

    def test_enum_narrowed_and_widened(self) -> None:
        candidate = copy.deepcopy(BASE)
        self._body(candidate)["properties"]["role"]["enum"] = ["admin", "member", "owner"]
        changes = diff_openapi(BASE, candidate).changes
        self.assertEqual(
            [(c.severity, c.kind, c.message) for c in changes],
            [
                (BREAKING, "enum_narrowed", "enum values removed: ['guest']"),
                (NON_BREAKING, "enum_widened", "enum values added: ['owner']"),
            ],
        )

    def test_type_change_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        self._body(candidate)["properties"]["name"] = {"type": "integer"}
        self.assertEqual(
            [(c.severity, c.kind) for c in diff_openapi(BASE, candidate).changes],
            [(BREAKING, "type_changed")],
        )


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_field_becomes_required(self) -> None:
        candidate = copy.deepcopy(BASE)
        profile = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]["properties"]["profile"]
        profile["properties"]["avatar"] = {"type": "string"}
        profile["properties"]["age"] = {"type": "integer"}
        profile["required"] = ["age"]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                (BREAKING, "required_property_added", "/users", "post",
                 "requestBody.application/json.properties.profile.properties.age"),
                (NON_BREAKING, "property_added", "/users", "post",
                 "requestBody.application/json.properties.profile.properties.avatar"),
            ],
        )

    def test_nested_response_property_removed_through_ref_and_items(self) -> None:
        candidate = copy.deepcopy(BASE)
        address = candidate["components"]["schemas"]["User"]["properties"]["address"]
        del address["properties"]["zip"]
        address["properties"]["country"] = {"type": "string"}
        changes = [
            (c.severity, c.kind, c.location)
            for c in diff_openapi(BASE, candidate).changes
            if c.path == "/users" and c.method == "get"
        ]
        prefix = "responses.200.application/json.items.properties.address.properties"
        self.assertEqual(
            changes,
            [
                (NON_BREAKING, "property_added", f"{prefix}.country"),
                (BREAKING, "property_removed", f"{prefix}.zip"),
            ],
        )

    def test_recursive_ref_terminates(self) -> None:
        node = {
            "type": "object",
            "properties": {"child": {"$ref": "#/components/schemas/Node"}},
        }
        base = _spec(
            {"/tree": {"get": {"responses": {"200": _json({"$ref": "#/components/schemas/Node"})}}}},
            components={"schemas": {"Node": node}},
        )
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        self.assertEqual(
            [c.location for c in diff_openapi(base, candidate).changes],
            ["responses.200.application/json.properties.label"],
        )


class TestAdditionsAndOrdering(unittest.TestCase):
    def test_additions_are_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/status"] = {"get": {}}
        candidate["paths"]["/health"]["head"] = {}
        candidate["paths"]["/health"]["get"]["responses"]["503"] = {}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(result),
            [
                (NON_BREAKING, "response_added", "/health", "get", "responses.503"),
                (NON_BREAKING, "operation_added", "/health", "head", ""),
                (NON_BREAKING, "path_added", "/status", "", ""),
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_result_is_sorted_and_deterministic(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        del candidate["paths"]["/users/{id}"]["delete"]
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        first = diff_openapi(BASE, candidate)
        reordered_base = {**BASE, "paths": dict(reversed(list(BASE["paths"].items())))}
        second = diff_openapi(reordered_base, candidate)
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertIsInstance(first, OpenApiDiff)
        self.assertTrue(all(isinstance(c, ApiChange) for c in first.changes))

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
                        "method": "",
                        "location": "",
                        "kind": "path_removed",
                        "severity": BREAKING,
                        "message": "path /health was removed",
                    }
                ],
            },
        )


if __name__ == "__main__":
    unittest.main()
