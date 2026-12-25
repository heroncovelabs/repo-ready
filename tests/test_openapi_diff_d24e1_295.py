import copy
import unittest

from repo_ready.openapi_diff_d24e1_295 import (
    BREAKING,
    NON_BREAKING,
    OpenApiChange,
    diff_openapi,
)


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _json(schema):
    return {"content": {"application/json": {"schema": schema}}}


ADDRESS = {
    "type": "object",
    "required": ["city"],
    "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
}

USER = {
    "type": "object",
    "required": ["name"],
    "properties": {
        "id": {"type": "integer"},
        "name": {"type": "string"},
        "role": {"type": "string", "enum": ["admin", "member", "guest"]},
        "address": {"$ref": "#/components/schemas/Address"},
        "tags": {"type": "array", "items": {"type": "string"}},
    },
}

BASE = _spec(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query"}],
                "responses": {
                    "200": _json({"type": "array", "items": {"$ref": "#/components/schemas/User"}}),
                },
            },
            "post": {
                "requestBody": {"required": True, **_json({"$ref": "#/components/schemas/User"})},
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
    components={"schemas": {"User": USER, "Address": ADDRESS}},
)


def _candidate():
    return copy.deepcopy(BASE)


def _summary(result):
    return [
        (c.severity, c.kind, c.path, c.method, c.location, c.field) for c in result.changes
    ]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self) -> None:
        result = diff_openapi(BASE, _candidate())
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_documents_without_paths(self) -> None:
        self.assertEqual(diff_openapi({}, {"paths": {}}).changes, ())

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], BASE)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/health"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result), [(BREAKING, "path_removed", "/health", None, None, None)]
        )
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]["delete"]
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [(BREAKING, "method_removed", "/users/{id}", "delete", None, None)],
        )

    def test_removed_response_status(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [(BREAKING, "response_removed", "/users", "post", "response 400", None)],
        )

    def test_removed_response_property(self) -> None:
        candidate = _candidate()
        del candidate["components"]["schemas"]["User"]["properties"]["id"]
        changes = _summary(diff_openapi(BASE, candidate))
        self.assertIn(
            (BREAKING, "property_removed", "/users/{id}", "get", "response 200 application/json", "id"),
            changes,
        )
        # Removing a property the client sends is harmless.
        self.assertIn(
            (NON_BREAKING, "property_removed", "/users", "post", "request application/json", "id"),
            changes,
        )


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result),
            [(BREAKING, "required_parameter_added", "/users", "get", "header parameter", "tenant")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_optional_parameter_became_required(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [(BREAKING, "parameter_became_required", "/users", "get", "query parameter", "limit")],
        )

    def test_new_optional_parameter(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result),
            [(NON_BREAKING, "parameter_added", "/users", "get", "query parameter", "q")],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_new_required_request_field(self) -> None:
        candidate = _candidate()
        user = candidate["components"]["schemas"]["User"]
        user["properties"]["email"] = {"type": "string"}
        user["required"].append("email")
        changes = _summary(diff_openapi(BASE, candidate))
        self.assertIn(
            (BREAKING, "required_property_added", "/users", "post", "request application/json", "email"),
            changes,
        )
        self.assertIn(
            (NON_BREAKING, "property_added", "/users/{id}", "get", "response 200 application/json", "email"),
            changes,
        )

    def test_request_body_became_required(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users/{id}"]["delete"]["requestBody"] = {
            "required": True,
            **_json({"type": "object"}),
        }
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [(BREAKING, "request_body_became_required", "/users/{id}", "delete", "request", None)],
        )


class TestAdditiveChanges(unittest.TestCase):
    def test_additive_optional_field_is_not_breaking(self) -> None:
        candidate = _candidate()
        candidate["components"]["schemas"]["User"]["properties"]["nickname"] = {"type": "string"}
        result = diff_openapi(BASE, candidate)
        self.assertFalse(result.has_breaking_changes)
        self.assertEqual(
            _summary(result),
            [
                (NON_BREAKING, "property_added", "/users", "get", "response 200 application/json", "[].nickname"),
                (NON_BREAKING, "property_added", "/users", "post", "request application/json", "nickname"),
                (NON_BREAKING, "property_added", "/users", "post", "response 201 application/json", "nickname"),
                (NON_BREAKING, "property_added", "/users/{id}", "get", "response 200 application/json", "nickname"),
            ],
        )

    def test_added_path_method_and_status(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/teams"] = {"get": {"responses": {"200": {}}}}
        candidate["paths"]["/health"]["head"] = {"responses": {"200": {}}}
        candidate["paths"]["/health"]["get"]["responses"]["503"] = {}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result),
            [
                (NON_BREAKING, "response_added", "/health", "get", "response 503", None),
                (NON_BREAKING, "method_added", "/health", "head", None, None),
                (NON_BREAKING, "path_added", "/teams", None, None, None),
            ],
        )
        self.assertFalse(result.has_breaking_changes)


class TestNestedSchemas(unittest.TestCase):
    def test_nested_property_became_required(self) -> None:
        candidate = _candidate()
        candidate["components"]["schemas"]["Address"]["required"].append("zip")
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [(BREAKING, "property_became_required", "/users", "post", "request application/json", "address.zip")],
        )

    def test_nested_response_property_removed_through_array_items(self) -> None:
        candidate = _candidate()
        del candidate["components"]["schemas"]["Address"]["properties"]["zip"]
        changes = _summary(diff_openapi(BASE, candidate))
        self.assertIn(
            (BREAKING, "property_removed", "/users", "get", "response 200 application/json", "[].address.zip"),
            changes,
        )

    def test_nested_type_change(self) -> None:
        candidate = _candidate()
        candidate["components"]["schemas"]["User"]["properties"]["tags"]["items"] = {"type": "integer"}
        result = diff_openapi(BASE, candidate)
        self.assertEqual({c.kind for c in result.changes}, {"type_changed"})
        self.assertEqual({c.field for c in result.changes}, {"tags[]", "[].tags[]"})
        self.assertTrue(result.has_breaking_changes)

    def test_recursive_schema_terminates(self) -> None:
        node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        base = _spec(
            {"/tree": {"get": {"responses": {"200": _json({"$ref": "#/components/schemas/Node"})}}}},
            components={"schemas": {"Node": node}},
        )
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        self.assertEqual(
            _summary(diff_openapi(base, candidate)),
            [(NON_BREAKING, "property_added", "/tree", "get", "response 200 application/json", "label")],
        )


class TestEnums(unittest.TestCase):
    def test_narrowed_enum_breaks_requests(self) -> None:
        candidate = _candidate()
        candidate["components"]["schemas"]["User"]["properties"]["role"]["enum"] = ["admin", "member"]
        result = diff_openapi(BASE, candidate)
        self.assertIn(
            (BREAKING, "enum_narrowed", "/users", "post", "request application/json", "role"),
            _summary(result),
        )
        responses = [c for c in result.changes if c.location.startswith("response")]
        self.assertTrue(responses)
        self.assertTrue(all(c.severity == NON_BREAKING for c in responses))

    def test_widened_enum_breaks_responses(self) -> None:
        candidate = _candidate()
        candidate["components"]["schemas"]["User"]["properties"]["role"]["enum"].append("owner")
        result = diff_openapi(BASE, candidate)
        self.assertIn(
            (BREAKING, "enum_widened", "/users/{id}", "get", "response 200 application/json", "role"),
            _summary(result),
        )
        self.assertIn(
            (NON_BREAKING, "enum_widened", "/users", "post", "request application/json", "role"),
            _summary(result),
        )

    def test_narrowed_parameter_enum(self) -> None:
        base = _spec({"/items": {"get": {"parameters": [
            {"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc", "desc"]}}
        ]}}})
        candidate = copy.deepcopy(base)
        candidate["paths"]["/items"]["get"]["parameters"][0]["schema"]["enum"] = ["asc"]
        self.assertEqual(
            _summary(diff_openapi(base, candidate)),
            [(BREAKING, "enum_narrowed", "/items", "get", "query parameter", "sort")],
        )


class TestOutput(unittest.TestCase):
    def _mixed_candidate(self):
        candidate = _candidate()
        del candidate["paths"]["/health"]
        candidate["paths"]["/teams"] = {"get": {}}
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "page", "in": "query", "required": True}
        )
        candidate["components"]["schemas"]["User"]["properties"]["nickname"] = {"type": "string"}
        return candidate

    def test_changes_are_sorted_and_deterministic(self) -> None:
        first = diff_openapi(BASE, self._mixed_candidate())
        second = diff_openapi(copy.deepcopy(BASE), self._mixed_candidate())
        self.assertEqual(first, second)
        paths = [c.path for c in first.changes]
        self.assertEqual(paths, sorted(paths))
        self.assertTrue(first.has_breaking_changes)

    def test_to_dict(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/health"]
        self.assertEqual(
            diff_openapi(BASE, candidate).to_dict(),
            {
                "has_breaking_changes": True,
                "changes": [
                    {
                        "severity": BREAKING,
                        "kind": "path_removed",
                        "path": "/health",
                        "method": None,
                        "location": None,
                        "field": None,
                        "message": "path /health was removed",
                    }
                ],
            },
        )

    def test_change_breaking_property(self) -> None:
        change = OpenApiChange(NON_BREAKING, "path_added", "/x", None, None, None, "")
        self.assertFalse(change.breaking)


if __name__ == "__main__":
    unittest.main()
