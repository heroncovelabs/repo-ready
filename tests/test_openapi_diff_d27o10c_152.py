import copy
import unittest

from repo_ready.openapi_diff_d27o10c_152 import (
    BREAKING,
    NON_BREAKING,
    ApiChange,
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
        "id": {"type": "integer"},
        "name": {"type": "string"},
        "address": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
        },
        "role": {"type": "string", "enum": ["admin", "member", "guest"]},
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
                "requestBody": _json({"$ref": "#/components/schemas/User"}),
                "responses": {"201": _json({"$ref": "#/components/schemas/User"}), "400": {}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": _json({"$ref": "#/components/schemas/User"})}},
            "delete": {"responses": {"204": {}}},
        },
    },
    components={"schemas": {"User": USER}},
)


def _summary(diff):
    return [(c.path, c.method, c.location, c.kind, c.severity) for c in diff.changes]


def _user(candidate):
    return candidate["components"]["schemas"]["User"]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self) -> None:
        diff = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(diff.changes, ())
        self.assertFalse(diff.has_breaking_changes)

    def test_missing_paths(self) -> None:
        diff = diff_openapi({}, {})
        self.assertEqual(diff.changes, ())
        self.assertFalse(diff.has_breaking_changes)

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], BASE)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(_summary(diff), [("/users/{id}", None, "", "path_removed", BREAKING)])
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_operation(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]["delete"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff), [("/users/{id}", "delete", "", "operation_removed", BREAKING)]
        )

    def test_removed_response_status(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff),
            [("/users", "post", "response.400", "response_status_removed", BREAKING)],
        )

    def test_removed_response_property(self) -> None:
        base = copy.deepcopy(BASE)
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users/{id}"]["get"]["responses"]["200"] = _json(
            {"type": "object", "properties": {"id": {"type": "integer"}}}
        )
        base["paths"]["/users/{id}"]["get"]["responses"]["200"] = _json(
            {"type": "object", "properties": {"id": {"type": "integer"}, "name": {}}}
        )
        diff = diff_openapi(base, candidate)
        self.assertEqual(
            _summary(diff),
            [
                (
                    "/users/{id}", "get", "response.200.application/json.name",
                    "response_property_removed", BREAKING,
                )
            ],
        )
        self.assertTrue(diff.has_breaking_changes)


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff),
            [("/users", "get", "parameter.header.tenant", "required_parameter_added", BREAKING)],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_optional_parameter_became_required(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff),
            [("/users", "get", "parameter.query.limit", "parameter_became_required", BREAKING)],
        )

    def test_new_optional_parameter_is_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff),
            [("/users", "get", "parameter.query.q", "optional_parameter_added", NON_BREAKING)],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_newly_required_request_field(self) -> None:
        candidate = copy.deepcopy(BASE)
        _user(candidate)["required"] = ["id", "name"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff),
            [
                (
                    "/users", "post", "request.application/json.name",
                    "request_property_became_required", BREAKING,
                )
            ],
        )

    def test_request_body_became_required(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["post"]["requestBody"]["required"] = True
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff),
            [("/users", "post", "request", "request_body_became_required", BREAKING)],
        )


class TestAdditiveChanges(unittest.TestCase):
    def test_optional_field_added_everywhere_is_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        _user(candidate)["properties"]["nickname"] = {"type": "string"}
        diff = diff_openapi(BASE, candidate)
        self.assertFalse(diff.has_breaking_changes)
        self.assertEqual(
            _summary(diff),
            [
                (
                    "/users", "get", "response.200.application/json[].nickname",
                    "optional_response_property_added", NON_BREAKING,
                ),
                (
                    "/users", "post", "request.application/json.nickname",
                    "optional_request_property_added", NON_BREAKING,
                ),
                (
                    "/users", "post", "response.201.application/json.nickname",
                    "optional_response_property_added", NON_BREAKING,
                ),
                (
                    "/users/{id}", "get", "response.200.application/json.nickname",
                    "optional_response_property_added", NON_BREAKING,
                ),
            ],
        )

    def test_required_request_field_added_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["post"]["requestBody"] = _json(
            {
                "type": "object",
                "required": ["id", "email"],
                "properties": {**USER["properties"], "email": {"type": "string"}},
            }
        )
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff),
            [
                (
                    "/users", "post", "request.application/json.email",
                    "required_request_property_added", BREAKING,
                )
            ],
        )

    def test_new_path_operation_and_status(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/health"] = {"get": {}}
        candidate["paths"]["/users/{id}"]["patch"] = {}
        candidate["paths"]["/users/{id}"]["delete"]["responses"]["404"] = {}
        diff = diff_openapi(BASE, candidate)
        self.assertFalse(diff.has_breaking_changes)
        self.assertEqual(
            _summary(diff),
            [
                ("/health", None, "", "path_added", NON_BREAKING),
                ("/users/{id}", "delete", "response.404", "response_status_added", NON_BREAKING),
                ("/users/{id}", "patch", "", "operation_added", NON_BREAKING),
            ],
        )


class TestNestedSchemas(unittest.TestCase):
    def _post_only(self, diff):
        return [entry for entry in _summary(diff) if entry[:2] == ("/users", "post")]

    def test_nested_request_property_removed_and_type_changed(self) -> None:
        candidate = copy.deepcopy(BASE)
        address = _user(candidate)["properties"]["address"]
        del address["properties"]["zip"]
        address["properties"]["city"]["type"] = "integer"
        diff = diff_openapi(BASE, candidate)
        self.assertIn(
            ("/users", "post", "request.application/json.address.city", "type_changed", BREAKING),
            _summary(diff),
        )
        self.assertIn(
            (
                "/users", "get", "response.200.application/json[].address.zip",
                "response_property_removed", BREAKING,
            ),
            _summary(diff),
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_nested_optional_field_added(self) -> None:
        candidate = copy.deepcopy(BASE)
        _user(candidate)["properties"]["address"]["properties"]["street"] = {"type": "string"}
        diff = diff_openapi(BASE, candidate)
        self.assertFalse(diff.has_breaking_changes)
        self.assertIn(
            (
                "/users", "post", "request.application/json.address.street",
                "optional_request_property_added", NON_BREAKING,
            ),
            _summary(diff),
        )

    def test_narrowed_enum(self) -> None:
        candidate = copy.deepcopy(BASE)
        _user(candidate)["properties"]["role"]["enum"] = ["admin", "member"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            self._post_only(diff),
            [
                ("/users", "post", "request.application/json.role", "enum_narrowed", BREAKING),
                (
                    "/users", "post", "response.201.application/json.role",
                    "enum_narrowed", NON_BREAKING,
                ),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_widened_enum_breaks_responses_only(self) -> None:
        candidate = copy.deepcopy(BASE)
        _user(candidate)["properties"]["role"]["enum"].append("owner")
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            self._post_only(diff),
            [
                ("/users", "post", "request.application/json.role", "enum_widened", NON_BREAKING),
                (
                    "/users", "post", "response.201.application/json.role",
                    "enum_widened", BREAKING,
                ),
            ],
        )

    def test_parameter_enum_narrowed(self) -> None:
        base = copy.deepcopy(BASE)
        base["paths"]["/users"]["get"]["parameters"][0]["schema"] = {"enum": [10, 50, 100]}
        candidate = copy.deepcopy(base)
        candidate["paths"]["/users"]["get"]["parameters"][0]["schema"]["enum"] = [10, 50]
        diff = diff_openapi(base, candidate)
        self.assertEqual(
            _summary(diff), [("/users", "get", "parameter.query.limit", "enum_narrowed", BREAKING)]
        )

    def test_recursive_schema_terminates(self) -> None:
        node = {
            "type": "object",
            "properties": {"children": {"type": "array", "items": {"$ref": "#/components/schemas/Node"}}},
        }
        base = _spec(
            {"/tree": {"get": {"responses": {"200": _json({"$ref": "#/components/schemas/Node"})}}}},
            components={"schemas": {"Node": node}},
        )
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        diff = diff_openapi(base, candidate)
        self.assertEqual(
            _summary(diff),
            [
                (
                    "/tree", "get", "response.200.application/json.label",
                    "optional_response_property_added", NON_BREAKING,
                )
            ],
        )


class TestDeterminism(unittest.TestCase):
    def test_order_independent_of_key_order(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]
        candidate["paths"]["/a"] = {"get": {}}
        _user(candidate)["properties"]["zeta"] = {}
        _user(candidate)["properties"]["alpha"] = {}
        reordered = copy.deepcopy(candidate)
        reordered["paths"] = dict(reversed(list(candidate["paths"].items())))
        first = diff_openapi(BASE, candidate)
        second = diff_openapi(BASE, reordered)
        self.assertEqual(first, second)
        self.assertTrue(all(isinstance(change, ApiChange) for change in first.changes))
        locations = [c.location for c in first.changes if c.path == "/users" and c.method == "post"]
        self.assertEqual(locations, sorted(locations))
        self.assertTrue(first.has_breaking_changes)
        self.assertEqual([c.kind for c in first.breaking_changes], ["path_removed"])


if __name__ == "__main__":
    unittest.main()
