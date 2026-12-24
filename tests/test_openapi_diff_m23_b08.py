import copy
import unittest

from repo_ready.openapi_diff_m23_b08 import Change, DiffResult, compare_openapi


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _json(schema):
    return {"content": {"application/json": {"schema": copy.deepcopy(schema)}}}


USER = {
    "type": "object",
    "required": ["id", "name"],
    "properties": {
        "id": {"type": "integer"},
        "name": {"type": "string"},
        "status": {"type": "string", "enum": ["active", "disabled", "pending"]},
        "address": {
            "type": "object",
            "required": ["city"],
            "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
        },
    },
}

NEW_USER = {
    "type": "object",
    "required": ["name"],
    "properties": {
        "name": {"type": "string"},
        "role": {"type": "string", "enum": ["admin", "member"]},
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
                "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                "responses": {"200": _json({"type": "array", "items": USER})},
            },
            "post": {
                "requestBody": {"required": True, **_json(NEW_USER)},
                "responses": {"201": _json(USER), "400": {"description": "bad"}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": _json(USER)}},
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
        "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
    }
)


def _records(result):
    return [(c.kind, c.breaking, c.path, c.method, c.location) for c in result.changes]


def _candidate():
    return copy.deepcopy(BASE)


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self) -> None:
        result = compare_openapi(BASE, _candidate())
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_missing_paths_are_empty(self) -> None:
        self.assertEqual(compare_openapi({}, {"paths": {}}).changes, ())

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi([], BASE)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/health"]
        result = compare_openapi(BASE, candidate)
        self.assertEqual(_records(result), [("path_removed", True, "/health", None, "")])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_operation(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]["delete"]
        self.assertEqual(
            _records(compare_openapi(BASE, candidate)),
            [("operation_removed", True, "/users/{id}", "delete", "")],
        )

    def test_removed_response_status(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        self.assertEqual(
            _records(compare_openapi(BASE, candidate)),
            [("response_removed", True, "/users", "post", "responses[400]")],
        )

    def test_removed_response_property(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]["get"]["responses"]["200"]["content"]["application/json"][
            "schema"
        ]["properties"]["status"]
        self.assertEqual(
            _records(compare_openapi(BASE, candidate)),
            [
                (
                    "response_property_removed", True, "/users/{id}", "get",
                    "responses[200][application/json].status",
                )
            ],
        )


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        result = compare_openapi(BASE, candidate)
        self.assertEqual(
            _records(result),
            [("required_parameter_added", True, "/users", "get", "parameters[header][tenant]")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_parameter_became_required(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        self.assertEqual(
            _records(compare_openapi(BASE, candidate)),
            [("parameter_became_required", True, "/users", "get", "parameters[query][limit]")],
        )

    def test_new_optional_parameter_is_not_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        result = compare_openapi(BASE, candidate)
        self.assertEqual(
            _records(result),
            [("optional_parameter_added", False, "/users", "get", "parameters[query][offset]")],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_parameter_ref_is_resolved(self) -> None:
        base = _candidate()
        base["components"] = {"parameters": {"Limit": {"name": "limit", "in": "query"}}}
        base["paths"]["/users"]["get"]["parameters"] = [{"$ref": "#/components/parameters/Limit"}]
        candidate = copy.deepcopy(base)
        candidate["components"]["parameters"]["Limit"]["required"] = True
        self.assertEqual(
            _records(compare_openapi(base, candidate)),
            [("parameter_became_required", True, "/users", "get", "parameters[query][limit]")],
        )


class TestRequestFields(unittest.TestCase):
    def _request_schema(self, spec):
        return spec["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]

    def test_additive_optional_field_is_not_breaking(self) -> None:
        candidate = _candidate()
        self._request_schema(candidate)["properties"]["nickname"] = {"type": "string"}
        result = compare_openapi(BASE, candidate)
        self.assertEqual(
            _records(result),
            [
                (
                    "optional_request_field_added", False, "/users", "post",
                    "requestBody[application/json].nickname",
                )
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_new_required_field_is_breaking(self) -> None:
        candidate = _candidate()
        schema = self._request_schema(candidate)
        schema["properties"]["email"] = {"type": "string"}
        schema["required"].append("email")
        self.assertEqual(
            _records(compare_openapi(BASE, candidate)),
            [("required_request_field_added", True, "/users", "post", "requestBody[application/json].email")],
        )

    def test_narrowed_enum_is_breaking_and_widened_is_not(self) -> None:
        narrowed = _candidate()
        self._request_schema(narrowed)["properties"]["role"]["enum"] = ["admin"]
        result = compare_openapi(BASE, narrowed)
        self.assertEqual(
            _records(result),
            [("enum_narrowed", True, "/users", "post", "requestBody[application/json].role")],
        )
        self.assertIn("'member'", result.changes[0].message)

        widened = _candidate()
        self._request_schema(widened)["properties"]["role"]["enum"].append("guest")
        self.assertEqual(
            _records(compare_openapi(BASE, widened)),
            [("enum_widened", False, "/users", "post", "requestBody[application/json].role")],
        )

    def test_type_change_is_breaking(self) -> None:
        candidate = _candidate()
        self._request_schema(candidate)["properties"]["name"] = {"type": "integer"}
        self.assertEqual(
            _records(compare_openapi(BASE, candidate)),
            [("type_changed", True, "/users", "post", "requestBody[application/json].name")],
        )


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_field_became_required(self) -> None:
        candidate = _candidate()
        address = candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"][
            "schema"
        ]["properties"]["address"]
        address["required"] = ["zip"]
        self.assertEqual(
            _records(compare_openapi(BASE, candidate)),
            [
                (
                    "request_field_became_required", True, "/users", "post",
                    "requestBody[application/json].address.zip",
                )
            ],
        )

    def test_nested_array_item_property_changes(self) -> None:
        candidate = _candidate()
        item = candidate["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"][
            "schema"
        ]["items"]
        del item["properties"]["address"]["properties"]["zip"]
        item["properties"]["address"]["properties"]["country"] = {"type": "string"}
        item["properties"]["status"]["enum"].remove("pending")
        self.assertEqual(
            _records(compare_openapi(BASE, candidate)),
            [
                (
                    "response_property_added", False, "/users", "get",
                    "responses[200][application/json][].address.country",
                ),
                (
                    "response_property_removed", True, "/users", "get",
                    "responses[200][application/json][].address.zip",
                ),
                ("enum_narrowed", True, "/users", "get", "responses[200][application/json][].status"),
            ],
        )

    def test_component_refs_and_recursion(self) -> None:
        node = {
            "type": "object",
            "properties": {
                "label": {"type": "string"},
                "children": {"type": "array", "items": {"$ref": "#/components/schemas/Node"}},
            },
        }
        base = _spec(
            {"/tree": {"get": {"responses": {"200": _json({"$ref": "#/components/schemas/Node"})}}}},
            components={"schemas": {"Node": node}},
        )
        candidate = copy.deepcopy(base)
        del candidate["components"]["schemas"]["Node"]["properties"]["label"]
        self.assertEqual(
            _records(compare_openapi(base, candidate)),
            [("response_property_removed", True, "/tree", "get", "responses[200][application/json].label")],
        )


class TestOrderingAndGate(unittest.TestCase):
    def _mixed_candidate(self):
        candidate = _candidate()
        del candidate["paths"]["/health"]
        candidate["paths"]["/metrics"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate["paths"]["/users/{id}"]["patch"] = {"responses": {"200": _json(USER)}}
        candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        return candidate

    def test_changes_sorted_by_path_method_location(self) -> None:
        result = compare_openapi(BASE, self._mixed_candidate())
        self.assertEqual(
            _records(result),
            [
                ("path_removed", True, "/health", None, ""),
                ("path_added", False, "/metrics", None, ""),
                ("response_added", False, "/users", "post", "responses[409]"),
                ("operation_added", False, "/users/{id}", "patch", ""),
            ],
        )
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual([c.kind for c in result.breaking_changes], ["path_removed"])

    def test_result_is_deterministic_regardless_of_key_order(self) -> None:
        candidate = self._mixed_candidate()
        reordered = dict(reversed(list(candidate["paths"].items())))
        candidate_reordered = {**candidate, "paths": reordered}
        self.assertEqual(
            compare_openapi(BASE, candidate).changes,
            compare_openapi(BASE, candidate_reordered).changes,
        )

    def test_additive_only_changes_pass_gate(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/metrics"] = {"get": {}}
        candidate["paths"]["/users/{id}"]["get"]["responses"]["404"] = {"description": "missing"}
        result = compare_openapi(BASE, candidate)
        self.assertEqual(len(result.changes), 2)
        self.assertFalse(result.has_breaking_changes)

    def test_to_dict(self) -> None:
        result = DiffResult((Change("path_removed", True, "/a", None, "", "path /a was removed"),))
        self.assertEqual(
            result.to_dict(),
            {
                "has_breaking_changes": True,
                "changes": [
                    {
                        "kind": "path_removed",
                        "breaking": True,
                        "path": "/a",
                        "method": None,
                        "location": "",
                        "message": "path /a was removed",
                    }
                ],
            },
        )


if __name__ == "__main__":
    unittest.main()
