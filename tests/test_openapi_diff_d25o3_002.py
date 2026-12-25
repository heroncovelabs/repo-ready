import copy
import unittest

from repo_ready.openapi_diff_d25o3_002 import (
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
                "responses": {
                    "200": _json({"type": "array", "items": {"$ref": "#/components/schemas/User"}}),
                },
            },
            "post": {
                "requestBody": _json({"$ref": "#/components/schemas/User"}),
                "responses": {"201": _json({"$ref": "#/components/schemas/User"})},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": _json(copy.deepcopy(USER)), "404": {"description": "missing"}}},
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
    },
    components={"schemas": {"User": USER}},
)


def _summary(diff):
    return [(c.kind, c.severity, c.path, c.method, c.location) for c in diff.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self) -> None:
        diff = diff_openapi(BASE, copy.deepcopy(BASE))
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
        self.assertEqual(_summary(diff), [("path_removed", BREAKING, "/users/{id}", "", "")])
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_method(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]["delete"]
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [("operation_removed", BREAKING, "/users/{id}", "delete", "")],
        )

    def test_removed_response_status(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]["get"]["responses"]["404"]
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [("response_status_removed", BREAKING, "/users/{id}", "get", "responses.404")],
        )

    def test_removed_response_property(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]["get"]["responses"]["200"]["content"][
            "application/json"]["schema"]["properties"]["role"]
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [
                (
                    "response_field_removed", BREAKING, "/users/{id}", "get",
                    "responses.200.application/json.role",
                )
            ],
        )


class TestParameters(unittest.TestCase):
    def test_new_required_param(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff),
            [("required_parameter_added", BREAKING, "/users", "get", "parameters.header.tenant")],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_optional_param_became_required(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [("parameter_became_required", BREAKING, "/users", "get", "parameters.query.limit")],
        )

    def test_new_optional_param_is_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff),
            [("optional_parameter_added", NON_BREAKING, "/users", "get", "parameters.query.q")],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_path_level_parameter_applies_to_each_method(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users/{id}"]["parameters"].append(
            {"name": "org", "in": "path"}
        )
        self.assertEqual(
            [(c.method, c.kind) for c in diff_openapi(BASE, candidate).changes],
            [("get", "required_parameter_added"), ("delete", "required_parameter_added")],
        )


class TestRequestSchema(unittest.TestCase):
    def test_additive_optional_field_is_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["components"]["schemas"]["User"]["properties"]["nickname"] = {"type": "string"}
        diff = diff_openapi(BASE, candidate)
        self.assertIn(
            ("optional_request_field_added", NON_BREAKING, "/users", "post",
             "requestBody.application/json.nickname"),
            _summary(diff),
        )
        self.assertTrue(all(not c.is_breaking for c in diff.changes))
        self.assertFalse(diff.has_breaking_changes)

    def test_new_required_field_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        user = candidate["components"]["schemas"]["User"]
        user["properties"]["email"] = {"type": "string"}
        user["required"].append("email")
        diff = diff_openapi(BASE, candidate)
        self.assertIn(
            ("required_request_field_added", BREAKING, "/users", "post",
             "requestBody.application/json.email"),
            _summary(diff),
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_existing_field_became_required(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["components"]["schemas"]["User"]["required"].append("role")
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [
                ("request_field_became_required", BREAKING, "/users", "post",
                 "requestBody.application/json.role"),
            ],
        )

    def test_request_body_became_required(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["post"]["requestBody"]["required"] = True
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [("request_body_became_required", BREAKING, "/users", "post", "requestBody")],
        )


class TestEnums(unittest.TestCase):
    def test_narrowed_request_enum_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["post"]["requestBody"] = _json(
            copy.deepcopy(USER)
        )
        candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"][
            "schema"]["properties"]["role"]["enum"] = ["admin", "member"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff),
            [("enum_narrowed", BREAKING, "/users", "post", "requestBody.application/json.role")],
        )
        self.assertIn("'guest'", diff.changes[0].message)

    def test_enum_direction_depends_on_request_or_response(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users/{id}"]["get"]["responses"]["200"]["content"][
            "application/json"]["schema"]["properties"]["role"]["enum"].append("owner")
        candidate["paths"]["/users/{id}"]["get"]["responses"]["200"]["content"][
            "application/json"]["schema"]["properties"]["role"]["enum"].remove("guest")
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [
                ("enum_narrowed", NON_BREAKING, "/users/{id}", "get",
                 "responses.200.application/json.role"),
                ("enum_widened", BREAKING, "/users/{id}", "get",
                 "responses.200.application/json.role"),
            ],
        )


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_and_response_diffs_through_refs_and_items(self) -> None:
        candidate = copy.deepcopy(BASE)
        address = candidate["components"]["schemas"]["User"]["properties"]["address"]
        del address["properties"]["zip"]
        address["properties"]["country"] = {"type": "string"}
        address["required"] = ["country"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff),
            [
                ("response_field_added", NON_BREAKING, "/users", "get",
                 "responses.200.application/json[].address.country"),
                ("response_field_removed", BREAKING, "/users", "get",
                 "responses.200.application/json[].address.zip"),
                ("required_request_field_added", BREAKING, "/users", "post",
                 "requestBody.application/json.address.country"),
                ("response_field_added", NON_BREAKING, "/users", "post",
                 "responses.201.application/json.address.country"),
                ("response_field_removed", BREAKING, "/users", "post",
                 "responses.201.application/json.address.zip"),
            ],
        )

    def test_nested_type_change(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users/{id}"]["get"]["responses"]["200"]["content"][
            "application/json"]["schema"]["properties"]["address"]["properties"]["zip"] = {
            "type": "integer"
        }
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [("type_changed", BREAKING, "/users/{id}", "get",
              "responses.200.application/json.address.zip")],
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
        self.assertEqual(diff_openapi(base, copy.deepcopy(base)).changes, ())


class TestAdditionsAndOrdering(unittest.TestCase):
    def test_additions_are_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/health"] = {"get": {}}
        candidate["paths"]["/users/{id}"]["patch"] = {}
        candidate["paths"]["/users/{id}"]["get"]["responses"]["410"] = {"description": "x"}
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff),
            [
                ("path_added", NON_BREAKING, "/health", "", ""),
                ("response_status_added", NON_BREAKING, "/users/{id}", "get", "responses.410"),
                ("operation_added", NON_BREAKING, "/users/{id}", "patch", ""),
            ],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_changes_are_sorted_and_deterministic(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]
        candidate["paths"]["/a"] = {"get": {}}
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        first = diff_openapi(BASE, candidate)
        second = diff_openapi(copy.deepcopy(BASE), copy.deepcopy(candidate))
        self.assertEqual(first, second)
        self.assertEqual([c.path for c in first.changes], ["/a", "/users", "/users/{id}"])
        self.assertIsInstance(first.changes[0], ApiChange)
        self.assertTrue(first.has_breaking_changes)


if __name__ == "__main__":
    unittest.main()
