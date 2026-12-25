import copy
import unittest

from repo_ready.openapi_diff_d25o1_070 import (
    BREAKING,
    NON_BREAKING,
    ApiChange,
    diff_openapi,
)


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _json_body(schema):
    return {"content": {"application/json": {"schema": schema}}}


BASE = _spec(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query"}],
                "responses": {
                    "200": _json_body(
                        {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "id": {"type": "string"},
                                    "email": {"type": "string"},
                                },
                            },
                        }
                    ),
                },
            },
            "post": {
                "requestBody": _json_body({"$ref": "#/components/schemas/NewUser"}),
                "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": {"description": "ok"}}},
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
    },
    components={
        "schemas": {
            "NewUser": {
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
        }
    },
)


def _kinds(result):
    return [(change.kind, change.path, change.method, change.location) for change in result.changes]


class TestOpenApiDiff(unittest.TestCase):
    def test_identical_documents_have_no_changes(self) -> None:
        result = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_removed_path_and_method_are_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]
        del candidate["paths"]["/users"]["post"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("method_removed", "/users", "post", ""),
                ("path_removed", "/users/{id}", None, ""),
            ],
        )
        self.assertTrue(all(change.severity == BREAKING for change in result.changes))
        self.assertTrue(result.has_breaking_changes)

    def test_added_path_and_method_are_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/health"] = {"get": {}}
        candidate["paths"]["/users/{id}"]["patch"] = {}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("path_added", "/health", None, ""),
                ("method_added", "/users/{id}", "patch", ""),
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_newly_required_parameters_are_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        params = candidate["paths"]["/users"]["get"]["parameters"]
        params[0]["required"] = True
        params.append({"name": "X-Tenant", "in": "header", "required": True})
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("required_parameter_added", "/users", "get", "parameter.header.X-Tenant"),
                ("parameter_became_required", "/users", "get", "parameter.query.limit"),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_new_optional_parameter_is_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [("optional_parameter_added", "/users", "get", "parameter.query.q")],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_additive_optional_request_field_is_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["components"]["schemas"]["NewUser"]["properties"]["nickname"] = {
            "type": "string"
        }
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "optional_request_property_added", "/users", "post",
                    "request.application/json.nickname",
                )
            ],
        )
        self.assertEqual(result.changes[0].severity, NON_BREAKING)
        self.assertFalse(result.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        schema = candidate["components"]["schemas"]["NewUser"]
        schema["properties"]["email"] = {"type": "string"}
        schema["required"] = ["name", "email", "role"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("required_request_property_added", "/users", "post",
                 "request.application/json.email"),
                ("request_property_became_required", "/users", "post",
                 "request.application/json.role"),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_narrowed_enum_is_breaking_and_widened_is_not(self) -> None:
        narrowed = copy.deepcopy(BASE)
        narrowed["components"]["schemas"]["NewUser"]["properties"]["role"]["enum"] = [
            "admin", "member",
        ]
        result = diff_openapi(BASE, narrowed)
        self.assertEqual(
            _kinds(result),
            [("enum_narrowed", "/users", "post", "request.application/json.role")],
        )
        self.assertIn("'guest'", result.changes[0].message)
        self.assertTrue(result.has_breaking_changes)

        widened = diff_openapi(narrowed, BASE)
        self.assertEqual([change.kind for change in widened.changes], ["enum_widened"])
        self.assertFalse(widened.has_breaking_changes)

    def test_nested_request_schema_diff(self) -> None:
        candidate = copy.deepcopy(BASE)
        address = candidate["components"]["schemas"]["NewUser"]["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["properties"]["city"]["type"] = "integer"
        address["required"] = ["zip"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("type_changed", "/users", "post", "request.application/json.address.city"),
                ("required_request_property_added", "/users", "post",
                 "request.application/json.address.zip"),
            ],
        )

    def test_nested_response_property_removal_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        item = candidate["paths"]["/users"]["get"]["responses"]["200"]["content"][
            "application/json"
        ]["schema"]["items"]
        del item["properties"]["email"]
        item["properties"]["created"] = {"type": "string"}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            [(change.kind, change.severity, change.location) for change in result.changes],
            [
                ("response_property_added", NON_BREAKING,
                 "response.200.application/json[].created"),
                ("response_property_removed", BREAKING,
                 "response.200.application/json[].email"),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_response_status_codes(self) -> None:
        candidate = copy.deepcopy(BASE)
        responses = candidate["paths"]["/users"]["post"]["responses"]
        del responses["400"]
        responses["409"] = {"description": "conflict"}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            [(change.kind, change.severity, change.location) for change in result.changes],
            [
                ("response_status_removed", BREAKING, "response.400"),
                ("response_status_added", NON_BREAKING, "response.409"),
            ],
        )

    def test_changes_are_sorted_and_deterministic(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]["delete"]
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "page", "in": "query", "required": True}
        )
        candidate["paths"]["/a"] = {"get": {}}
        first = diff_openapi(BASE, candidate)
        reordered = copy.deepcopy(candidate)
        reordered["paths"] = dict(reversed(list(candidate["paths"].items())))
        self.assertEqual(first, diff_openapi(BASE, reordered))
        self.assertEqual(
            [(change.path, change.method) for change in first.changes],
            [("/a", None), ("/users", "get"), ("/users/{id}", "delete")],
        )

    def test_recursive_ref_schema_terminates(self) -> None:
        node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        spec = _spec(
            {"/tree": {"post": {"requestBody": _json_body({"$ref": "#/components/schemas/Node"})}}},
            components={"schemas": {"Node": node}},
        )
        self.assertEqual(diff_openapi(spec, copy.deepcopy(spec)).changes, ())

    def test_to_dict_and_type_errors(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]
        payload = diff_openapi(BASE, candidate).to_dict()
        self.assertTrue(payload["has_breaking_changes"])
        self.assertEqual(
            payload["changes"],
            [
                ApiChange(
                    "path_removed", BREAKING, "/users/{id}", None, "",
                    "path /users/{id} was removed",
                ).to_dict()
            ],
        )
        with self.assertRaises(TypeError):
            diff_openapi("{}", BASE)


if __name__ == "__main__":
    unittest.main()
