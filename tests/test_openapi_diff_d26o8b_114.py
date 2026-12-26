import copy
import unittest

from repo_ready.openapi_diff_d26o8b_114 import ApiChange, OpenApiDiff, diff_openapi

BASE = {
    "openapi": "3.0.3",
    "paths": {
        "/users": {
            "get": {
                "parameters": [
                    {"name": "limit", "in": "query", "schema": {"type": "integer"}},
                ],
                "responses": {
                    "200": {
                        "description": "ok",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "array",
                                    "items": {"$ref": "#/components/schemas/User"},
                                }
                            }
                        },
                    }
                },
            },
            "post": {
                "requestBody": {
                    "content": {
                        "application/json": {
                            "schema": {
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
                        }
                    }
                },
                "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
            "get": {"responses": {"200": {"description": "ok"}}},
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
    },
    "components": {
        "schemas": {
            "User": {
                "type": "object",
                "required": ["id"],
                "properties": {
                    "id": {"type": "string"},
                    "email": {"type": "string"},
                    "profile": {
                        "type": "object",
                        "properties": {"bio": {"type": "string"}, "avatar": {"type": "string"}},
                    },
                },
            }
        }
    },
}

USERS = "/users"
USER = "/users/{id}"
REQUEST = "requestBody[application/json]"
RESPONSE = "responses.200[application/json][]"


def _candidate():
    return copy.deepcopy(BASE)


def _post_schema(spec):
    return spec["paths"][USERS]["post"]["requestBody"]["content"]["application/json"]["schema"]


def _records(diff):
    return [(c.path, c.method, c.location, c.kind, c.breaking) for c in diff.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents_have_no_changes(self) -> None:
        diff = diff_openapi(BASE, _candidate())
        self.assertIsInstance(diff, OpenApiDiff)
        self.assertEqual(diff.changes, ())
        self.assertFalse(diff.has_breaking_changes)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self) -> None:
        spec = _candidate()
        del spec["paths"][USER]
        diff = diff_openapi(BASE, spec)
        self.assertEqual(_records(diff), [(USER, "", "", "path_removed", True)])
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_operation_is_breaking(self) -> None:
        spec = _candidate()
        del spec["paths"][USER]["delete"]
        self.assertEqual(_records(diff_openapi(BASE, spec)), [(USER, "DELETE", "", "operation_removed", True)])

    def test_removed_response_status_is_breaking(self) -> None:
        spec = _candidate()
        del spec["paths"][USERS]["post"]["responses"]["400"]
        self.assertEqual(
            _records(diff_openapi(BASE, spec)), [(USERS, "POST", "responses.400", "response_removed", True)]
        )

    def test_removed_parameter_is_breaking(self) -> None:
        spec = _candidate()
        spec["paths"][USERS]["get"]["parameters"] = []
        self.assertEqual(
            _records(diff_openapi(BASE, spec)), [(USERS, "GET", "parameters.query.limit", "parameter_removed", True)]
        )

    def test_removed_response_property_is_breaking(self) -> None:
        spec = _candidate()
        del spec["components"]["schemas"]["User"]["properties"]["email"]
        self.assertEqual(
            _records(diff_openapi(BASE, spec)), [(USERS, "GET", RESPONSE + ".email", "property_removed", True)]
        )

    def test_removed_media_type_is_breaking(self) -> None:
        spec = _candidate()
        spec["paths"][USERS]["post"]["requestBody"]["content"] = {
            "application/xml": spec["paths"][USERS]["post"]["requestBody"]["content"]["application/json"]
        }
        self.assertEqual(
            _records(diff_openapi(BASE, spec)),
            [
                (USERS, "POST", "requestBody[application/json]", "media_type_removed", True),
                (USERS, "POST", "requestBody[application/xml]", "media_type_added", False),
            ],
        )


class TestNewlyRequired(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self) -> None:
        spec = _candidate()
        spec["paths"][USERS]["get"]["parameters"].append(
            {"name": "X-Tenant", "in": "header", "required": True, "schema": {"type": "string"}}
        )
        diff = diff_openapi(BASE, spec)
        self.assertEqual(_records(diff), [(USERS, "GET", "parameters.header.X-Tenant", "parameter_added", True)])
        self.assertIn("required", diff.changes[0].message)

    def test_parameter_becoming_required_is_breaking(self) -> None:
        spec = _candidate()
        spec["paths"][USERS]["get"]["parameters"][0]["required"] = True
        self.assertEqual(
            _records(diff_openapi(BASE, spec)),
            [(USERS, "GET", "parameters.query.limit", "parameter_required_added", True)],
        )

    def test_parameter_becoming_optional_is_not_breaking(self) -> None:
        base = _candidate()
        base["paths"][USERS]["get"]["parameters"][0]["required"] = True
        diff = diff_openapi(base, BASE)
        self.assertEqual(
            _records(diff), [(USERS, "GET", "parameters.query.limit", "parameter_required_removed", False)]
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_new_required_request_field_is_breaking(self) -> None:
        spec = _candidate()
        _post_schema(spec)["properties"]["age"] = {"type": "integer"}
        _post_schema(spec)["required"].append("age")
        self.assertEqual(
            _records(diff_openapi(BASE, spec)), [(USERS, "POST", REQUEST + ".age", "property_added", True)]
        )

    def test_existing_request_field_becoming_required_is_breaking(self) -> None:
        spec = _candidate()
        _post_schema(spec)["required"].append("role")
        self.assertEqual(
            _records(diff_openapi(BASE, spec)), [(USERS, "POST", REQUEST + ".role", "required_added", True)]
        )

    def test_request_body_becoming_required_is_breaking(self) -> None:
        spec = _candidate()
        spec["paths"][USERS]["post"]["requestBody"]["required"] = True
        self.assertEqual(
            _records(diff_openapi(BASE, spec)),
            [(USERS, "POST", "requestBody", "request_body_required_added", True)],
        )

    def test_response_field_no_longer_required_is_breaking(self) -> None:
        spec = _candidate()
        spec["components"]["schemas"]["User"]["required"] = []
        self.assertEqual(
            _records(diff_openapi(BASE, spec)), [(USERS, "GET", RESPONSE + ".id", "required_removed", True)]
        )


class TestAdditiveChanges(unittest.TestCase):
    def test_optional_request_field_is_not_breaking(self) -> None:
        spec = _candidate()
        _post_schema(spec)["properties"]["nickname"] = {"type": "string"}
        diff = diff_openapi(BASE, spec)
        self.assertEqual(_records(diff), [(USERS, "POST", REQUEST + ".nickname", "property_added", False)])
        self.assertFalse(diff.has_breaking_changes)

    def test_optional_parameter_is_not_breaking(self) -> None:
        spec = _candidate()
        spec["paths"][USERS]["get"]["parameters"].append({"name": "offset", "in": "query"})
        diff = diff_openapi(BASE, spec)
        self.assertEqual(_records(diff), [(USERS, "GET", "parameters.query.offset", "parameter_added", False)])
        self.assertFalse(diff.has_breaking_changes)

    def test_response_property_path_operation_and_status_additions_are_not_breaking(self) -> None:
        spec = _candidate()
        spec["components"]["schemas"]["User"]["properties"]["created"] = {"type": "string"}
        spec["paths"]["/health"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        spec["paths"][USER]["patch"] = {"responses": {"200": {"description": "ok"}}}
        spec["paths"][USERS]["post"]["responses"]["409"] = {"description": "conflict"}
        diff = diff_openapi(BASE, spec)
        self.assertEqual(
            _records(diff),
            [
                ("/health", "", "", "path_added", False),
                (USERS, "GET", RESPONSE + ".created", "property_added", False),
                (USERS, "POST", "responses.409", "response_added", False),
                (USER, "PATCH", "", "operation_added", False),
            ],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_widened_enum_is_not_breaking(self) -> None:
        spec = _candidate()
        _post_schema(spec)["properties"]["role"]["enum"].append("owner")
        self.assertEqual(
            _records(diff_openapi(BASE, spec)), [(USERS, "POST", REQUEST + ".role", "enum_widened", False)]
        )


class TestNestedSchemas(unittest.TestCase):
    def test_narrowed_enum_is_breaking(self) -> None:
        spec = _candidate()
        _post_schema(spec)["properties"]["role"]["enum"] = ["admin", "member"]
        diff = diff_openapi(BASE, spec)
        self.assertEqual(_records(diff), [(USERS, "POST", REQUEST + ".role", "enum_narrowed", True)])
        self.assertIn("'guest'", diff.changes[0].message)

    def test_nested_request_object_diff(self) -> None:
        spec = _candidate()
        address = _post_schema(spec)["properties"]["address"]
        address["required"] = ["zip"]
        address["properties"]["country"] = {"type": "string"}
        del address["properties"]["city"]
        self.assertEqual(
            _records(diff_openapi(BASE, spec)),
            [
                (USERS, "POST", REQUEST + ".address.city", "property_removed", True),
                (USERS, "POST", REQUEST + ".address.country", "property_added", False),
                (USERS, "POST", REQUEST + ".address.zip", "required_added", True),
            ],
        )

    def test_nested_response_diff_through_ref_and_array_items(self) -> None:
        spec = _candidate()
        del spec["components"]["schemas"]["User"]["properties"]["profile"]["properties"]["avatar"]
        self.assertEqual(
            _records(diff_openapi(BASE, spec)),
            [(USERS, "GET", RESPONSE + ".profile.avatar", "property_removed", True)],
        )

    def test_nested_type_change_is_breaking(self) -> None:
        spec = _candidate()
        _post_schema(spec)["properties"]["address"]["properties"]["zip"] = {"type": "integer"}
        self.assertEqual(
            _records(diff_openapi(BASE, spec)), [(USERS, "POST", REQUEST + ".address.zip", "type_changed", True)]
        )

    def test_recursive_refs_terminate(self) -> None:
        def spec_with(extra):
            node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}, **extra}}
            return {
                "paths": {
                    "/tree": {
                        "get": {
                            "responses": {
                                "200": {"content": {"application/json": {"schema": {"$ref": "#/components/schemas/Node"}}}}
                            }
                        }
                    }
                },
                "components": {"schemas": {"Node": node}},
            }

        diff = diff_openapi(spec_with({"name": {"type": "string"}}), spec_with({}))
        self.assertEqual(
            _records(diff), [("/tree", "GET", "responses.200[application/json].name", "property_removed", True)]
        )


class TestDeterminismAndValidation(unittest.TestCase):
    def test_changes_are_sorted_and_gate_reflects_any_breaking_change(self) -> None:
        spec = _candidate()
        del spec["paths"][USER]["delete"]
        _post_schema(spec)["properties"]["nickname"] = {"type": "string"}
        spec["paths"]["/admin"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        diff = diff_openapi(BASE, spec)
        keys = [(c.path, c.method, c.location) for c in diff.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(diff, diff_openapi(copy.deepcopy(BASE), copy.deepcopy(spec)))
        self.assertTrue(diff.has_breaking_changes)
        self.assertEqual([c.kind for c in diff.breaking_changes], ["operation_removed"])
        self.assertEqual(len(diff.non_breaking_changes), 2)

    def test_to_dict(self) -> None:
        spec = _candidate()
        del spec["paths"][USER]
        payload = diff_openapi(BASE, spec).to_dict()
        self.assertTrue(payload["has_breaking_changes"])
        self.assertEqual(
            payload["changes"],
            [ApiChange(USER, "", "", "path_removed", True, f"path {USER} was removed").to_dict()],
        )

    def test_rejects_non_mapping_documents(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], BASE)

    def test_rejects_non_openapi_3_documents(self) -> None:
        with self.assertRaises(ValueError):
            diff_openapi({"swagger": "2.0", "openapi": "2.0"}, BASE)

    def test_rejects_unresolvable_ref(self) -> None:
        spec = _candidate()
        del spec["components"]["schemas"]["User"]
        with self.assertRaises(ValueError):
            diff_openapi(BASE, spec)


if __name__ == "__main__":
    unittest.main()
