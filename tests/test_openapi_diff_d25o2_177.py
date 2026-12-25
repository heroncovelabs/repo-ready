import copy
import unittest

from repo_ready.openapi_diff_d25o2_177 import ChangeRecord, DiffResult, diff_openapi


def _base_spec() -> dict:
    return {
        "openapi": "3.0.3",
        "paths": {
            "/users": {
                "get": {
                    "parameters": [
                        {"name": "limit", "in": "query", "schema": {"type": "integer"}},
                    ],
                    "responses": {
                        "200": {
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "type": "array",
                                        "items": {"$ref": "#/components/schemas/User"},
                                    }
                                }
                            }
                        }
                    },
                },
                "post": {
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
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
                            }
                        },
                    },
                    "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
                },
            },
            "/users/{id}": {
                "parameters": [{"name": "id", "in": "path", "required": True}],
                "delete": {"responses": {"204": {"description": "gone"}}},
            },
        },
        "components": {
            "schemas": {
                "User": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "integer"},
                        "role": {"type": "string", "enum": ["admin", "member", "guest"]},
                        "profile": {
                            "type": "object",
                            "properties": {"bio": {"type": "string"}},
                        },
                    },
                }
            }
        },
    }


def _kinds(result: DiffResult) -> set:
    return {(change.kind, change.location, change.breaking) for change in result.changes}


class TestDiffOpenapi(unittest.TestCase):
    def setUp(self) -> None:
        self.base = _base_spec()
        self.candidate = copy.deepcopy(self.base)

    def _post_body(self, spec: dict) -> dict:
        return spec["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]

    def _user(self, spec: dict) -> dict:
        return spec["components"]["schemas"]["User"]

    def test_identical_documents_have_no_changes(self) -> None:
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_removed_path_is_breaking(self) -> None:
        del self.candidate["paths"]["/users/{id}"]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            result.changes,
            (ChangeRecord("/users/{id}", "", "", "path_removed", True, "path /users/{id} was removed"),),
        )
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method_is_breaking_and_added_method_is_not(self) -> None:
        del self.candidate["paths"]["/users"]["post"]
        self.candidate["paths"]["/users/{id}"]["get"] = {"responses": {"200": {}}}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            {("operation_removed", "", True), ("operation_added", "", False)},
        )
        self.assertTrue(result.has_breaking_changes)

    def test_removed_response_status_is_breaking(self) -> None:
        del self.candidate["paths"]["/users"]["post"]["responses"]["400"]
        self.candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "dup"}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            {("response_removed", "responses.400", True), ("response_added", "responses.409", False)},
        )

    def test_newly_required_parameter_is_breaking(self) -> None:
        self.candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result), {("required_parameter_added", "parameters.header.tenant", True)}
        )
        self.assertTrue(result.has_breaking_changes)

    def test_parameter_becoming_required_is_breaking(self) -> None:
        self.candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result), {("parameter_became_required", "parameters.query.limit", True)}
        )

    def test_optional_parameter_added_is_not_breaking(self) -> None:
        self.candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "offset", "in": "query", "schema": {"type": "integer"}}
        )
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result), {("optional_parameter_added", "parameters.query.offset", False)}
        )
        self.assertFalse(result.has_breaking_changes)

    def test_additive_optional_request_field_is_not_breaking(self) -> None:
        self._post_body(self.candidate)["properties"]["nickname"] = {"type": "string"}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result), {("optional_property_added", "request.body.nickname", False)}
        )
        self.assertFalse(result.has_breaking_changes)

    def test_newly_required_request_field_is_breaking(self) -> None:
        body = self._post_body(self.candidate)
        body["properties"]["email"] = {"type": "string"}
        body["required"] = ["name", "email"]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result), {("required_property_added", "request.body.email", True)}
        )

    def test_nested_request_field_becoming_required_is_breaking(self) -> None:
        self._post_body(self.candidate)["properties"]["address"]["required"] = ["zip"]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result), {("property_became_required", "request.body.address.zip", True)}
        )

    def test_nested_response_property_removed_via_ref_is_breaking(self) -> None:
        del self._user(self.candidate)["properties"]["profile"]["properties"]["bio"]
        self._user(self.candidate)["properties"]["created"] = {"type": "string"}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            {
                ("property_removed", "responses.200[].profile.bio", True),
                ("optional_property_added", "responses.200[].created", False),
            },
        )
        self.assertTrue(result.has_breaking_changes)

    def test_narrowed_enum_is_breaking_and_widened_enum_is_not(self) -> None:
        self._user(self.candidate)["properties"]["role"]["enum"] = ["admin", "member"]
        narrowed = diff_openapi(self.base, self.candidate)
        self.assertEqual(_kinds(narrowed), {("enum_narrowed", "responses.200[].role", True)})

        self._user(self.candidate)["properties"]["role"]["enum"] = ["admin", "member", "guest", "owner"]
        widened = diff_openapi(self.base, self.candidate)
        self.assertEqual(_kinds(widened), {("enum_widened", "responses.200[].role", False)})
        self.assertFalse(widened.has_breaking_changes)

    def test_nested_type_change_is_breaking(self) -> None:
        self._post_body(self.candidate)["properties"]["address"]["properties"]["zip"] = {"type": "integer"}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(_kinds(result), {("type_changed", "request.body.address.zip", True)})

    def test_changes_are_sorted_deterministically(self) -> None:
        del self.candidate["paths"]["/users/{id}"]
        self.candidate["paths"]["/accounts"] = {"get": {"responses": {"200": {}}}}
        self._post_body(self.candidate)["properties"]["zeta"] = {"type": "string"}
        self._post_body(self.candidate)["properties"]["alpha"] = {"type": "string"}
        first = diff_openapi(self.base, self.candidate)
        second = diff_openapi(copy.deepcopy(self.base), copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertEqual(
            [(change.path, change.location) for change in first.changes],
            [
                ("/accounts", ""),
                ("/users", "request.body.alpha"),
                ("/users", "request.body.zeta"),
                ("/users/{id}", ""),
            ],
        )

    def test_recursive_schema_ref_terminates(self) -> None:
        node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        for spec in (self.base, self.candidate):
            spec["components"]["schemas"]["Node"] = copy.deepcopy(node)
            spec["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"] = {
                "$ref": "#/components/schemas/Node"
            }
        self.assertEqual(diff_openapi(self.base, self.candidate).changes, ())

    def test_rejects_non_mapping_documents(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], self.candidate)


if __name__ == "__main__":
    unittest.main()
