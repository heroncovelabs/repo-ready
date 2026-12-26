import copy
import unittest

from repo_ready.openapi_diff_d26o8a_126 import Change, OpenApiDiff, diff_openapi


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _json_body(schema, **extra):
    return {"content": {"application/json": {"schema": schema}}, **extra}


BASE = _spec(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query"}],
                "responses": {
                    "200": _json_body(
                        {
                            "type": "array",
                            "items": {"$ref": "#/components/schemas/User"},
                        }
                    )
                },
            },
            "post": {
                "requestBody": _json_body(
                    {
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
                    },
                    required=True,
                ),
                "responses": {"201": _json_body({"$ref": "#/components/schemas/User"})},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": _json_body({"$ref": "#/components/schemas/User"})}},
            "delete": {"responses": {"204": {}}},
        },
        "/health": {"get": {"responses": {"200": {}}}},
    },
    components={
        "schemas": {
            "User": {
                "type": "object",
                "required": ["id"],
                "properties": {
                    "id": {"type": "string"},
                    "email": {"type": "string"},
                    "profile": {
                        "type": "object",
                        "properties": {
                            "bio": {"type": "string"},
                            "avatar": {"type": "string"},
                        },
                    },
                },
            }
        }
    },
)


def _kinds(result):
    return [(c.path, c.method, c.location, c.kind, c.breaking) for c in result.changes]


class TestDiffOpenApi(unittest.TestCase):
    def setUp(self) -> None:
        self.candidate = copy.deepcopy(BASE)
        self.paths = self.candidate["paths"]
        self.user = self.candidate["components"]["schemas"]["User"]
        self.post_body = self.paths["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]

    def test_identical_documents_have_no_changes(self) -> None:
        result = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(result, OpenApiDiff(()))
        self.assertFalse(result.has_breaking_changes)

    def test_removed_path_is_breaking(self) -> None:
        del self.paths["/health"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(result), [("/health", "", "", "path_removed", True)])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_operation_is_breaking(self) -> None:
        del self.paths["/users/{id}"]["delete"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result), [("/users/{id}", "delete", "", "operation_removed", True)]
        )
        self.assertEqual(result.changes[0].message, "operation DELETE /users/{id} was removed")

    def test_added_path_and_operation_are_not_breaking(self) -> None:
        self.paths["/teams"] = {"get": {}}
        self.paths["/health"]["head"] = {}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/health", "head", "", "operation_added", False),
                ("/teams", "", "", "path_added", False),
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_removed_response_status_is_breaking(self) -> None:
        self.paths["/users/{id}"]["delete"]["responses"] = {"200": {}}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/users/{id}", "delete", "responses.200", "response_added", False),
                ("/users/{id}", "delete", "responses.204", "response_removed", True),
            ],
        )

    def test_new_required_parameter_is_breaking(self) -> None:
        self.paths["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "get", "parameters.header.tenant", "required_parameter_added", True)],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_parameter_becoming_required_is_breaking(self) -> None:
        self.paths["/users"]["get"]["parameters"][0]["required"] = True
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "get", "parameters.query.limit", "parameter_became_required", True)],
        )

    def test_new_optional_parameter_is_not_breaking(self) -> None:
        self.paths["/users"]["get"]["parameters"].append({"name": "sort", "in": "query"})
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "get", "parameters.query.sort", "optional_parameter_added", False)],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_new_required_request_field_is_breaking(self) -> None:
        self.post_body["properties"]["password"] = {"type": "string"}
        self.post_body["required"].append("password")
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "/users",
                    "post",
                    "requestBody.application/json.password",
                    "required_field_added",
                    True,
                )
            ],
        )

    def test_additive_optional_fields_are_not_breaking(self) -> None:
        self.post_body["properties"]["nickname"] = {"type": "string"}
        self.user["properties"]["created_at"] = {"type": "string"}
        result = diff_openapi(BASE, self.candidate)
        self.assertFalse(result.has_breaking_changes)
        self.assertIn(
            ("/users", "post", "requestBody.application/json.nickname",
             "optional_field_added", False),
            _kinds(result),
        )
        self.assertIn(
            ("/users/{id}", "get", "responses.200.application/json.created_at",
             "field_added", False),
            _kinds(result),
        )

    def test_narrowed_enum_is_breaking_and_widened_is_not(self) -> None:
        self.post_body["properties"]["role"]["enum"] = ["admin", "member", "owner"]
        result = diff_openapi(BASE, self.candidate)
        location = "requestBody.application/json.role"
        self.assertEqual(
            [(c.location, c.kind, c.breaking, c.message) for c in result.changes],
            [
                (location, "enum_narrowed", True, 'enum values removed: "guest"'),
                (location, "enum_widened", False, 'enum values added: "owner"'),
            ],
        )

    def test_removed_response_property_is_breaking(self) -> None:
        del self.user["properties"]["email"]
        result = diff_openapi(BASE, self.candidate)
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "get", "responses.200.application/json[].email",
                 "field_removed", True),
                ("/users", "post", "responses.201.application/json.email",
                 "field_removed", True),
                ("/users/{id}", "get", "responses.200.application/json.email",
                 "field_removed", True),
            ],
        )

    def test_nested_schema_diffs_are_reported_with_full_location(self) -> None:
        del self.user["properties"]["profile"]["properties"]["avatar"]
        self.post_body["properties"]["address"]["properties"]["zip"] = {"type": "string"}
        self.post_body["properties"]["address"]["required"] = ["city"]
        result = diff_openapi(BASE, self.candidate)
        kinds = _kinds(result)
        self.assertIn(
            ("/users/{id}", "get", "responses.200.application/json.profile.avatar",
             "field_removed", True),
            kinds,
        )
        self.assertIn(
            ("/users", "post", "requestBody.application/json.address.city",
             "field_became_required", True),
            kinds,
        )
        self.assertIn(
            ("/users", "post", "requestBody.application/json.address.zip",
             "optional_field_added", False),
            kinds,
        )

    def test_type_change_is_breaking(self) -> None:
        self.user["properties"]["id"]["type"] = "integer"
        result = diff_openapi(BASE, self.candidate)
        self.assertTrue(all(c.kind == "type_changed" and c.breaking for c in result.changes))
        self.assertEqual(len(result.changes), 3)

    def test_changes_are_sorted_deterministically(self) -> None:
        del self.paths["/health"]
        self.paths["/users"]["get"]["parameters"][0]["required"] = True
        self.paths["/users/{id}"]["delete"]["responses"] = {}
        self.paths["/aardvark"] = {"get": {}}
        first = diff_openapi(BASE, self.candidate)
        second = diff_openapi(copy.deepcopy(BASE), copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes, key=Change.sort_key))
        self.assertEqual(
            [(c.path, c.method) for c in first.changes],
            [("/aardvark", ""), ("/health", ""), ("/users", "get"), ("/users/{id}", "delete")],
        )

    def test_recursive_schema_terminates(self) -> None:
        node = {
            "type": "object",
            "properties": {"child": {"$ref": "#/components/schemas/Node"}},
        }
        spec = _spec(
            {"/tree": {"get": {"responses": {"200": _json_body({"$ref": "#/components/schemas/Node"})}}}},
            components={"schemas": {"Node": node}},
        )
        self.assertEqual(diff_openapi(spec, copy.deepcopy(spec)).changes, ())

    def test_rejects_non_mapping_documents(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi(BASE, ["not", "a", "spec"])


if __name__ == "__main__":
    unittest.main()
