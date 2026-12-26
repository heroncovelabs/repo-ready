import copy
import unittest

from repo_ready.openapi_diff_d25o6a_189 import ChangeRecord, diff_openapi


def _base_spec() -> dict:
    return {
        "openapi": "3.0.3",
        "paths": {
            "/pets": {
                "get": {
                    "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                    "responses": {
                        "200": {
                            "description": "ok",
                            "content": {
                                "application/json": {
                                    "schema": {"type": "array", "items": {"$ref": "#/components/schemas/Pet"}}
                                }
                            },
                        }
                    },
                },
                "post": {
                    "requestBody": {
                        "required": True,
                        "content": {"application/json": {"schema": {"$ref": "#/components/schemas/NewPet"}}},
                    },
                    "responses": {"201": {"description": "created"}},
                },
            },
            "/pets/{id}": {
                "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
                "delete": {"responses": {"204": {"description": "deleted"}}},
            },
        },
        "components": {
            "schemas": {
                "Pet": {
                    "type": "object",
                    "required": ["id"],
                    "properties": {
                        "id": {"type": "string"},
                        "status": {"type": "string", "enum": ["available", "sold"]},
                        "owner": {
                            "type": "object",
                            "properties": {"name": {"type": "string"}, "email": {"type": "string"}},
                        },
                    },
                },
                "NewPet": {
                    "type": "object",
                    "required": ["name"],
                    "properties": {
                        "name": {"type": "string"},
                        "kind": {"type": "string", "enum": ["cat", "dog", "bird"]},
                        "owner": {"type": "object", "properties": {"name": {"type": "string"}}},
                    },
                },
            }
        },
    }


def _kinds(result) -> list[tuple[str, str, str, str]]:
    return [(c.path, c.method, c.location, c.kind) for c in result.changes]


class TestOpenApiDiff(unittest.TestCase):
    def setUp(self) -> None:
        self.base = _base_spec()
        self.candidate = copy.deepcopy(self.base)

    def test_identical_documents_have_no_changes(self) -> None:
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_removed_path_and_operation_are_breaking(self) -> None:
        del self.candidate["paths"]["/pets/{id}"]
        del self.candidate["paths"]["/pets"]["post"]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [("/pets", "POST", "", "operation_removed"), ("/pets/{id}", "", "", "path_removed")],
        )
        self.assertTrue(all(change.breaking for change in result.changes))
        self.assertTrue(result.has_breaking_changes)

    def test_added_path_and_operation_are_non_breaking(self) -> None:
        self.candidate["paths"]["/owners"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        self.candidate["paths"]["/pets/{id}"]["get"] = {"responses": {"200": {"description": "ok"}}}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [("/owners", "", "", "path_added"), ("/pets/{id}", "GET", "", "operation_added")],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_removed_response_status_is_breaking(self) -> None:
        self.candidate["paths"]["/pets/{id}"]["delete"]["responses"] = {"200": {"description": "ok"}}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.location, c.kind, c.breaking) for c in result.changes],
            [
                ("responses.200", "response_status_added", False),
                ("responses.204", "response_status_removed", True),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_newly_required_parameters_are_breaking(self) -> None:
        params = self.candidate["paths"]["/pets"]["get"]["parameters"]
        params[0]["required"] = True
        params.append({"name": "X-Tenant", "in": "header", "required": True, "schema": {"type": "string"}})
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.location, c.kind, c.breaking) for c in result.changes],
            [
                ("parameters.header.X-Tenant", "required_parameter_added", True),
                ("parameters.query.limit", "parameter_became_required", True),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_optional_parameter_and_path_level_parameter_override(self) -> None:
        get = self.candidate["paths"]["/pets"]["get"]
        get["parameters"].append({"name": "offset", "in": "query", "schema": {"type": "integer"}})
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(_kinds(result), [("/pets", "GET", "parameters.query.offset", "optional_parameter_added")])
        self.assertFalse(result.has_breaking_changes)

        removed = copy.deepcopy(self.base)
        del removed["paths"]["/pets/{id}"]["parameters"]
        result = diff_openapi(self.base, removed)
        self.assertEqual(_kinds(result), [("/pets/{id}", "DELETE", "parameters.path.id", "parameter_removed")])

    def test_additive_optional_fields_are_non_breaking(self) -> None:
        schemas = self.candidate["components"]["schemas"]
        schemas["NewPet"]["properties"]["nickname"] = {"type": "string"}
        schemas["Pet"]["properties"]["age"] = {"type": "integer"}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/pets", "GET", "responses.200.application/json[].age", "response_property_added"),
                ("/pets", "POST", "requestBody.application/json.nickname", "request_optional_field_added"),
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self) -> None:
        new_pet = self.candidate["components"]["schemas"]["NewPet"]
        new_pet["required"] = ["name", "kind", "tag"]
        new_pet["properties"]["tag"] = {"type": "string"}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.location, c.kind, c.breaking) for c in result.changes],
            [
                ("requestBody.application/json.kind", "request_field_became_required", True),
                ("requestBody.application/json.tag", "request_required_field_added", True),
            ],
        )

    def test_narrowed_request_enum_is_breaking_and_widened_is_not(self) -> None:
        kind = self.candidate["components"]["schemas"]["NewPet"]["properties"]["kind"]
        kind["enum"] = ["cat", "dog", "fish"]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.kind, c.breaking) for c in result.changes],
            [("request_enum_narrowed", True), ("request_enum_widened", False)],
        )
        self.assertIn('"bird"', result.changes[0].message)

    def test_response_enum_widening_is_breaking_and_narrowing_is_not(self) -> None:
        status = self.candidate["components"]["schemas"]["Pet"]["properties"]["status"]
        status["enum"] = ["available", "pending"]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.kind, c.breaking) for c in result.changes],
            [("response_enum_narrowed", False), ("response_enum_widened", True)],
        )

    def test_nested_schema_diffs(self) -> None:
        schemas = self.candidate["components"]["schemas"]
        del schemas["Pet"]["properties"]["owner"]["properties"]["email"]
        owner = schemas["NewPet"]["properties"]["owner"]
        owner["required"] = ["name"]
        owner["properties"]["name"]["type"] = "integer"
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.method, c.location, c.kind, c.breaking) for c in result.changes],
            [
                ("GET", "responses.200.application/json[].owner.email", "response_property_removed", True),
                ("POST", "requestBody.application/json.owner.name", "request_field_became_required", True),
                ("POST", "requestBody.application/json.owner.name", "type_changed", True),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_request_body_and_media_type_changes(self) -> None:
        body = self.candidate["paths"]["/pets"]["post"]["requestBody"]
        body["content"] = {"application/xml": body["content"]["application/json"]}
        delete = self.candidate["paths"]["/pets/{id}"]["delete"]
        delete["requestBody"] = {"required": True, "content": {"application/json": {"schema": {}}}}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.method, c.location, c.kind, c.breaking) for c in result.changes],
            [
                ("POST", "requestBody.application/json", "request_media_type_removed", True),
                ("POST", "requestBody.application/xml", "request_media_type_added", False),
                ("DELETE", "requestBody", "request_body_became_required", True),
                ("DELETE", "requestBody.application/json", "request_media_type_added", False),
            ],
        )

    def test_recursive_refs_terminate(self) -> None:
        for spec in (self.base, self.candidate):
            pet = spec["components"]["schemas"]["Pet"]
            pet["properties"]["parent"] = {"$ref": "#/components/schemas/Pet"}
        self.candidate["components"]["schemas"]["Pet"]["properties"]["age"] = {"type": "integer"}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [("/pets", "GET", "responses.200.application/json[].age", "response_property_added")],
        )

    def test_changes_are_sorted_and_deterministic(self) -> None:
        del self.candidate["paths"]["/pets/{id}"]
        self.candidate["paths"]["/a"] = {"get": {"responses": {}}}
        self.candidate["components"]["schemas"]["NewPet"]["properties"]["zeta"] = {"type": "string"}
        first = diff_openapi(self.base, self.candidate)
        second = diff_openapi(copy.deepcopy(self.base), copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertIsInstance(first.changes[0], ChangeRecord)
        self.assertEqual(first.changes[0].path, "/a")
        self.assertIs(first.to_dict()["has_breaking_changes"], True)

    def test_rejects_non_mapping_documents(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], {})


if __name__ == "__main__":
    unittest.main()
