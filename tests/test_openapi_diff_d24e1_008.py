import copy
import unittest

from repo_ready.openapi_diff_d24e1_008 import ApiChange, OpenApiDiff, diff_openapi

BASE = {
    "openapi": "3.0.3",
    "paths": {
        "/pets": {
            "parameters": [{"name": "X-Tenant", "in": "header", "required": False, "schema": {"type": "string"}}],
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
                    },
                },
            },
            "post": {
                "requestBody": {
                    "required": True,
                    "content": {"application/json": {"schema": {"$ref": "#/components/schemas/NewPet"}}},
                },
                "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
            },
        },
        "/pets/{id}": {
            "delete": {
                "parameters": [{"name": "id", "in": "path", "schema": {"type": "string"}}],
                "responses": {"204": {"description": "gone"}},
            },
        },
    },
    "components": {
        "schemas": {
            "Pet": {
                "type": "object",
                "required": ["id", "name"],
                "properties": {
                    "id": {"type": "string"},
                    "name": {"type": "string"},
                    "owner": {
                        "type": "object",
                        "properties": {"email": {"type": "string"}, "phone": {"type": "string"}},
                    },
                },
            },
            "NewPet": {
                "type": "object",
                "required": ["name"],
                "properties": {
                    "name": {"type": "string"},
                    "kind": {"type": "string", "enum": ["cat", "dog", "bird"]},
                    "address": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                },
            },
        },
    },
}


def _candidate():
    return copy.deepcopy(BASE)


def _records(diff):
    return [(c.path, c.method, c.location, c.kind, c.breaking) for c in diff.changes]


class TestOpenApiDiff(unittest.TestCase):
    def test_identical_documents_have_no_changes(self) -> None:
        diff = diff_openapi(BASE, _candidate())
        self.assertIsInstance(diff, OpenApiDiff)
        self.assertEqual(diff.changes, ())
        self.assertFalse(diff.has_breaking_changes)

    def test_removed_path_is_breaking(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/pets/{id}"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(_records(diff), [("/pets/{id}", "", "", "path_removed", True)])
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_method_is_breaking_and_added_method_is_not(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/pets"]["post"]
        candidate["paths"]["/pets/{id}"]["get"] = {"responses": {"200": {"description": "ok"}}}
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                ("/pets", "post", "", "method_removed", True),
                ("/pets/{id}", "get", "", "method_added", False),
            ],
        )

    def test_removed_response_status_is_breaking(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/pets"]["post"]["responses"]["400"]
        candidate["paths"]["/pets"]["post"]["responses"]["409"] = {"description": "conflict"}
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                ("/pets", "post", "responses[400]", "response_removed", True),
                ("/pets", "post", "responses[409]", "response_added", False),
            ],
        )

    def test_newly_required_parameters_are_breaking(self) -> None:
        candidate = _candidate()
        get = candidate["paths"]["/pets"]["get"]
        get["parameters"][0]["required"] = True
        get["parameters"].append({"name": "sort", "in": "query", "required": True})
        get["parameters"].append({"name": "page", "in": "query"})
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [
                ("/pets", "get", "parameters[query:limit]", "parameter_became_required", True),
                ("/pets", "get", "parameters[query:page]", "parameter_added", False),
                ("/pets", "get", "parameters[query:sort]", "parameter_added", True),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_operation_parameter_overrides_path_level_parameter(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "X-Tenant", "in": "header", "required": True}
        )
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("/pets", "get", "parameters[header:X-Tenant]", "parameter_became_required", True)],
        )

    def test_removed_parameter_is_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"] = []
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("/pets", "get", "parameters[query:limit]", "parameter_removed", True)],
        )

    def test_additive_optional_fields_are_not_breaking(self) -> None:
        candidate = _candidate()
        schemas = candidate["components"]["schemas"]
        schemas["NewPet"]["properties"]["nickname"] = {"type": "string"}
        schemas["Pet"]["properties"]["age"] = {"type": "integer"}
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [
                ("/pets", "get", "responses[200][application/json].items[].age", "property_added", False),
                ("/pets", "post", "requestBody[application/json].nickname", "property_added", False),
            ],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self) -> None:
        candidate = _candidate()
        new_pet = candidate["components"]["schemas"]["NewPet"]
        new_pet["properties"]["tag"] = {"type": "string"}
        new_pet["required"] = ["name", "kind", "tag"]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                ("/pets", "post", "requestBody[application/json].kind", "property_became_required", True),
                ("/pets", "post", "requestBody[application/json].tag", "property_added", True),
            ],
        )

    def test_narrowed_enum_is_breaking_and_widened_enum_is_not(self) -> None:
        candidate = _candidate()
        candidate["components"]["schemas"]["NewPet"]["properties"]["kind"]["enum"] = ["cat", "dog", "fish"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [
                ("/pets", "post", "requestBody[application/json].kind", "enum_narrowed", True),
                ("/pets", "post", "requestBody[application/json].kind", "enum_widened", False),
            ],
        )
        self.assertIn("['bird']", diff.changes[0].message)

    def test_removed_response_property_is_breaking(self) -> None:
        candidate = _candidate()
        del candidate["components"]["schemas"]["Pet"]["properties"]["name"]
        candidate["components"]["schemas"]["Pet"]["required"] = ["id"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [("/pets", "get", "responses[200][application/json].items[].name", "property_removed", True)],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_nested_schema_diffs(self) -> None:
        candidate = _candidate()
        schemas = candidate["components"]["schemas"]
        del schemas["Pet"]["properties"]["owner"]["properties"]["phone"]
        schemas["Pet"]["properties"]["owner"]["required"] = ["email"]
        schemas["NewPet"]["properties"]["address"]["properties"]["zip"] = {"type": "string"}
        schemas["NewPet"]["properties"]["address"]["properties"]["city"]["type"] = "integer"
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [
                (
                    "/pets", "get", "responses[200][application/json].items[].owner.email",
                    "property_became_required", False,
                ),
                ("/pets", "get", "responses[200][application/json].items[].owner.phone", "property_removed", True),
                ("/pets", "post", "requestBody[application/json].address.city", "type_changed", True),
                ("/pets", "post", "requestBody[application/json].address.zip", "property_added", False),
            ],
        )

    def test_response_property_becoming_optional_is_breaking(self) -> None:
        candidate = _candidate()
        candidate["components"]["schemas"]["Pet"]["required"] = ["id"]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("/pets", "get", "responses[200][application/json].items[].name", "property_became_optional", True)],
        )

    def test_request_body_and_media_type_changes(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/pets"]["post"]["requestBody"]["content"] = {
            "application/xml": {"schema": {"type": "object"}}
        }
        candidate["paths"]["/pets/{id}"]["delete"]["requestBody"] = {"content": {}}
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                ("/pets", "post", "requestBody[application/json]", "media_type_removed", True),
                ("/pets", "post", "requestBody[application/xml]", "media_type_added", False),
                ("/pets/{id}", "delete", "requestBody", "request_body_added", False),
            ],
        )

    def test_recursive_schemas_terminate(self) -> None:
        base = {
            "paths": {"/n": {"get": {"responses": {"200": {"content": {"application/json": {
                "schema": {"$ref": "#/components/schemas/Node"}}}}}}}},
            "components": {"schemas": {"Node": {
                "type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}}},
        }
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        self.assertEqual(
            _records(diff_openapi(base, candidate)),
            [("/n", "get", "responses[200][application/json].label", "property_added", False)],
        )

    def test_changes_are_sorted_and_deterministic(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/pets/{id}"]
        candidate["paths"]["/owners"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate["components"]["schemas"]["NewPet"]["properties"]["kind"]["enum"] = ["cat"]
        candidate["paths"]["/pets"]["get"]["parameters"].append({"name": "q", "in": "query", "required": True})
        first = diff_openapi(BASE, candidate)
        second = diff_openapi(copy.deepcopy(BASE), copy.deepcopy(candidate))
        self.assertEqual(first, second)
        keys = [(c.path, c.method, c.location, c.kind) for c in first.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(first.to_dict()["has_breaking_changes"], True)
        self.assertTrue(all(isinstance(c, ApiChange) for c in first.changes))

    def test_rejects_non_mapping_documents(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], BASE)


if __name__ == "__main__":
    unittest.main()
