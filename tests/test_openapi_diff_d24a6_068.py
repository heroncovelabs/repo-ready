import copy
import unittest

from repo_ready.openapi_diff_d24a6_068 import diff_openapi


def _base_spec() -> dict:
    return {
        "openapi": "3.0.3",
        "paths": {
            "/pets": {
                "get": {
                    "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                    "responses": {
                        "200": {
                            "content": {
                                "application/json": {
                                    "schema": {"type": "array", "items": {"$ref": "#/components/schemas/Pet"}}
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
                                        "status": {"type": "string", "enum": ["available", "sold"]},
                                        "owner": {
                                            "type": "object",
                                            "properties": {"email": {"type": "string"}},
                                        },
                                    },
                                }
                            }
                        },
                    },
                    "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
                },
            },
            "/pets/{id}": {
                "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
                "delete": {"responses": {"204": {"description": "gone"}}},
            },
        },
        "components": {
            "schemas": {
                "Pet": {
                    "type": "object",
                    "required": ["id"],
                    "properties": {"id": {"type": "string"}, "tag": {"type": "string"}},
                }
            }
        },
    }


def _post_schema(spec: dict) -> dict:
    return spec["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"]


def _kinds(result) -> list[tuple[str, str, str, bool]]:
    return [(c.method, c.location, c.kind, c.breaking) for c in result.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_specs(self) -> None:
        result = diff_openapi(_base_spec(), _base_spec())
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi(_base_spec(), [])


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_method_is_breaking(self) -> None:
        candidate = _base_spec()
        del candidate["paths"]["/pets"]["post"]
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(_kinds(result), [("POST", "", "endpoint_removed", True)])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_path_reports_every_operation(self) -> None:
        candidate = _base_spec()
        del candidate["paths"]["/pets"]
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            [(c.path, c.method, c.kind) for c in result.changes],
            [("/pets", "GET", "endpoint_removed"), ("/pets", "POST", "endpoint_removed")],
        )

    def test_removed_response_status_is_breaking(self) -> None:
        candidate = _base_spec()
        del candidate["paths"]["/pets"]["post"]["responses"]["400"]
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(_kinds(result), [("POST", "responses.400", "response_removed", True)])

    def test_removed_response_property_is_breaking(self) -> None:
        candidate = _base_spec()
        del candidate["components"]["schemas"]["Pet"]["properties"]["tag"]
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(result),
            [("GET", "responses.200.application/json#/items/properties/tag", "property_removed", True)],
        )

    def test_narrowed_enum_is_breaking(self) -> None:
        candidate = _base_spec()
        _post_schema(candidate)["properties"]["status"]["enum"] = ["available"]
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(result),
            [("POST", "request.body.application/json#/properties/status", "enum_narrowed", True)],
        )


class TestRequiredChanges(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self) -> None:
        candidate = _base_spec()
        candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "X-Tenant", "in": "header", "required": True, "schema": {"type": "string"}}
        )
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(_kinds(result), [("GET", "parameters.header.X-Tenant", "parameter_added_required", True)])

    def test_parameter_becoming_required_is_breaking(self) -> None:
        candidate = _base_spec()
        candidate["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(_kinds(result), [("GET", "parameters.query.limit", "parameter_became_required", True)])

    def test_new_required_request_field_is_breaking(self) -> None:
        candidate = _base_spec()
        schema = _post_schema(candidate)
        schema["properties"]["age"] = {"type": "integer"}
        schema["required"].append("age")
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(result),
            [("POST", "request.body.application/json#/properties/age", "property_added_required", True)],
        )

    def test_existing_request_field_becoming_required_is_breaking(self) -> None:
        candidate = _base_spec()
        _post_schema(candidate)["required"].append("status")
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(result),
            [("POST", "request.body.application/json#/properties/status", "property_became_required", True)],
        )


class TestAdditiveChanges(unittest.TestCase):
    def test_optional_request_field_is_non_breaking(self) -> None:
        candidate = _base_spec()
        _post_schema(candidate)["properties"]["nickname"] = {"type": "string"}
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(result),
            [("POST", "request.body.application/json#/properties/nickname", "property_added_optional", False)],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_optional_parameter_endpoint_and_response_are_non_breaking(self) -> None:
        candidate = _base_spec()
        candidate["paths"]["/pets"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        candidate["paths"]["/pets"]["get"]["responses"]["404"] = {"description": "missing"}
        candidate["paths"]["/pets/{id}"]["get"] = {"responses": {"200": {"description": "ok"}}}
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            [(c.path, *k) for c, k in zip(result.changes, _kinds(result))],
            [
                ("/pets", "GET", "parameters.query.offset", "parameter_added_optional", False),
                ("/pets", "GET", "responses.404", "response_added", False),
                ("/pets/{id}", "GET", "", "endpoint_added", False),
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_optional_response_property_is_non_breaking(self) -> None:
        candidate = _base_spec()
        candidate["components"]["schemas"]["Pet"]["properties"]["color"] = {"type": "string"}
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(result),
            [("GET", "responses.200.application/json#/items/properties/color", "property_added_optional", False)],
        )


class TestNestedSchemas(unittest.TestCase):
    def test_nested_required_field_is_breaking(self) -> None:
        candidate = _base_spec()
        owner = _post_schema(candidate)["properties"]["owner"]
        owner["properties"]["phone"] = {"type": "string"}
        owner["required"] = ["phone"]
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "POST",
                    "request.body.application/json#/properties/owner/properties/phone",
                    "property_added_required",
                    True,
                )
            ],
        )

    def test_nested_type_change_and_removal(self) -> None:
        candidate = _base_spec()
        owner = _post_schema(candidate)["properties"]["owner"]
        owner["properties"] = {"email": {"type": "integer"}}
        _post_schema(candidate)["properties"].pop("name")
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("POST", "request.body.application/json#/properties/name", "property_removed", True),
                ("POST", "request.body.application/json#/properties/owner/properties/email", "type_changed", True),
            ],
        )

    def test_cyclic_refs_terminate(self) -> None:
        base = _base_spec()
        base["components"]["schemas"]["Pet"]["properties"]["parent"] = {"$ref": "#/components/schemas/Pet"}
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Pet"]["properties"]["tag"]["type"] = "integer"
        result = diff_openapi(base, candidate)
        self.assertIn("type_changed", [c.kind for c in result.changes])


class TestDeterminism(unittest.TestCase):
    def test_changes_are_sorted_and_stable(self) -> None:
        candidate = _base_spec()
        del candidate["paths"]["/pets/{id}"]
        _post_schema(candidate)["properties"]["status"]["enum"] = ["sold", "available", "pending"]
        candidate["paths"]["/pets"]["get"]["parameters"] = []
        first = diff_openapi(_base_spec(), candidate)
        reordered = copy.deepcopy(candidate)
        reordered["paths"] = dict(reversed(list(reordered["paths"].items())))
        second = diff_openapi(_base_spec(), reordered)
        self.assertEqual(first, second)
        keys = [(c.path, c.method, c.location, c.kind) for c in first.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertTrue(first.has_breaking_changes)
        self.assertIs(first.to_dict()["has_breaking_changes"], True)
        self.assertEqual(
            [c.kind for c in first.changes],
            ["parameter_removed", "enum_widened", "endpoint_removed"],
        )


if __name__ == "__main__":
    unittest.main()
