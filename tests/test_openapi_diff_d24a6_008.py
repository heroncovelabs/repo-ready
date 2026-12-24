import copy
import unittest

from repo_ready.openapi_diff_d24a6_008 import ApiChange, OpenApiDiffReport, diff_openapi

BASE = {
    "openapi": "3.0.3",
    "paths": {
        "/pets": {
            "get": {
                "parameters": [
                    {"name": "limit", "in": "query", "schema": {"type": "integer"}},
                ],
                "responses": {
                    "200": {
                        "content": {
                            "application/json": {
                                "schema": {"type": "array", "items": {"$ref": "#/components/schemas/Pet"}},
                            },
                        },
                    },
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
                                    "kind": {"type": "string", "enum": ["cat", "dog", "bird"]},
                                    "owner": {
                                        "type": "object",
                                        "properties": {"email": {"type": "string"}},
                                    },
                                },
                            },
                        },
                    },
                },
                "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
            },
        },
        "/pets/{petId}": {
            "parameters": [{"name": "petId", "in": "path", "required": True, "schema": {"type": "string"}}],
            "get": {"responses": {"200": {"description": "ok"}}},
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
    },
    "components": {
        "schemas": {
            "Pet": {
                "type": "object",
                "required": ["id"],
                "properties": {
                    "id": {"type": "string"},
                    "name": {"type": "string"},
                    "tags": {"type": "array", "items": {"type": "object", "properties": {"label": {"type": "string"}}}},
                },
            },
        },
    },
}


def _candidate():
    return copy.deepcopy(BASE)


def _post_schema(spec):
    return spec["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"]


def _records(report):
    return [(c.kind, c.endpoint, c.location, c.breaking) for c in report.changes]


class TestIdentical(unittest.TestCase):
    def test_identical_documents_have_no_changes(self) -> None:
        report = diff_openapi(BASE, _candidate())
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/pets/{petId}"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("path_removed", "/pets/{petId}", "", True)])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_operation_is_breaking(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/pets/{petId}"]["delete"]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("operation_removed", "DELETE /pets/{petId}", "", True)],
        )

    def test_removed_response_status_is_breaking(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/pets"]["post"]["responses"]["400"]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("response_removed", "POST /pets", "responses.400", True)],
        )

    def test_removed_response_property_is_breaking(self) -> None:
        candidate = _candidate()
        del candidate["components"]["schemas"]["Pet"]["properties"]["name"]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("property_removed", "GET /pets", "responses.200.application/json.[].name", True)],
        )

    def test_removed_parameter_is_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"] = []
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("parameter_removed", "GET /pets", "parameters.query.limit", True)],
        )


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "species", "in": "query", "required": True, "schema": {"type": "string"}}
        )
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("parameter_added", "GET /pets", "parameters.query.species", True)])
        self.assertTrue(report.has_breaking_changes)

    def test_parameter_becoming_required_is_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("parameter_required_added", "GET /pets", "parameters.query.limit", True)],
        )

    def test_optional_parameter_is_not_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("parameter_added", "GET /pets", "parameters.query.offset", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_operation_parameter_overrides_path_parameter(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/pets/{petId}"]["get"]["parameters"] = [
            {"name": "petId", "in": "path", "required": True, "schema": {"type": "integer"}}
        ]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("type_changed", "GET /pets/{petId}", "parameters.path.petId", True)],
        )


class TestRequestSchema(unittest.TestCase):
    def test_additive_optional_field_is_not_breaking(self) -> None:
        candidate = _candidate()
        _post_schema(candidate)["properties"]["nickname"] = {"type": "string"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("property_added", "POST /pets", "requestBody.application/json.nickname", False)],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_new_required_field_is_breaking(self) -> None:
        candidate = _candidate()
        schema = _post_schema(candidate)
        schema["properties"]["age"] = {"type": "integer"}
        schema["required"].append("age")
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("property_added", "POST /pets", "requestBody.application/json.age", True)],
        )

    def test_existing_field_becoming_required_is_breaking(self) -> None:
        candidate = _candidate()
        _post_schema(candidate)["required"].append("kind")
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("required_added", "POST /pets", "requestBody.application/json.kind", True)],
        )

    def test_narrowed_enum_is_breaking_and_widened_is_not(self) -> None:
        narrowed = _candidate()
        _post_schema(narrowed)["properties"]["kind"]["enum"] = ["cat", "dog"]
        self.assertEqual(
            _records(diff_openapi(BASE, narrowed)),
            [("enum_narrowed", "POST /pets", "requestBody.application/json.kind", True)],
        )
        widened = _candidate()
        _post_schema(widened)["properties"]["kind"]["enum"].append("fish")
        self.assertEqual(
            _records(diff_openapi(BASE, widened)),
            [("enum_widened", "POST /pets", "requestBody.application/json.kind", False)],
        )

    def test_request_body_removed_is_breaking(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/pets"]["post"]["requestBody"]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("request_body_removed", "POST /pets", "requestBody", True)],
        )


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_field_made_required(self) -> None:
        candidate = _candidate()
        owner = _post_schema(candidate)["properties"]["owner"]
        owner["properties"]["phone"] = {"type": "string"}
        owner["required"] = ["phone"]
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("property_added", "POST /pets", "requestBody.application/json.owner.phone", True)],
        )

    def test_nested_array_item_property_removed_through_ref(self) -> None:
        candidate = _candidate()
        tags = candidate["components"]["schemas"]["Pet"]["properties"]["tags"]
        del tags["items"]["properties"]["label"]
        tags["items"]["properties"]["color"] = {"type": "string"}
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [
                ("property_added", "GET /pets", "responses.200.application/json.[].tags.[].color", False),
                ("property_removed", "GET /pets", "responses.200.application/json.[].tags.[].label", True),
            ],
        )

    def test_response_property_no_longer_required_is_breaking(self) -> None:
        candidate = _candidate()
        candidate["components"]["schemas"]["Pet"]["required"] = []
        self.assertEqual(
            _records(diff_openapi(BASE, candidate)),
            [("required_removed", "GET /pets", "responses.200.application/json.[].id", True)],
        )

    def test_recursive_ref_terminates(self) -> None:
        base = {
            "openapi": "3.1.0",
            "paths": {
                "/nodes": {
                    "get": {
                        "responses": {
                            "200": {"content": {"application/json": {"schema": {"$ref": "#/components/schemas/Node"}}}}
                        }
                    }
                }
            },
            "components": {
                "schemas": {
                    "Node": {
                        "type": "object",
                        "properties": {"child": {"$ref": "#/components/schemas/Node"}, "value": {"type": "string"}},
                    }
                }
            },
        }
        candidate = copy.deepcopy(base)
        del candidate["components"]["schemas"]["Node"]["properties"]["value"]
        self.assertEqual(
            _records(diff_openapi(base, candidate)),
            [("property_removed", "GET /nodes", "responses.200.application/json.value", True)],
        )


class TestAdditions(unittest.TestCase):
    def test_new_path_operation_and_status_are_not_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/owners"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate["paths"]["/pets/{petId}"]["patch"] = {"responses": {"200": {"description": "ok"}}}
        candidate["paths"]["/pets"]["post"]["responses"]["409"] = {"description": "conflict"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [
                ("path_added", "/owners", "", False),
                ("operation_added", "PATCH /pets/{petId}", "", False),
                ("response_added", "POST /pets", "responses.409", False),
            ],
        )
        self.assertFalse(report.has_breaking_changes)


class TestReport(unittest.TestCase):
    def test_changes_are_sorted_and_deterministic(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/pets/{petId}"]
        _post_schema(candidate)["properties"]["nickname"] = {"type": "string"}
        candidate["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        first = diff_openapi(BASE, candidate)
        second = diff_openapi(copy.deepcopy(BASE), copy.deepcopy(candidate))
        self.assertEqual(first, second)
        keys = [(c.endpoint, c.location, c.kind) for c in first.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertTrue(first.has_breaking_changes)
        self.assertEqual(len(first.breaking_changes), 2)

    def test_to_dict(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/pets/{petId}"]["delete"]
        data = diff_openapi(BASE, candidate).to_dict()
        self.assertEqual(
            data,
            {
                "changes": [
                    ApiChange(
                        "operation_removed", "DELETE /pets/{petId}", "", True, "DELETE /pets/{petId} was removed"
                    ).to_dict()
                ],
                "has_breaking_changes": True,
            },
        )

    def test_rejects_invalid_documents(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], BASE)
        with self.assertRaises(ValueError):
            diff_openapi(BASE, {"swagger": "2.0", "openapi": "2.0"})


if __name__ == "__main__":
    unittest.main()
