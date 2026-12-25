import copy
import unittest

from repo_ready.openapi_diff_d25o5_102 import ApiChange, diff_openapi


def _base_spec() -> dict:
    return {
        "openapi": "3.0.3",
        "paths": {
            "/pets": {
                "parameters": [{"name": "tenant", "in": "header", "schema": {"type": "string"}}],
                "get": {
                    "parameters": [
                        {"name": "limit", "in": "query", "schema": {"type": "integer"}},
                        {"$ref": "#/components/parameters/Status"},
                    ],
                    "responses": {
                        "200": {
                            "description": "ok",
                            "content": {
                                "application/json": {
                                    "schema": {"type": "array", "items": {"$ref": "#/components/schemas/Pet"}}
                                }
                            },
                        },
                        "404": {"description": "missing"},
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
                "delete": {
                    "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
                    "responses": {"204": {"description": "deleted"}},
                }
            },
        },
        "components": {
            "parameters": {
                "Status": {"name": "status", "in": "query", "schema": {"enum": ["available", "sold"]}},
            },
            "schemas": {
                "Pet": {
                    "type": "object",
                    "required": ["id"],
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
                        "owner": {"type": "object", "properties": {"email": {"type": "string"}}},
                    },
                },
            },
        },
    }


def _kinds(report) -> set[tuple[str, str, str, bool]]:
    return {(c.method, c.location, c.kind, c.breaking) for c in report.changes}


class TestOpenApiDiff(unittest.TestCase):
    def setUp(self) -> None:
        self.base = _base_spec()
        self.candidate = copy.deepcopy(self.base)
        self.schemas = self.candidate["components"]["schemas"]

    def test_identical_specs_have_no_changes(self) -> None:
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_path_and_method_are_breaking(self) -> None:
        del self.candidate["paths"]["/pets/{id}"]
        del self.candidate["paths"]["/pets"]["post"]
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.path, c.method, c.kind, c.breaking) for c in report.changes],
            [("/pets", "POST", "endpoint_removed", True), ("/pets/{id}", "DELETE", "endpoint_removed", True)],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_added_endpoint_and_response_are_not_breaking(self) -> None:
        self.candidate["paths"]["/pets/{id}"]["get"] = {"responses": {"200": {"description": "ok"}}}
        self.candidate["paths"]["/pets"]["post"]["responses"]["409"] = {"description": "conflict"}
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(report),
            {("POST", "responses.409", "response_added", False), ("GET", "", "endpoint_added", False)},
        )
        self.assertFalse(report.has_breaking_changes)

    def test_removed_response_status_is_breaking(self) -> None:
        del self.candidate["paths"]["/pets"]["get"]["responses"]["404"]
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(_kinds(report), {("GET", "responses.404", "response_removed", True)})

    def test_removed_parameter_is_breaking(self) -> None:
        self.candidate["paths"]["/pets"]["parameters"] = []
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(report),
            {
                ("GET", "parameters.header.tenant", "parameter_removed", True),
                ("POST", "parameters.header.tenant", "parameter_removed", True),
            },
        )

    def test_newly_required_parameters_are_breaking(self) -> None:
        get = self.candidate["paths"]["/pets"]["get"]
        get["parameters"][0]["required"] = True
        get["parameters"].append({"name": "sort", "in": "query", "required": True})
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(report),
            {
                ("GET", "parameters.query.limit", "parameter_became_required", True),
                ("GET", "parameters.query.sort", "required_parameter_added", True),
            },
        )
        self.assertTrue(report.has_breaking_changes)

    def test_operation_parameter_overrides_path_parameter(self) -> None:
        self.candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(_kinds(report), {("GET", "parameters.header.tenant", "parameter_became_required", True)})

    def test_additive_optional_fields_are_not_breaking(self) -> None:
        self.candidate["paths"]["/pets"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        self.schemas["NewPet"]["properties"]["nickname"] = {"type": "string"}
        self.schemas["Pet"]["properties"]["age"] = {"type": "integer"}
        self.schemas["Pet"]["required"].append("age")
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(report),
            {
                ("GET", "parameters.query.offset", "parameter_added", False),
                ("POST", "request.application/json.nickname", "property_added", False),
                ("GET", "responses.200.application/json[].age", "property_added", False),
            },
        )
        self.assertFalse(report.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self) -> None:
        self.schemas["NewPet"]["properties"]["species"] = {"type": "string"}
        self.schemas["NewPet"]["required"] += ["species", "kind"]
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(report),
            {
                ("POST", "request.application/json.species", "required_property_added", True),
                ("POST", "request.application/json.kind", "property_became_required", True),
            },
        )

    def test_request_body_becoming_required_is_breaking(self) -> None:
        self.candidate["paths"]["/pets/{id}"]["delete"]["requestBody"] = {
            "required": True,
            "content": {"application/json": {"schema": {"type": "object"}}},
        }
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(_kinds(report), {("DELETE", "request", "required_request_body_added", True)})

    def test_narrowed_enum_is_breaking_and_widened_request_enum_is_not(self) -> None:
        self.schemas["NewPet"]["properties"]["kind"]["enum"] = ["cat", "dog", "fish"]
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(report),
            {
                ("POST", "request.application/json.kind", "enum_narrowed", True),
                ("POST", "request.application/json.kind", "enum_widened", False),
            },
        )
        narrowed = report.breaking_changes[0]
        self.assertIn('"bird"', narrowed.message)

    def test_narrowed_parameter_enum_is_breaking(self) -> None:
        self.candidate["components"]["parameters"]["Status"]["schema"]["enum"] = ["available"]
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(_kinds(report), {("GET", "parameters.query.status", "enum_narrowed", True)})

    def test_removed_nested_response_property_is_breaking(self) -> None:
        del self.schemas["Pet"]["properties"]["owner"]["properties"]["phone"]
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(report),
            {("GET", "responses.200.application/json[].owner.phone", "property_removed", True)},
        )
        self.assertTrue(report.has_breaking_changes)

    def test_nested_request_schema_diffs(self) -> None:
        owner = self.schemas["NewPet"]["properties"]["owner"]
        owner["properties"]["email"]["type"] = "integer"
        owner["properties"]["address"] = {
            "type": "object",
            "required": ["city"],
            "properties": {"city": {"type": "string"}},
        }
        owner["required"] = ["address"]
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(report),
            {
                ("POST", "request.application/json.owner.address", "required_property_added", True),
                ("POST", "request.application/json.owner.email", "type_changed", True),
            },
        )

    def test_response_property_becoming_optional_is_breaking(self) -> None:
        self.schemas["Pet"]["required"] = []
        report = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(report),
            {("GET", "responses.200.application/json[].id", "property_became_optional", True)},
        )

    def test_recursive_refs_terminate(self) -> None:
        node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        self.base["components"]["schemas"]["Node"] = node
        self.base["paths"]["/pets"]["post"]["responses"]["201"]["content"] = {
            "application/json": {"schema": {"$ref": "#/components/schemas/Node"}}
        }
        candidate = copy.deepcopy(self.base)
        candidate["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        report = diff_openapi(self.base, candidate)
        self.assertEqual(_kinds(report), {("POST", "responses.201.application/json.label", "property_added", False)})

    def test_changes_are_sorted_and_deterministic(self) -> None:
        del self.candidate["paths"]["/pets/{id}"]
        del self.candidate["paths"]["/pets"]["get"]["responses"]["404"]
        self.schemas["NewPet"]["properties"]["nickname"] = {"type": "string"}
        self.candidate["paths"]["/pets"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        first = diff_openapi(self.base, self.candidate)
        second = diff_openapi(copy.deepcopy(self.base), copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertEqual(
            [(c.path, c.method, c.location) for c in first.changes],
            [
                ("/pets", "GET", "parameters.query.offset"),
                ("/pets", "GET", "responses.404"),
                ("/pets", "POST", "request.application/json.nickname"),
                ("/pets/{id}", "DELETE", ""),
            ],
        )
        payload = first.to_dict()
        self.assertTrue(payload["has_breaking_changes"])
        self.assertEqual(payload["changes"][0]["kind"], "parameter_added")

    def test_rejects_non_mapping_specs(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], {})

    def test_change_records_are_frozen(self) -> None:
        change = ApiChange("/a", "GET", "", "endpoint_added", False, "added")
        with self.assertRaises(AttributeError):
            change.kind = "other"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
