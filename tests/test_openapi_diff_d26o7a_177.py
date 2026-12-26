import copy
import unittest

from repo_ready.openapi_diff_d26o7a_177 import ChangeRecord, OpenApiDiff, compare_openapi


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _json(schema):
    return {"content": {"application/json": {"schema": schema}}}


BASE = _spec(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query"}],
                "responses": {
                    "200": _json(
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
                    "404": {"description": "missing"},
                },
            },
            "post": {
                "requestBody": {
                    "required": True,
                    **_json(
                        {
                            "type": "object",
                            "required": ["name"],
                            "properties": {
                                "name": {"type": "string"},
                                "role": {"type": "string", "enum": ["admin", "user", "guest"]},
                                "address": {
                                    "type": "object",
                                    "properties": {"city": {"type": "string"}},
                                },
                            },
                        }
                    ),
                },
                "responses": {"201": {"description": "created"}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": {"description": "ok"}}},
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
        "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
    }
)


def _candidate():
    return copy.deepcopy(BASE)


def _post_schema(spec):
    return spec["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]


def _summary(diff):
    return [(c.path, c.method, c.location, c.kind, c.breaking) for c in diff.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self) -> None:
        diff = compare_openapi(BASE, _candidate())
        self.assertEqual(diff, OpenApiDiff((), False))

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi(BASE, "not a spec")


class TestEndpoints(unittest.TestCase):
    def test_removed_path_is_breaking(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/health"]
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(_summary(diff), [("/health", "", "", "endpoint_removed", True)])
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_method_is_breaking(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]["delete"]
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(_summary(diff), [("/users/{id}", "delete", "", "operation_removed", True)])

    def test_added_path_and_method_are_not_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/teams"] = {"get": {}}
        candidate["paths"]["/health"]["head"] = {}
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff),
            [
                ("/health", "head", "", "operation_added", False),
                ("/teams", "", "", "endpoint_added", False),
            ],
        )
        self.assertFalse(diff.has_breaking_changes)


class TestParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff),
            [("/users", "get", "parameters.header.tenant", "required_parameter_added", True)],
        )

    def test_optional_parameter_made_required_is_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff),
            [("/users", "get", "parameters.query.limit", "required_parameter_added", True)],
        )
        self.assertIn("became required", diff.changes[0].message)

    def test_optional_parameter_added_is_not_breaking(self) -> None:
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "sort", "in": "query"})
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff),
            [("/users", "get", "parameters.query.sort", "optional_parameter_added", False)],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_parameter_behind_ref_made_required_is_breaking(self) -> None:
        base = _spec(
            {"/a": {"get": {"parameters": [{"$ref": "#/components/parameters/Q"}]}}},
            components={"parameters": {"Q": {"name": "q", "in": "query"}}},
        )
        candidate = copy.deepcopy(base)
        candidate["components"]["parameters"]["Q"]["required"] = True
        diff = compare_openapi(base, candidate)
        self.assertEqual(
            _summary(diff), [("/a", "get", "parameters.query.q", "required_parameter_added", True)]
        )


class TestRequestSchema(unittest.TestCase):
    def test_new_required_field_is_breaking(self) -> None:
        candidate = _candidate()
        schema = _post_schema(candidate)
        schema["properties"]["age"] = {"type": "integer"}
        schema["required"].append("age")
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff),
            [
                (
                    "/users", "post", "requestBody.application/json.age",
                    "required_request_field_added", True,
                )
            ],
        )

    def test_existing_field_made_required_is_breaking(self) -> None:
        candidate = _candidate()
        _post_schema(candidate)["required"].append("role")
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            [c.kind for c in diff.changes], ["required_request_field_added"]
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_additive_optional_field_is_not_breaking(self) -> None:
        candidate = _candidate()
        _post_schema(candidate)["properties"]["nickname"] = {"type": "string"}
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff),
            [
                (
                    "/users", "post", "requestBody.application/json.nickname",
                    "optional_request_field_added", False,
                )
            ],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_narrowed_enum_is_breaking_and_widened_is_not(self) -> None:
        candidate = _candidate()
        _post_schema(candidate)["properties"]["role"]["enum"] = ["admin", "user", "owner"]
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff),
            [
                ("/users", "post", "requestBody.application/json.role", "enum_narrowed", True),
                ("/users", "post", "requestBody.application/json.role", "enum_widened", False),
            ],
        )
        self.assertIn("'guest'", diff.changes[0].message)

    def test_nested_required_field_is_breaking(self) -> None:
        candidate = _candidate()
        address = _post_schema(candidate)["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff),
            [
                (
                    "/users", "post", "requestBody.application/json.address.zip",
                    "required_request_field_added", True,
                )
            ],
        )

    def test_nested_type_change_is_breaking(self) -> None:
        candidate = _candidate()
        _post_schema(candidate)["properties"]["address"]["properties"]["city"] = {"type": "integer"}
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff),
            [("/users", "post", "requestBody.application/json.address.city", "type_changed", True)],
        )

    def test_request_body_made_required_is_breaking(self) -> None:
        base = _spec({"/a": {"post": {"requestBody": _json({"type": "object"})}}})
        candidate = copy.deepcopy(base)
        candidate["paths"]["/a"]["post"]["requestBody"]["required"] = True
        diff = compare_openapi(base, candidate)
        self.assertEqual(
            _summary(diff), [("/a", "post", "requestBody", "request_body_made_required", True)]
        )


class TestResponses(unittest.TestCase):
    def test_removed_status_code_is_breaking(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/users"]["get"]["responses"]["404"]
        candidate["paths"]["/users"]["get"]["responses"]["429"] = {"description": "slow down"}
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff),
            [
                ("/users", "get", "responses.404", "response_status_removed", True),
                ("/users", "get", "responses.429", "response_status_added", False),
            ],
        )

    def test_removed_nested_response_property_is_breaking(self) -> None:
        candidate = _candidate()
        items = candidate["paths"]["/users"]["get"]["responses"]["200"]["content"][
            "application/json"
        ]["schema"]["items"]
        del items["properties"]["email"]
        items["properties"]["created"] = {"type": "string"}
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _summary(diff),
            [
                (
                    "/users", "get", "responses.200.application/json[].created",
                    "response_property_added", False,
                ),
                (
                    "/users", "get", "responses.200.application/json[].email",
                    "response_property_removed", True,
                ),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_property_behind_ref(self) -> None:
        user = {"type": "object", "properties": {"id": {"type": "string"}, "name": {"type": "string"}}}
        base = _spec(
            {"/me": {"get": {"responses": {"200": _json({"$ref": "#/components/schemas/User"})}}}},
            components={"schemas": {"User": user}},
        )
        candidate = copy.deepcopy(base)
        del candidate["components"]["schemas"]["User"]["properties"]["name"]
        diff = compare_openapi(base, candidate)
        self.assertEqual(
            _summary(diff),
            [("/me", "get", "responses.200.application/json.name", "response_property_removed", True)],
        )

    def test_recursive_schema_terminates(self) -> None:
        node = {
            "type": "object",
            "properties": {"child": {"$ref": "#/components/schemas/Node"}},
        }
        base = _spec(
            {"/tree": {"get": {"responses": {"200": _json({"$ref": "#/components/schemas/Node"})}}}},
            components={"schemas": {"Node": node}},
        )
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        diff = compare_openapi(base, candidate)
        self.assertEqual(
            [c.location for c in diff.changes], ["responses.200.application/json.label"]
        )


class TestDeterminism(unittest.TestCase):
    def test_changes_are_sorted_and_independent_of_key_order(self) -> None:
        candidate = _candidate()
        del candidate["paths"]["/health"]
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        _post_schema(candidate)["properties"]["nickname"] = {"type": "string"}
        reordered = copy.deepcopy(candidate)
        reordered["paths"] = dict(reversed(list(reordered["paths"].items())))

        first = compare_openapi(BASE, candidate)
        second = compare_openapi(BASE, reordered)
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertTrue(all(isinstance(c, ChangeRecord) for c in first.changes))
        self.assertEqual(len(first.breaking_changes), 2)
        self.assertTrue(first.has_breaking_changes)


if __name__ == "__main__":
    unittest.main()
