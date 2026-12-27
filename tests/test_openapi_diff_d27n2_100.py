import copy
import unittest

from repo_ready.openapi_diff_d27n2_100 import ChangeRecord, diff_openapi


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _json(schema):
    return {"content": {"application/json": {"schema": schema}}}


BASE = _spec(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                "responses": {
                    "200": _json(
                        {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {"id": {"type": "string"}, "name": {"type": "string"}},
                            },
                        }
                    ),
                },
            },
            "post": {
                "requestBody": _json({"$ref": "#/components/schemas/NewUser"}),
                "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": _json({"$ref": "#/components/schemas/User"})}},
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
        "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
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
                        "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
                    },
                },
            },
            "User": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "profile": {
                        "type": "object",
                        "properties": {"bio": {"type": "string"}, "avatar": {"type": "string"}},
                    },
                },
            },
        }
    },
)


def _summary(report):
    return [(c.kind, c.path, c.method, c.location, c.breaking) for c in report.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self) -> None:
        report = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_missing_paths(self) -> None:
        self.assertEqual(diff_openapi({}, {"paths": {}}).changes, ())

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi(BASE, ["not", "a", "spec"])


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("path_removed", "/health", None, "", True)])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]["delete"]
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [("method_removed", "/users/{id}", "delete", "", True)],
        )

    def test_removed_response_status(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [
                ("response_status_removed", "/users", "post", "responses.400", True),
                ("response_status_added", "/users", "post", "responses.409", False),
            ],
        )

    def test_removed_response_property(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"][
            "schema"
        ]["items"]["properties"]["name"]
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [("response_field_removed", "/users", "get", "responses.200.application/json[].name", True)],
        )


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(report),
            [("required_parameter_added", "/users", "get", "parameters.header.tenant", True)],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_optional_parameter_became_required(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [("parameter_became_required", "/users", "get", "parameters.query.limit", True)],
        )

    def test_new_optional_parameter_is_not_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(report),
            [("optional_parameter_added", "/users", "get", "parameters.query.offset", False)],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_path_level_parameters_are_inherited(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users/{id}"]["parameters"].append(
            {"name": "If-Match", "in": "header", "required": True}
        )
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [
                ("required_parameter_added", "/users/{id}", "get", "parameters.header.If-Match", True),
                ("required_parameter_added", "/users/{id}", "delete", "parameters.header.If-Match", True),
            ],
        )


class TestRequestSchemas(unittest.TestCase):
    def test_additive_optional_field_is_not_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["components"]["schemas"]["NewUser"]["properties"]["nickname"] = {"type": "string"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(report),
            [("request_field_added", "/users", "post", "requestBody.application/json.nickname", False)],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_new_required_field(self) -> None:
        candidate = copy.deepcopy(BASE)
        schema = candidate["components"]["schemas"]["NewUser"]
        schema["properties"]["email"] = {"type": "string"}
        schema["required"].append("email")
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [("required_request_field_added", "/users", "post", "requestBody.application/json.email", True)],
        )

    def test_existing_field_became_required(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["components"]["schemas"]["NewUser"]["required"].append("role")
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [("request_field_became_required", "/users", "post", "requestBody.application/json.role", True)],
        )

    def test_narrowed_enum_is_breaking_and_widened_is_not(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["components"]["schemas"]["NewUser"]["properties"]["role"]["enum"] = ["admin", "member", "owner"]
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [
                ("enum_narrowed", "/users", "post", "requestBody.application/json.role", True),
                ("enum_widened", "/users", "post", "requestBody.application/json.role", False),
            ],
        )


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_field_required(self) -> None:
        candidate = copy.deepcopy(BASE)
        address = candidate["components"]["schemas"]["NewUser"]["properties"]["address"]
        address["required"] = ["city"]
        address["properties"]["country"] = {"type": "string"}
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [
                ("request_field_became_required", "/users", "post", "requestBody.application/json.address.city", True),
                ("request_field_added", "/users", "post", "requestBody.application/json.address.country", False),
            ],
        )

    def test_nested_response_property_removed_and_added(self) -> None:
        candidate = copy.deepcopy(BASE)
        profile = candidate["components"]["schemas"]["User"]["properties"]["profile"]
        del profile["properties"]["avatar"]
        profile["properties"]["links"] = {"type": "array", "items": {"type": "string"}}
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [
                ("response_field_removed", "/users/{id}", "get", "responses.200.application/json.profile.avatar", True),
                ("response_field_added", "/users/{id}", "get", "responses.200.application/json.profile.links", False),
            ],
        )

    def test_recursive_schema_terminates(self) -> None:
        node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        base = _spec(
            {"/tree": {"get": {"responses": {"200": _json({"$ref": "#/components/schemas/Node"})}}}},
            components={"schemas": {"Node": node}},
        )
        self.assertEqual(diff_openapi(base, copy.deepcopy(base)).changes, ())


class TestReport(unittest.TestCase):
    def _candidate(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        candidate["paths"]["/teams"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate["paths"]["/users"]["patch"] = {"responses": {"200": {"description": "ok"}}}
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query", "required": True})
        return candidate

    def test_changes_are_sorted(self) -> None:
        self.assertEqual(
            _summary(diff_openapi(BASE, self._candidate())),
            [
                ("path_removed", "/health", None, "", True),
                ("path_added", "/teams", None, "", False),
                ("required_parameter_added", "/users", "get", "parameters.query.q", True),
                ("method_added", "/users", "patch", "", False),
            ],
        )

    def test_deterministic_regardless_of_key_order(self) -> None:
        candidate = self._candidate()
        reordered = dict(reversed(list(candidate["paths"].items())))
        candidate_reordered = {**candidate, "paths": reordered}
        self.assertEqual(diff_openapi(BASE, candidate).changes, diff_openapi(BASE, candidate_reordered).changes)

    def test_breaking_changes_and_to_dict(self) -> None:
        report = diff_openapi(BASE, self._candidate())
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual([c.kind for c in report.breaking_changes], ["path_removed", "required_parameter_added"])
        payload = report.to_dict()
        self.assertIs(payload["has_breaking_changes"], True)
        self.assertEqual(payload["changes"][0], report.changes[0].to_dict())
        self.assertIsInstance(report.changes[0], ChangeRecord)

    def test_rejects_remote_ref(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["post"]["requestBody"] = {"$ref": "other.yaml#/Body"}
        with self.assertRaises(ValueError):
            diff_openapi(BASE, candidate)


if __name__ == "__main__":
    unittest.main()
