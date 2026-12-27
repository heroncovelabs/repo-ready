import copy
import unittest

from repo_ready.openapi_diff_d27n2_064 import compare_openapi_specs

JSON = "application/json"


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "paths": paths, **extra}


def _body(schema, required=False):
    return {"required": required, "content": {JSON: {"schema": schema}}}


def _request(schema, required=False):
    return _spec({"/a": {"post": {"requestBody": _body(schema, required)}}})


def _response(schema, code="200"):
    return _spec({"/a": {"get": {"responses": {code: {"content": {JSON: {"schema": schema}}}}}}})


def _obj(properties, required=None):
    schema = {"type": "object", "properties": properties}
    if required is not None:
        schema["required"] = required
    return schema


def _summary(result):
    return [(c.kind, c.location, c.breaking) for c in result.changes]


class TestEndpoints(unittest.TestCase):
    def test_identical_and_empty(self) -> None:
        spec = _response(_obj({"id": {}}))
        for base, candidate in ((spec, copy.deepcopy(spec)), ({}, {})):
            result = compare_openapi_specs(base, candidate)
            self.assertEqual(result.changes, ())
            self.assertFalse(result.has_breaking_changes)

    def test_removed_path_and_method_are_breaking(self) -> None:
        base = _spec({"/b": {"get": {}}, "/a": {"delete": {}, "get": {}}})
        result = compare_openapi_specs(base, _spec({"/a": {"get": {}}}))
        self.assertEqual(
            [(c.kind, c.path, c.method, c.breaking) for c in result.changes],
            [
                ("endpoint_removed", "/a", "delete", True),
                ("endpoint_removed", "/b", "get", True),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_added_endpoint_is_not_breaking(self) -> None:
        result = compare_openapi_specs(_spec({}), _spec({"/a": {"get": {}}}))
        self.assertEqual(_summary(result), [("endpoint_added", "", False)])
        self.assertFalse(result.has_breaking_changes)

    def test_response_status_codes(self) -> None:
        base = _spec({"/a": {"get": {"responses": {200: {}, "404": {}}}}})
        candidate = _spec({"/a": {"get": {"responses": {"200": {}, "202": {}}}}})
        self.assertEqual(
            _summary(compare_openapi_specs(base, candidate)),
            [
                ("response_status_added", "response.202", False),
                ("response_status_removed", "response.404", True),
            ],
        )


class TestParameters(unittest.TestCase):
    def test_new_required_and_newly_required(self) -> None:
        base = _spec({"/a": {"get": {"parameters": [{"name": "q", "in": "query"}]}}})
        candidate = _spec({"/a": {
            "parameters": [{"$ref": "#/components/parameters/T"}],
            "get": {"parameters": [
                {"name": "q", "in": "query", "required": True},
                {"name": "o", "in": "query"},
            ]},
        }}, components={"parameters": {"T": {"name": "T", "in": "header", "required": True}}})
        self.assertEqual(
            _summary(compare_openapi_specs(base, candidate)),
            [
                ("parameter_required", "parameter.header.T", True),
                ("parameter_added", "parameter.query.o", False),
                ("parameter_required", "parameter.query.q", True),
            ],
        )

    def test_removed_parameter_and_header_case(self) -> None:
        base = _spec({"/a": {"get": {"parameters": [
            {"name": "X-Id", "in": "header", "required": True},
            {"name": "q", "in": "query"},
        ]}}})
        candidate = _spec({"/a": {"get": {"parameters": [
            {"name": "x-id", "in": "header", "required": True}
        ]}}})
        self.assertEqual(
            _summary(compare_openapi_specs(base, candidate)),
            [("parameter_removed", "parameter.query.q", False)],
        )

    def test_parameter_enum_narrowed(self) -> None:
        def spec(values):
            parameter = {"name": "s", "in": "query", "schema": {"enum": values}}
            return _spec({"/a": {"get": {"parameters": [parameter]}}})

        result = compare_openapi_specs(spec(["a", "b"]), spec(["a"]))
        self.assertEqual(_summary(result), [("enum_narrowed", "parameter.query.s", True)])
        self.assertEqual(result.changes[0].message, 'GET /a: parameter.query.s enum lost ["b"]')


class TestRequestSchemas(unittest.TestCase):
    prefix = f"request.{JSON}"

    def test_additive_optional_field_is_not_breaking(self) -> None:
        result = compare_openapi_specs(
            _request(_obj({})), _request(_obj({"n": _obj({"x": {}}, ["x"])}))
        )
        self.assertEqual(
            _summary(result), [("request_property_added", f"{self.prefix}.n", False)]
        )
        self.assertFalse(result.has_breaking_changes)

    def test_new_and_existing_fields_becoming_required(self) -> None:
        result = compare_openapi_specs(
            _request(_obj({"a": {}})), _request(_obj({"a": {}, "b": {}}, ["a", "b"]))
        )
        self.assertEqual(
            _summary(result),
            [
                ("request_property_required", f"{self.prefix}.a", True),
                ("request_property_required", f"{self.prefix}.b", True),
            ],
        )

    def test_nested_array_and_all_of(self) -> None:
        def schema(item):
            return _obj({"list": {"type": "array", "items": item}})

        base = _request(schema(_obj({"k": {"enum": [1, 2]}})))
        candidate = _request(schema({"allOf": [
            _obj({"k": {"enum": [1]}}), _obj({"z": {}}, ["z"]),
        ]}))
        self.assertEqual(
            _summary(compare_openapi_specs(base, candidate)),
            [
                ("enum_narrowed", f"{self.prefix}.list[].k", True),
                ("request_property_required", f"{self.prefix}.list[].z", True),
            ],
        )

    def test_enum_added_and_widened(self) -> None:
        narrowed = compare_openapi_specs(_request({}), _request({"enum": ["a"]}))
        self.assertEqual(_summary(narrowed), [("enum_narrowed", self.prefix, True)])
        widened = compare_openapi_specs(
            _request({"enum": ["a"]}), _request({"enum": ["a", "b"]})
        )
        self.assertEqual(_summary(widened), [("enum_widened", self.prefix, False)])

    def test_new_request_body(self) -> None:
        base = _spec({"/a": {"post": {}}})
        schema = _obj({"a": {}}, ["a"])
        optional = compare_openapi_specs(base, _request(schema))
        self.assertEqual(_summary(optional), [("request_body_added", "request", False)])
        required = compare_openapi_specs(base, _request(schema, required=True))
        self.assertEqual(
            _summary(required),
            [
                ("request_body_required", "request", True),
                ("request_property_required", f"{self.prefix}.a", True),
            ],
        )


class TestRefSiblings(unittest.TestCase):
    prefix = f"request.{JSON}"
    ref = {"$ref": "#/components/schemas/X"}

    def _diff(self, siblings, version, target=None):
        components = {"schemas": {"X": target or _obj({"a": {}})}}
        base = _request(self.ref)
        candidate = _request({**self.ref, **siblings})
        for spec in (base, candidate):
            spec.update(openapi=version, components=components)
        return compare_openapi_specs(base, candidate)

    def test_31_siblings_apply_with_the_reference(self) -> None:
        result = self._diff({"required": ["a"]}, "3.1.0")
        self.assertEqual(
            _summary(result), [("request_property_required", f"{self.prefix}.a", True)]
        )
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(
            _summary(self._diff({"enum": ["x"]}, "3.1.0")),
            [("enum_narrowed", self.prefix, True)],
        )

    def test_31_siblings_apply_along_a_reference_chain(self) -> None:
        def spec(siblings):
            result = _request(self.ref)
            result["openapi"] = "3.1.0"
            result["components"] = {"schemas": {
                "X": {"$ref": "#/components/schemas/Y", **siblings},
                "Y": _obj({"a": {}}),
            }}
            return result

        self.assertEqual(
            _summary(compare_openapi_specs(spec({}), spec({"required": ["a"]}))),
            [("request_property_required", f"{self.prefix}.a", True)],
        )

    def test_30_siblings_are_ignored(self) -> None:
        self.assertEqual(self._diff({"required": ["a"], "enum": ["x"]}, "3.0.3").changes, ())

    def test_31_circular_reference_still_raises(self) -> None:
        with self.assertRaises(ValueError):
            self._diff({}, "3.1.0", target=self.ref)


class TestResponseSchemas(unittest.TestCase):
    prefix = f"response.200.{JSON}"

    def test_nested_removed_and_added_properties(self) -> None:
        base = _response(_obj({"u": _obj({"id": {}, "name": {}})}))
        candidate = _response(_obj({"u": _obj({"id": {}, "age": {}}, ["age"])}))
        result = compare_openapi_specs(base, candidate)
        self.assertEqual(
            _summary(result),
            [
                ("response_property_added", f"{self.prefix}.u.age", False),
                ("response_property_removed", f"{self.prefix}.u.name", True),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_removed_schema_and_media_type(self) -> None:
        base = _response(_obj({"id": {}}))
        no_schema = _spec({"/a": {"get": {"responses": {"200": {"content": {JSON: {}}}}}}})
        self.assertEqual(
            _summary(compare_openapi_specs(base, no_schema)),
            [("response_property_removed", f"{self.prefix}.id", True)],
        )
        no_content = _spec({"/a": {"get": {"responses": {"200": {}}}}})
        self.assertEqual(
            _summary(compare_openapi_specs(base, no_content)),
            [("response_media_type_removed", self.prefix, True)],
        )

    def test_recursive_ref(self) -> None:
        def spec(properties):
            node = _obj({"next": {"$ref": "#/components/schemas/N"}, **properties})
            result = _response({"$ref": "#/components/schemas/N"})
            result["components"] = {"schemas": {"N": node}}
            return result

        self.assertEqual(
            _summary(compare_openapi_specs(spec({"v": {}}), spec({}))),
            [("response_property_removed", f"{self.prefix}.v", True)],
        )


class TestOutputAndErrors(unittest.TestCase):
    def test_deterministic_and_serialisable(self) -> None:
        base = _spec({"/b": {"get": {}}, "/a": {"get": {}}})
        reordered = _spec({"/a": {"get": {}}, "/b": {"get": {}}})
        result = compare_openapi_specs(base, _spec({}))
        self.assertEqual(result, compare_openapi_specs(reordered, _spec({})))
        self.assertEqual(result.to_dict()["has_breaking_changes"], True)
        self.assertEqual(result.to_dict()["changes"][0], {
            "kind": "endpoint_removed", "path": "/a", "method": "get", "location": "",
            "breaking": True, "message": "GET /a: endpoint was removed",
        })

    def test_non_mapping_raises_type_error(self) -> None:
        for base, candidate in (([], {}), ({}, None)):
            with self.assertRaises(TypeError):
                compare_openapi_specs(base, candidate)

    def test_malformed_documents_raise_value_error(self) -> None:
        for bad in (
            _spec([]),
            _spec({"/a": {"get": []}}),
            _spec({"/a": {"get": {"parameters": {}}}}),
            _spec({"/a": {"get": {"parameters": [{"name": "x"}]}}}),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                compare_openapi_specs(_spec({"/a": {"get": {}}}), bad)

    def test_bad_schemas_and_refs_raise_value_error(self) -> None:
        for schema in (
            {"required": "a"},
            {"enum": "a"},
            {"properties": []},
            {"$ref": "#/components/schemas/Missing"},
            {"$ref": "other.json#/A"},
        ):
            with self.subTest(schema=schema), self.assertRaises(ValueError):
                compare_openapi_specs(_response({}), _response(schema))


if __name__ == "__main__":
    unittest.main()
