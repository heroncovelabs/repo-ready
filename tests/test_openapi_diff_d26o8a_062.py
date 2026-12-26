import copy
import datetime
import json
import unittest

from repo_ready.openapi_diff_d26o8a_062 import (
    HTTP_METHODS,
    ApiChange,
    OpenApiDiff,
    compare_openapi_specs,
)

JSON = "application/json"
REQUEST = "/requestBody/content/application~1json/schema"
RESPONSE = "/responses/200/content/application~1json/schema"


def _spec(paths: dict, schemas: dict | None = None, **components: dict) -> dict:
    return {
        "openapi": "3.0.3",
        "info": {"title": "t", "version": "1"},
        "paths": paths,
        "components": {"schemas": schemas or {}, **components},
    }


def _operation(operation: dict) -> dict:
    return _spec({"/a": {"post": operation}})


def _params(*parameters: dict) -> dict:
    return _operation({"parameters": list(parameters)})


def _request(schema: object, schemas: dict | None = None) -> dict:
    body = {"content": {JSON: {"schema": schema}}}
    return _spec({"/a": {"post": {"requestBody": body}}}, schemas)


def _response(schema: object, schemas: dict | None = None) -> dict:
    responses = {"200": {"description": "ok", "content": {JSON: {"schema": schema}}}}
    return _spec({"/a": {"post": {"responses": responses}}}, schemas)


def _object(properties: dict, required: tuple[str, ...] = (), **extra: object) -> dict:
    schema = {"type": "object", "properties": properties, **extra}
    return {**schema, "required": list(required)} if required else schema


STRING = {"type": "string"}
INTEGER = {"type": "integer"}


class DiffTestCase(unittest.TestCase):
    def assert_diff(self, base: dict, candidate: dict, *expected: tuple[str, str, bool]) -> None:
        """Check the exact ``(kind, location, breaking)`` records and verdict."""
        diff = compare_openapi_specs(base, candidate)
        actual = [(c.kind, c.location, c.breaking) for c in diff.changes]
        self.assertEqual(actual, list(expected))
        self.assertIs(diff.has_breaking_changes, any(breaking for *_, breaking in expected))

    def assert_schema_diff(
        self, old: object, new: object, kind: str, suffix: str, request: bool, response: bool
    ) -> None:
        """Check one change and its classification in both directions."""
        self.assert_diff(_request(old), _request(new), (kind, REQUEST + suffix, request))
        self.assert_diff(_response(old), _response(new), (kind, RESPONSE + suffix, response))


class TestEndpoints(DiffTestCase):
    def test_identical_and_empty_documents(self) -> None:
        spec = _request(_object({"a": STRING}))
        self.assert_diff(spec, copy.deepcopy(spec))
        self.assert_diff({"openapi": "3.1.0"}, _spec({}))

    def test_removed_path_reports_each_endpoint(self) -> None:
        base = _spec({"/a": {"post": {}, "get": {}}, "/b": {"get": {}}})
        diff = compare_openapi_specs(base, _spec({"/b": {"get": {}}}))
        self.assertEqual(
            diff.changes,
            (
                ApiChange("/a", "get", "", "endpoint_removed", True, "endpoint GET /a was removed"),
                ApiChange("/a", "post", "", "endpoint_removed", True, "endpoint POST /a was removed"),
            ),
        )
        self.assertIs(diff.has_breaking_changes, True)

    def test_every_method_can_be_removed_or_added(self) -> None:
        for method in HTTP_METHODS:
            with self.subTest(method=method):
                full, empty = _spec({"/a": {method: {}}}), _spec({"/a": {"summary": "s"}})
                self.assert_diff(full, empty, ("endpoint_removed", "", True))
                self.assert_diff(empty, full, ("endpoint_added", "", False))

    def test_extensions_are_ignored(self) -> None:
        self.assert_diff(
            _spec({"x-note": 1, "/a": {"get": {"responses": {"x-note": 1}}}}),
            _spec({"/a": {"get": {}}}),
        )

    def test_path_item_reference(self) -> None:
        base = _spec({"/a": {"get": {}, "put": {}}, "/b~c": {"get": {}, "put": {}}})
        candidate = _spec({"/a": {"get": {}}, "/b~c": {"$ref": "#/paths/~1a"}})
        diff = compare_openapi_specs(base, candidate)
        self.assertEqual([(c.path, c.method) for c in diff.changes], [("/a", "put"), ("/b~c", "put")])


class TestParameters(DiffTestCase):
    def test_added_parameters(self) -> None:
        base = _operation({})
        limit = {"name": "limit", "in": "query"}
        location = "/parameters/query/limit"
        self.assert_diff(
            base, _params({**limit, "required": True}),
            ("required_parameter_added", location, True),
        )
        self.assert_diff(base, _params(limit), ("optional_parameter_added", location, False))
        self.assert_diff(_params(limit), base, ("parameter_removed", location, False))

    def test_changed_requiredness(self) -> None:
        optional = _params({"name": "q", "in": "cookie", "required": False})
        required = _params({"name": "q", "in": "cookie", "required": True})
        location = "/parameters/cookie/q"
        self.assert_diff(optional, required, ("parameter_became_required", location, True))
        self.assert_diff(required, optional, ("parameter_became_optional", location, False))

    def test_path_parameters_are_always_required(self) -> None:
        self.assert_diff(
            _operation({}), _params({"name": "id", "in": "path"}),
            ("required_parameter_added", "/parameters/path/id", True),
        )

    def test_operation_overrides_path_level_parameter(self) -> None:
        shared = [{"name": "q", "in": "query", "required": True}]
        own = [{"name": "q", "in": "query"}]
        base = _spec({"/a": {"parameters": shared, "get": {"parameters": own}}})
        candidate = _spec({"/a": {"parameters": shared, "get": {}}})
        self.assert_diff(
            base, candidate, ("parameter_became_required", "/parameters/query/q", True)
        )

    def test_header_names(self) -> None:
        self.assert_diff(
            _params({"name": "X-Id", "in": "header"}),
            _params(
                {"name": "x-id", "in": "header"},
                {"name": "Authorization", "in": "header", "required": True},
            ),
        )

    def test_parameter_schema_is_a_request_schema(self) -> None:
        def sort(values: list[str]) -> dict:
            return {"name": "sort", "in": "query", "schema": {"type": "string", "enum": values}}

        self.assert_diff(
            _params(sort(["asc", "desc"])), _params(sort(["asc"])),
            ("enum_narrowed", "/parameters/query/sort/schema", True),
        )

    def test_parameter_content_and_reference(self) -> None:
        def spec(schema: dict) -> dict:
            parameter = {"name": "f", "in": "query", "content": {JSON: {"schema": schema}}}
            return _spec(
                {"/a": {"get": {"parameters": [{"$ref": "#/components/parameters/F"}]}}},
                parameters={"F": parameter},
            )

        self.assert_diff(
            spec(STRING), spec(INTEGER), ("type_changed", "/parameters/query/f/schema", True)
        )


class TestBodiesAndResponses(DiffTestCase):
    def test_request_body_presence(self) -> None:
        none = _operation({})
        optional = _operation({"requestBody": {"content": {}}})
        required = _operation({"requestBody": {"content": {}, "required": True}})
        where = "/requestBody"
        self.assert_diff(none, required, ("required_request_body_added", where, True))
        self.assert_diff(none, optional, ("optional_request_body_added", where, False))
        self.assert_diff(optional, required, ("request_body_became_required", where, True))
        self.assert_diff(required, optional, ("request_body_became_optional", where, False))
        self.assert_diff(optional, none, ("request_body_removed", where, True))

    def test_response_status_codes(self) -> None:
        base = _operation({"responses": {"200": {}, "404": {}}})
        candidate = _operation({"responses": {"200": {}, "4XX": {}, "default": {}}})
        self.assert_diff(
            base, candidate,
            ("response_status_removed", "/responses/404", True),
            ("response_status_added", "/responses/4XX", False),
            ("response_status_added", "/responses/default", False),
        )

    def test_integer_status_codes_equal_strings(self) -> None:
        self.assert_diff(
            _operation({"responses": {200: {}}}), _operation({"responses": {"200": {}}})
        )

    def test_media_types(self) -> None:
        def spec(media_type: str) -> dict:
            node = {"content": {media_type: {}}}
            return _operation({"requestBody": node, "responses": {"200": node}})

        self.assert_diff(
            spec("text/csv"), spec("text/xml"),
            ("media_type_removed", "/requestBody/content/text~1csv", True),
            ("media_type_added", "/requestBody/content/text~1xml", False),
            ("media_type_removed", "/responses/200/content/text~1csv", True),
            ("media_type_added", "/responses/200/content/text~1xml", False),
        )

    def test_referenced_body_and_response(self) -> None:
        def spec(schema: dict) -> dict:
            node = {"content": {JSON: {"schema": schema}}}
            operation = {
                "requestBody": {"$ref": "#/components/requestBodies/B"},
                "responses": {"200": {"$ref": "#/components/responses/R"}},
            }
            return _spec({"/a": {"put": operation}}, requestBodies={"B": node}, responses={"R": node})

        self.assert_diff(
            spec(_object({"a": STRING})), spec(_object({})),
            ("property_removed", f"{REQUEST}/properties/a", False),
            ("property_removed", f"{RESPONSE}/properties/a", True),
        )


class TestSchemaFields(DiffTestCase):
    def test_removed_property(self) -> None:
        self.assert_schema_diff(
            _object({"a": STRING, "b": STRING}), _object({"a": STRING}),
            "property_removed", "/properties/b", request=False, response=True,
        )

    def test_removed_request_property_breaks_a_closed_schema(self) -> None:
        self.assert_diff(
            _request(_object({"a": STRING}, additionalProperties=False)),
            _request(_object({}, additionalProperties=False)),
            ("property_removed", f"{REQUEST}/properties/a", True),
        )

    def test_added_optional_property(self) -> None:
        self.assert_schema_diff(
            _object({}), _object({"a": STRING}),
            "property_added", "/properties/a", request=False, response=False,
        )

    def test_added_required_property(self) -> None:
        self.assert_schema_diff(
            _object({}), _object({"a": STRING}, required=("a",)),
            "required_property_added", "/properties/a", request=True, response=False,
        )

    def test_required_name_without_declaration(self) -> None:
        self.assert_schema_diff(
            _object({}), _object({}, required=("a",)),
            "required_property_added", "/properties/a", request=True, response=False,
        )

    def test_changed_requiredness(self) -> None:
        optional, required = _object({"a": STRING}), _object({"a": STRING}, required=("a",))
        self.assert_schema_diff(
            optional, required,
            "property_became_required", "/properties/a", request=True, response=False,
        )
        self.assert_schema_diff(
            required, optional,
            "property_became_optional", "/properties/a", request=False, response=True,
        )

    def test_read_only_and_write_only(self) -> None:
        base = _object({})
        read_only = _object({"id": {**STRING, "readOnly": True}}, required=("id",))
        write_only = _object({"pw": {**STRING, "writeOnly": True}}, required=("pw",))
        self.assert_diff(_request(base), _request(read_only))
        self.assert_diff(_response(write_only), _response(base))
        self.assert_diff(
            _request(base), _request(write_only),
            ("required_property_added", f"{REQUEST}/properties/pw", True),
        )
        self.assert_diff(
            _response(read_only), _response(base),
            ("property_removed", f"{RESPONSE}/properties/id", True),
        )

    def test_additional_properties(self) -> None:
        opened, closed = _object({}), _object({}, additionalProperties=False)
        where = "/additionalProperties"
        self.assert_schema_diff(
            opened, closed, "additional_properties_closed", where, request=True, response=False
        )
        self.assert_schema_diff(
            closed, opened, "additional_properties_opened", where, request=False, response=False
        )
        self.assert_schema_diff(
            _object({}, additionalProperties=STRING), _object({}, additionalProperties=INTEGER),
            "type_changed", where, request=True, response=True,
        )

    def test_unicode_and_escaped_names(self) -> None:
        diff = compare_openapi_specs(_response(_object({"ключ/~": STRING})), _response(_object({})))
        self.assertEqual(diff.changes[0].location, f"{RESPONSE}/properties/ключ~1~0")
        self.assertEqual(diff.changes[0].message, "property 'ключ/~' was removed")


class TestEnumsAndTypes(DiffTestCase):
    def test_enum_narrowed_and_widened(self) -> None:
        small, large = {"enum": ["a"]}, {"enum": ["a", "b"]}
        self.assert_schema_diff(large, small, "enum_narrowed", "", request=True, response=True)
        self.assert_schema_diff(small, large, "enum_widened", "", request=False, response=False)

    def test_enum_introduced_and_dropped(self) -> None:
        free, limited = STRING, {**STRING, "enum": ["a"]}
        self.assert_schema_diff(free, limited, "enum_narrowed", "", request=True, response=True)
        self.assert_schema_diff(limited, free, "enum_widened", "", request=False, response=False)

    def test_enum_values_replaced(self) -> None:
        diff = compare_openapi_specs(
            _request({"enum": ["ü", "z", "b"]}), _request({"enum": ["b", None]})
        )
        self.assertEqual(
            [c.message for c in diff.changes],
            ['enum values removed: "z", "ü"', "enum values added: null"],
        )

    def test_enum_values_compare_as_json(self) -> None:
        self.assert_diff(_request({"enum": [1, "a"]}), _request({"enum": ["a", 1.0]}))
        self.assert_diff(
            _request({"enum": [1]}), _request({"enum": [True]}),
            ("enum_narrowed", REQUEST, True), ("enum_widened", REQUEST, False),
        )

    def test_const_is_a_single_value_enum(self) -> None:
        self.assert_diff(_request({"const": 1}), _request({"enum": [1]}))

    def test_disjoint_type_reports_nothing_below(self) -> None:
        self.assert_schema_diff(
            _object({"a": STRING}), STRING, "type_changed", "", request=True, response=True
        )

    def test_numeric_types(self) -> None:
        number = {"type": "number"}
        self.assert_schema_diff(INTEGER, number, "type_changed", "", request=False, response=True)
        self.assert_schema_diff(number, INTEGER, "type_changed", "", request=True, response=False)
        diff = compare_openapi_specs(_request(number), _request(INTEGER))
        self.assertEqual(diff.changes[0].message, "type changed from number to integer")

    def test_type_presence(self) -> None:
        self.assert_schema_diff({}, STRING, "type_changed", "", request=True, response=False)
        self.assert_schema_diff(STRING, {}, "type_changed", "", request=False, response=True)
        self.assert_schema_diff(True, False, "type_changed", "", request=True, response=False)

    def test_nullable_equals_null_type(self) -> None:
        nullable, union = {**STRING, "nullable": True}, {"type": ["null", "string"]}
        self.assert_diff(_request(nullable), _request(union))
        self.assert_schema_diff(STRING, union, "type_changed", "", request=False, response=True)

    def test_omitted_type_is_inferred(self) -> None:
        self.assert_diff(
            _request({"properties": {"a": {"items": STRING}}}),
            _request(_object({"a": {"type": "array", "items": STRING}})),
        )


class TestNestedSchemas(DiffTestCase):
    def test_nested_objects_and_arrays(self) -> None:
        def order(line: dict) -> dict:
            return _object({"lines": {"type": "array", "items": _object({"product": line})}})

        old = order(_object({"sku": STRING, "size": {"enum": ["s", "m"]}}))
        new = order(_object({"size": {"enum": ["s"]}, "tag": STRING, "qty": INTEGER}, ("qty",)))
        nested = "/properties/lines/items/properties/product/properties"
        self.assert_diff(
            _request(old), _request(new),
            ("required_property_added", f"{REQUEST}{nested}/qty", True),
            ("enum_narrowed", f"{REQUEST}{nested}/size", True),
            ("property_removed", f"{REQUEST}{nested}/sku", False),
            ("property_added", f"{REQUEST}{nested}/tag", False),
        )
        self.assert_diff(
            _response(old), _response(new),
            ("required_property_added", f"{RESPONSE}{nested}/qty", False),
            ("enum_narrowed", f"{RESPONSE}{nested}/size", True),
            ("property_removed", f"{RESPONSE}{nested}/sku", True),
            ("property_added", f"{RESPONSE}{nested}/tag", False),
        )

    def test_shared_schema_is_reported_at_every_use(self) -> None:
        ref = {"$ref": "#/components/schemas/Address"}
        user = _object({"billing": ref, "shipping": ref})
        self.assert_diff(
            _response(user, {"Address": _object({"zip": STRING})}),
            _response(user, {"Address": _object({"zip": INTEGER})}),
            ("type_changed", f"{RESPONSE}/properties/billing/properties/zip", True),
            ("type_changed", f"{RESPONSE}/properties/shipping/properties/zip", True),
        )

    def test_recursive_schema(self) -> None:
        def spec(**extra: dict) -> dict:
            child = {"$ref": "#/components/schemas/Node"}
            node = _object({"children": {"type": "array", "items": child}, **extra})
            return _response(child, {"Node": node})

        self.assert_diff(spec(), spec())
        self.assert_diff(
            spec(name=STRING), spec(), ("property_removed", f"{RESPONSE}/properties/name", True)
        )

    def test_inlining_a_reference_is_not_a_change(self) -> None:
        schema = _object({"a": STRING})
        ref = {"$ref": "#/components/schemas/My%20A~1B"}
        self.assert_diff(_request(ref, {"My A/B": schema}), _request(schema))

    def test_all_of_is_merged(self) -> None:
        parts = [
            _object({"a": STRING, "n": {"type": "number"}}, required=("a",)),
            _object({"b": {"enum": [1, 2]}, "n": INTEGER}, additionalProperties=False),
            {"properties": {"b": {"enum": [2, 3]}}},
        ]
        merged = _object(
            {"a": STRING, "b": {"enum": [2]}, "n": INTEGER}, ("a",), additionalProperties=False
        )
        self.assert_diff(_request({"allOf": parts}), _request(merged))
        self.assert_diff(
            _request({"allOf": parts[:1]}), _request({"allOf": [parts[0], {"required": ["n"]}]}),
            ("property_became_required", f"{REQUEST}/properties/n", True),
        )

    def test_variants(self) -> None:
        for keyword in ("oneOf", "anyOf"):
            with self.subTest(keyword=keyword):
                one, two = {keyword: [STRING]}, {keyword: [INTEGER, STRING]}
                where = f"/{keyword}"
                for old, new in ((two, one), ({}, one)):
                    self.assert_schema_diff(
                        old, new, "composition_narrowed", where, request=True, response=False
                    )
                    self.assert_schema_diff(
                        new, old, "composition_widened", where, request=False, response=True
                    )

    def test_variants_match_by_reference_in_any_order(self) -> None:
        cat, dog = {"$ref": "#/components/schemas/Cat"}, {"$ref": "#/components/schemas/Dog"}
        old = {"Cat": _object({"name": STRING}), "Dog": _object({})}
        new = {"Cat": _object({}), "Dog": _object({})}
        self.assert_diff(
            _response({"oneOf": [dog, cat]}, old), _response({"oneOf": [cat, dog]}, new),
            ("property_removed", f"{RESPONSE}/oneOf/1/properties/name", True),
        )


class TestReport(DiffTestCase):
    BASE = _spec({"/b": {"get": {}, "delete": {}}, "/a": {"trace": {}, "get": {}}, "/é": {"get": {}}})

    def test_changes_are_sorted_and_independent_of_key_order(self) -> None:
        reordered = {**self.BASE, "paths": dict(reversed(self.BASE["paths"].items()))}
        diff = compare_openapi_specs(self.BASE, _spec({}))
        self.assertEqual(
            [(c.path, c.method) for c in diff.changes],
            [("/a", "get"), ("/a", "trace"), ("/b", "get"), ("/b", "delete"), ("/é", "get")],
        )
        self.assertEqual(diff, compare_openapi_specs(reordered, _spec({})))

    def test_to_dict_is_json_serialisable(self) -> None:
        diff = compare_openapi_specs(_spec({}), _spec({"/a": {"get": {}}}))
        change = {
            "path": "/a", "method": "get", "location": "", "kind": "endpoint_added",
            "breaking": False, "message": "endpoint GET /a was added",
        }
        self.assertEqual(
            json.loads(json.dumps(diff.to_dict())),
            {"has_breaking_changes": False, "changes": [change]},
        )
        self.assertIs(OpenApiDiff(()).has_breaking_changes, False)

    def test_inputs_are_not_modified(self) -> None:
        base = _request({"allOf": [_object({"a": STRING}), _object({"b": STRING})]})
        snapshot = copy.deepcopy(base)
        compare_openapi_specs(base, _request(_object({})))
        self.assertEqual(base, snapshot)

    def test_large_schema(self) -> None:
        base = _response(_object({f"p{i:04}": STRING for i in range(1000)}))
        diff = compare_openapi_specs(base, _response(_object({})))
        self.assertEqual(len(diff.changes), 1000)

    def test_densely_recursive_schemas_finish(self) -> None:
        names = [f"S{i}" for i in range(30)]
        refs = {name: {"$ref": f"#/components/schemas/{name}"} for name in names}
        spec = _response(refs["S0"], {name: _object(refs) for name in names})
        self.assert_diff(spec, copy.deepcopy(spec))


class TestErrors(unittest.TestCase):
    def assert_invalid(self, spec: object, message: str) -> None:
        with self.assertRaisesRegex(ValueError, message):
            compare_openapi_specs(spec, spec)

    def test_document_must_be_a_mapping(self) -> None:
        for value in (None, [], "{}"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(TypeError, "^base must be a mapping"):
                    compare_openapi_specs(value, _spec({}))
                with self.assertRaisesRegex(TypeError, "^candidate must be a mapping"):
                    compare_openapi_specs(_spec({}), value)

    def test_document_must_be_json_compatible(self) -> None:
        cyclic = _spec({})
        cyclic["self"] = cyclic
        for value in (float("nan"), datetime.date(2024, 1, 1), cyclic):
            with self.subTest(kind=type(value).__name__):
                self.assert_invalid({**_spec({}), "x-value": value}, "not JSON-compatible")

    def test_version_must_be_3x(self) -> None:
        for version in (None, 3.0, "2.0", "3", "30.1"):
            with self.subTest(version=version):
                self.assert_invalid({"openapi": version}, "must be a 3.x version string")
        self.assert_invalid({"swagger": "2.0"}, "must be a 3.x version string")

    def test_malformed_structure(self) -> None:
        cases = [
            (_spec([]), "'paths' must be an object"),
            (_spec({"a": {}}), "path 'a' must start with '/'"),
            (_spec({"/a": []}), "path item '/a' must be an object"),
            (_spec({"/a": {"get": None}}), "operation GET /a must be an object"),
            (_operation({"parameters": {}}), "'parameters' must be an array"),
            (_params("q"), "parameter must be an object"),
            (_params({"in": "query"}), "non-empty string 'name'"),
            (_params({"name": "", "in": "query"}), "non-empty string 'name'"),
            (_params({"name": "q"}), "parameter 'q' has invalid 'in': None"),
            (_params({"name": "q", "in": "body"}), "parameter 'q' has invalid 'in': 'body'"),
            (_params({"name": "q", "in": "query", "required": "yes"}), "'required' must be a bool"),
            (_operation({"requestBody": []}), "'requestBody' must be an object"),
            (_operation({"requestBody": {"content": []}}), "'content' must be an object"),
            (_operation({"requestBody": {"content": {JSON: 1}}}), "media type .* must be an object"),
            (_operation({"responses": []}), "'responses' must be an object"),
            (_operation({"responses": {"600": {}}}), "invalid response status code '600'"),
            (_operation({"responses": {"200": None}}), "response 200 must be an object"),
        ]
        for spec, message in cases:
            with self.subTest(message=message):
                self.assert_invalid(spec, message)

    def test_malformed_schema(self) -> None:
        cases = [
            ("string", "schema must be an object"),
            ({"type": "text"}, "invalid schema 'type' 'text'"),
            ({"type": [[]]}, r"invalid schema 'type' \[\]"),
            ({"required": True}, "'required' must be an array"),
            ({"required": [1]}, "'required' must contain only strings"),
            ({"properties": []}, "'properties' must be an object"),
            ({"enum": "a"}, "'enum' must be an array"),
            ({"allOf": {}}, "'allOf' must be an array"),
            ({"oneOf": {}}, "'oneOf' must be an array"),
            ({"nullable": 1}, "'nullable' must be a boolean"),
            ({"additionalProperties": "no"}, "'additionalProperties' must be"),
        ]
        for schema, message in cases:
            with self.subTest(message=message):
                self.assert_invalid(_request(schema), message)
                self.assert_invalid(_request(_object({"nested": schema})), message)

    def test_references(self) -> None:
        for ref in ("other.yaml#/A", 7):
            with self.subTest(ref=ref):
                self.assert_invalid(_request({"$ref": ref}), "only local")
        for ref in ("#/components/schemas/A", "#/openapi/x"):
            with self.subTest(ref=ref):
                self.assert_invalid(_request({"$ref": ref}), "unresolved")

    def test_reference_into_an_array(self) -> None:
        spec = _params({"name": "q", "in": "query"}, {"$ref": "#/paths/~1a/post/parameters/0"})
        self.assertEqual(compare_openapi_specs(spec, spec).changes, ())
        spec = _params({"$ref": "#/paths/~1a/post/parameters/1"})
        self.assert_invalid(spec, "unresolved")

    def test_circular_references(self) -> None:
        ref = {"$ref": "#/components/schemas/A"}
        self.assert_invalid(_request(ref, {"A": ref}), "circular")
        self.assert_invalid(_request(ref, {"A": {"allOf": [ref]}}), "circular")
        self.assert_invalid(_spec({"/a": {"$ref": "#/paths/~1a"}}), "circular")


if __name__ == "__main__":
    unittest.main()
