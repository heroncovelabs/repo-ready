"""Compare two OpenAPI 3.x documents and classify every change found.

Pure standard library.  :func:`compare_openapi_specs` walks a base and a
candidate document and returns an :class:`OpenApiDiff`: sorted
:class:`ApiChange` records plus the ``has_breaking_changes`` gate verdict.
A change is *breaking* when a client written against the base document may
stop working against the candidate.

================================ ====================== ==================
Kind                             In a request           In a response
================================ ====================== ==================
``property_removed``             compatible [1]_        **breaking**
``property_added``               compatible             compatible
``required_property_added``      **breaking**           compatible
``property_became_required``     **breaking**           compatible
``property_became_optional``     compatible             **breaking**
``enum_narrowed``                **breaking**           **breaking**
``enum_widened``                 compatible             compatible
``type_changed``                 breaking if it rejects breaking if it can
                                 a type accepted before return a new type
``composition_narrowed``         **breaking**           compatible
``composition_widened``          compatible             **breaking**
``additional_properties_closed`` **breaking**           compatible
``additional_properties_opened`` compatible             compatible
``media_type_removed``           **breaking**           **breaking**
``media_type_added``             compatible             compatible
================================ ====================== ==================

.. [1] Breaking when the candidate sets ``additionalProperties: false``,
   because requests that still send the property are then rejected.

Outside schemas, ``endpoint_removed``, ``required_parameter_added``,
``parameter_became_required``, ``required_request_body_added``,
``request_body_became_required``, ``request_body_removed`` and
``response_status_removed`` are breaking.  ``endpoint_added``,
``optional_parameter_added``, ``parameter_became_optional``,
``parameter_removed``, ``optional_request_body_added``,
``request_body_became_optional`` and ``response_status_added`` are not.

Supported subset:

* Paths, media types and status codes are matched by their exact key, so
  renaming a path template parameter is a removed and an added endpoint.
* Local ``$ref`` pointers are resolved and ``allOf`` is merged.  Recursive
  schemas are supported.
* ``oneOf``/``anyOf`` variants are matched by ``$ref``, or by content when
  inline, so editing an inline variant is a removed and an added variant.
* ``readOnly`` properties are ignored in requests, ``writeOnly`` ones in
  responses.  ``const`` is treated as an enum with one value.
* Value bounds (``maxLength``, ``pattern``, ...), ``format``, ``not``,
  response headers, callbacks, webhooks and security are not compared.

:attr:`ApiChange.location` is a JSON Pointer relative to the operation, for
example ``/requestBody/content/application~1json/schema/properties/name``,
written as though ``$ref`` and ``allOf`` were inlined.  Parameters are
addressed by location and name: ``/parameters/query/limit``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from urllib.parse import unquote

__all__ = ["HTTP_METHODS", "ApiChange", "OpenApiDiff", "compare_openapi_specs"]

#: Keys of a path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

_PARAMETER_LOCATIONS = frozenset({"path", "query", "header", "cookie"})
#: Header parameters that the OpenAPI specification says shall be ignored.
_IGNORED_HEADERS = frozenset({"accept", "content-type", "authorization"})
_SCHEMA_TYPES = frozenset(
    {"array", "boolean", "integer", "null", "number", "object", "string"}
)
_STATUS_CODE = re.compile(r"[1-5](?:[0-9]{2}|XX)|default")
_VERSION = re.compile(r"3\.[0-9]+(?:\..+)?")

_Dict = dict[str, object]
#: A path item, which may hold shared parameters, and one of its operations.
_Operation = tuple[_Dict, _Dict]
#: ``oneOf``/``anyOf`` variants as ``{canonical identity: (index, schema)}``.
_Variants = dict[str, tuple[str, object]]


@dataclass(frozen=True)
class ApiChange:
    """One change to the operation ``method`` ``path``.

    ``location`` is a JSON Pointer relative to the operation; it is empty
    when the change concerns the whole operation.
    """

    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        """Return the record as a JSON-serialisable dict."""
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes between two documents and the gate verdict."""

    changes: tuple[ApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        """Whether at least one change is breaking."""
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        """Return the verdict and the changes as a JSON-serialisable dict."""
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


@dataclass(frozen=True)
class _Finding:
    """A change whose ``location`` is relative to the node being compared."""

    location: str
    kind: str
    breaking: bool
    message: str

    def under(self, prefix: str) -> _Finding:
        """Return the finding relocated below ``prefix``."""
        return _Finding(prefix + self.location, self.kind, self.breaking, self.message)


@dataclass
class _Schema:
    """A schema with ``$ref`` and ``allOf`` merged into plain constraints.

    ``types`` and ``enum`` are ``None`` when unconstrained.  ``number`` is
    stored together with ``integer`` so that set operations are correct.
    ``enum`` and each group in ``variants`` are keyed by canonical identity.
    """

    types: frozenset[str] | None = None
    enum: _Dict | None = None
    properties: _Dict = field(default_factory=dict)
    required: set[str] = field(default_factory=set)
    closed: bool = False
    additional: object = True
    items: object = True
    variants: dict[str, _Variants] = field(default_factory=dict)
    read_only: bool = False
    write_only: bool = False


@dataclass(frozen=True)
class _Parameter:
    """An effective operation parameter."""

    required: bool
    schema: object


def _canonical(value: object) -> str:
    """Return a string that is equal exactly for equal JSON values."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def _token(name: str) -> str:
    """Return ``name`` as an escaped JSON Pointer segment with its slash."""
    return "/" + name.replace("~", "~0").replace("/", "~1")


def _parse_float(text: str) -> int | float:
    """Parse a JSON number, mapping ``1.0`` to ``1`` as JSON Schema does."""
    number = float(text)
    return int(number) if number.is_integer() else number


def _object(value: object, where: str) -> _Dict:
    """Return ``value`` if it is a JSON object, else raise ``ValueError``."""
    if not isinstance(value, dict):
        raise ValueError(f"{where} must be an object")
    return value


def _array(value: object, where: str) -> list[object]:
    """Return ``value`` if it is a JSON array, else raise ``ValueError``."""
    if not isinstance(value, list):
        raise ValueError(f"{where} must be an array")
    return value


def _flag(node: _Dict, key: str, where: str) -> bool:
    """Return the boolean ``node[key]``, which defaults to false."""
    value = node.get(key, False)
    if not isinstance(value, bool):
        raise ValueError(f"{where}: {key!r} must be a boolean")
    return value


def _all_of(first: object, second: object) -> object:
    """Return a schema requiring both arguments, simplified when possible."""
    if first is True or first == second:
        return second
    if second is True:
        return first
    parts: list[object] = []
    for schema in (first, second):
        is_group = isinstance(schema, dict) and set(schema) == {"allOf"}
        members = schema["allOf"] if is_group else [schema]
        parts.extend(member for member in members if member not in parts)
    return {"allOf": parts}


class _Document:
    """A validated OpenAPI document together with its reference resolver."""

    def __init__(self, document: object, label: str) -> None:
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
        try:
            # The round trip copies the input and turns integer keys, such as
            # YAML status codes, into strings.
            root = json.loads(
                json.dumps(dict(document), allow_nan=False), parse_float=_parse_float
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"{label} is not JSON-compatible: {error}") from None
        version = root.get("openapi")
        if not isinstance(version, str) or not _VERSION.fullmatch(version):
            raise ValueError(f"{label}: 'openapi' must be a 3.x version string, got {version!r}")
        self.label = label
        self._root: _Dict = root

    def _lookup(self, ref: object) -> object:
        """Return the node that the local pointer ``ref`` names."""
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{self.label}: only local $ref pointers are supported, got {ref!r}")
        node: object = self._root
        for raw in ref[2:].split("/"):
            token = unquote(raw).replace("~1", "/").replace("~0", "~")
            if isinstance(node, dict) and token in node:
                node = node[token]
            elif isinstance(node, list) and token.isdecimal() and int(token) < len(node):
                node = node[int(token)]
            else:
                raise ValueError(f"{self.label}: unresolved $ref {ref!r}")
        return node

    def resolve(self, node: object, where: str) -> _Dict:
        """Follow ``$ref`` from ``node`` and return the object it names."""
        seen: set[object] = set()
        current = _object(node, where)
        while "$ref" in current:
            target = self._lookup(current["$ref"])
            if current["$ref"] in seen:
                raise ValueError(f"{self.label}: circular $ref {current['$ref']!r}")
            seen.add(current["$ref"])
            current = _object(target, where)
        return current

    def operations(self) -> dict[tuple[str, str], _Operation]:
        """Map each ``(path, method)`` to its path item and operation."""
        result: dict[tuple[str, str], _Operation] = {}
        paths = _object(self._root.get("paths", {}), f"{self.label}: 'paths'")
        for path, node in paths.items():
            if path.startswith("x-"):
                continue
            if not path.startswith("/"):
                raise ValueError(f"{self.label}: path {path!r} must start with '/'")
            item = self.resolve(node, f"{self.label}: path item {path!r}")
            for method in HTTP_METHODS:
                if method in item:
                    where = f"{self.label}: operation {method.upper()} {path}"
                    result[path, method] = (item, _object(item[method], where))
        return result

    def parameters(
        self, item: _Dict, operation: _Dict, where: str
    ) -> dict[tuple[str, str], _Parameter]:
        """Return the effective parameters by location and name.

        Operation parameters override path-level ones.  Header names are
        case-insensitive and therefore lower-cased.
        """
        result: dict[tuple[str, str], _Parameter] = {}
        for owner in (item, operation):
            for node in _array(owner.get("parameters", []), f"{where}: 'parameters'"):
                parameter = self.resolve(node, f"{where}: parameter")
                name, location = parameter.get("name"), parameter.get("in")
                if not isinstance(name, str) or not name:
                    raise ValueError(f"{where}: parameter needs a non-empty string 'name'")
                if not isinstance(location, str) or location not in _PARAMETER_LOCATIONS:
                    raise ValueError(f"{where}: parameter {name!r} has invalid 'in': {location!r}")
                if location == "header":
                    name = name.lower()
                    if name in _IGNORED_HEADERS:
                        continue
                required = _flag(parameter, "required", f"{where}: parameter {name!r}")
                # A parameter has either a schema or exactly one media type.
                content = self.content(parameter, f"{where}: parameter {name!r}")
                schema = next(iter(content.values()), parameter.get("schema", True))
                result[location, name] = _Parameter(required or location == "path", schema)
        return result

    def request_body(
        self, operation: _Dict, where: str
    ) -> _Dict | None:
        """Return the resolved request body, ``None`` when there is none."""
        if "requestBody" not in operation:
            return None
        return self.resolve(operation["requestBody"], f"{where}: 'requestBody'")

    def responses(self, operation: _Dict, where: str) -> dict[str, _Dict]:
        """Map each response status code to its resolved response."""
        result: dict[str, _Dict] = {}
        for status, node in _object(operation.get("responses", {}), f"{where}: 'responses'").items():
            if status.startswith("x-"):
                continue
            if not _STATUS_CODE.fullmatch(status):
                raise ValueError(f"{where}: invalid response status code {status!r}")
            result[status] = self.resolve(node, f"{where}: response {status}")
        return result

    def content(self, node: _Dict, where: str) -> _Dict:
        """Map each media type in ``node['content']`` to its raw schema."""
        content = _object(node.get("content", {}), f"{where}: 'content'")
        return {
            media_type: _object(media, f"{where}: media type {media_type!r}").get("schema", True)
            for media_type, media in content.items()
        }

    def schema(self, node: object, where: str, active: tuple[str, ...] = ()) -> _Schema:
        """Flatten the raw schema ``node``; ``active`` holds the open refs."""
        if node is True:
            return _Schema()
        if node is False:
            return _Schema(types=frozenset())
        raw = _object(node, f"{where}: schema")
        result = self._own_constraints(raw, where)
        if "$ref" in raw:
            target = self._lookup(raw["$ref"])
            ref = str(raw["$ref"])
            if ref in active:
                raise ValueError(f"{self.label}: circular $ref {ref!r}")
            self._merge(result, self.schema(target, where, (*active, ref)))
        for part in _array(raw.get("allOf", []), f"{where}: 'allOf'"):
            self._merge(result, self.schema(part, where, active))
        return result

    def _own_constraints(self, raw: _Dict, where: str) -> _Schema:
        """Validate and return the constraints written directly in ``raw``."""
        required = _array(raw.get("required", []), f"{where}: schema 'required'")
        if not all(isinstance(name, str) for name in required):
            raise ValueError(f"{where}: schema 'required' must contain only strings")
        additional = raw.get("additionalProperties", True)
        if not isinstance(additional, (bool, dict)):
            raise ValueError(f"{where}: 'additionalProperties' must be a boolean or an object")
        enum: _Dict | None = None
        if "enum" in raw:
            values = _array(raw["enum"], f"{where}: schema 'enum'")
            enum = {_canonical(value): value for value in values}
        elif "const" in raw:
            enum = {_canonical(raw["const"]): raw["const"]}
        variants: dict[str, _Variants] = {}
        for keyword in ("anyOf", "oneOf"):
            if keyword in raw:
                group = variants[keyword] = {}
                nodes = _array(raw[keyword], f"{where}: schema {keyword!r}")
                for index, variant in enumerate(nodes):
                    group.setdefault(_canonical(variant), (str(index), variant))
        return _Schema(
            types=self._types(raw, where),
            enum=enum,
            properties=dict(_object(raw.get("properties", {}), f"{where}: schema 'properties'")),
            required=set(required),
            closed=additional is False,
            additional=additional,
            items=raw.get("items", True),
            variants=variants,
            read_only=_flag(raw, "readOnly", f"{where}: schema"),
            write_only=_flag(raw, "writeOnly", f"{where}: schema"),
        )

    @staticmethod
    def _types(raw: _Dict, where: str) -> frozenset[str] | None:
        """Return the accepted types, inferred when ``type`` is omitted."""
        nullable = _flag(raw, "nullable", f"{where}: schema")
        if "type" not in raw:
            if "properties" in raw:
                return frozenset({"object"})
            return frozenset({"array"}) if "items" in raw else None
        declared = raw["type"] if isinstance(raw["type"], list) else [raw["type"]]
        for name in declared:
            if not isinstance(name, str) or name not in _SCHEMA_TYPES:
                raise ValueError(f"{where}: invalid schema 'type' {name!r}")
        types = set(declared)
        if nullable:
            types.add("null")
        if "number" in types:
            types.add("integer")
        return frozenset(types)

    @staticmethod
    def _merge(target: _Schema, other: _Schema) -> None:
        """Tighten ``target`` in place with the constraints of ``other``."""
        if target.types is None:
            target.types = other.types
        elif other.types is not None:
            target.types &= other.types
        if target.enum is None:
            target.enum = other.enum
        elif other.enum is not None:
            allowed = other.enum
            target.enum = {key: value for key, value in target.enum.items() if key in allowed}
        for name, schema in other.properties.items():
            target.properties[name] = _all_of(target.properties.get(name, True), schema)
        target.required |= other.required
        target.closed = target.closed or other.closed
        target.additional = _all_of(target.additional, other.additional)
        target.items = _all_of(target.items, other.items)
        for keyword, group in other.variants.items():
            target.variants[keyword] = {**group, **target.variants.get(keyword, {})}
        target.read_only = target.read_only or other.read_only
        target.write_only = target.write_only or other.write_only


def _covers(outer: frozenset[str] | None, inner: frozenset[str] | None) -> bool:
    """Whether every type in ``inner`` is also accepted by ``outer``."""
    return outer is None or (inner is not None and inner <= outer)


def _type_names(types: frozenset[str] | None) -> str:
    """Return a readable, deterministic name for a set of types."""
    if types is None:
        return "any"
    shown = types - {"integer"} if "number" in types else types
    return "|".join(sorted(shown)) or "nothing"


class _SchemaComparer:
    """Compare the schemas reachable from one parameter or body.

    ``request`` selects the direction: a request must keep accepting what
    clients send, a response must keep returning what clients expect.
    """

    def __init__(self, base: _Document, candidate: _Document, where: str, request: bool) -> None:
        self._base = base
        self._candidate = candidate
        self._where = where
        self._request = request
        # Holds an empty entry for each pair still being compared, which ends
        # the recursion on recursive schemas: the open pair reports its own
        # changes.  Shared schemas are compared once and reported everywhere.
        self._known: dict[tuple[str, str], list[_Finding]] = {}

    def compare(self, base: object, candidate: object) -> list[_Finding]:
        """Return the changes between two raw schemas."""
        key = (_canonical(base), _canonical(candidate))
        if key not in self._known:
            self._known[key] = []
            self._known[key] = self._compare_flat(
                self._flatten(self._base, base), self._flatten(self._candidate, candidate)
            )
        return self._known[key]

    def _flatten(self, document: _Document, node: object) -> _Schema:
        """Flatten ``node``, naming the compared part in any error."""
        return document.schema(node, f"{document.label}: {self._where}")

    def _compare_flat(self, old: _Schema, new: _Schema) -> list[_Finding]:
        """Compare two flattened schemas and everything nested in them."""
        findings: list[_Finding] = []
        if old.types != new.types:
            disjoint = (
                old.types is not None and new.types is not None and not old.types & new.types
            )
            outer, inner = (new.types, old.types) if self._request else (old.types, new.types)
            findings.append(
                _Finding(
                    "", "type_changed", disjoint or not _covers(outer, inner),
                    f"type changed from {_type_names(old.types)} to {_type_names(new.types)}",
                )
            )
            if disjoint:
                return findings
        findings += self._compare_enum(old.enum, new.enum)
        findings += self._compare_properties(old, new)
        findings += self._compare_additional(old, new)
        findings += [found.under("/items") for found in self.compare(old.items, new.items)]
        for keyword in ("anyOf", "oneOf"):
            findings += self._compare_variants(
                keyword, old.variants.get(keyword), new.variants.get(keyword)
            )
        return findings

    @staticmethod
    def _compare_enum(
        old: _Dict | None, new: _Dict | None
    ) -> list[_Finding]:
        """Compare the allowed values; ``None`` allows every value."""
        if old is None and new is None:
            return []
        if old is None:
            message = f"enum introduced, allowing only {', '.join(sorted(new or {}))}"
            return [_Finding("", "enum_narrowed", True, message)]
        if new is None:
            return [_Finding("", "enum_widened", False, "enum restriction dropped")]
        findings: list[_Finding] = []
        removed, added = sorted(old.keys() - new.keys()), sorted(new.keys() - old.keys())
        if removed:
            message = f"enum values removed: {', '.join(removed)}"
            findings.append(_Finding("", "enum_narrowed", True, message))
        if added:
            message = f"enum values added: {', '.join(added)}"
            findings.append(_Finding("", "enum_widened", False, message))
        return findings

    def _fields(self, document: _Document, schema: _Schema) -> _Dict:
        """Return the raw schema of each property visible in this direction.

        Names that are required without being declared accept any value.
        """
        fields = {**dict.fromkeys(schema.required, True), **schema.properties}
        visible: _Dict = {}
        for name, node in fields.items():
            flat = self._flatten(document, node)
            if not (flat.read_only if self._request else flat.write_only):
                visible[name] = node
        return visible

    def _compare_properties(self, old: _Schema, new: _Schema) -> list[_Finding]:
        """Compare the presence, requiredness and schema of each property."""
        findings: list[_Finding] = []
        old_fields = self._fields(self._base, old)
        new_fields = self._fields(self._candidate, new)
        for name in sorted(old_fields.keys() | new_fields.keys()):
            location = "/properties" + _token(name)
            was_required, is_required = name in old.required, name in new.required
            need = "required" if is_required else "optional"
            if name not in new_fields:
                breaking = new.closed or not self._request
                message = f"property {name!r} was removed"
                findings.append(_Finding(location, "property_removed", breaking, message))
                continue
            if name not in old_fields:
                kind = "required_property_added" if is_required else "property_added"
                breaking = is_required and self._request
                message = f"{need} property {name!r} was added"
                findings.append(_Finding(location, kind, breaking, message))
                continue
            if was_required != is_required:
                breaking = is_required == self._request
                message = f"property {name!r} became {need}"
                findings.append(_Finding(location, f"property_became_{need}", breaking, message))
            nested = self.compare(old_fields[name], new_fields[name])
            findings += [found.under(location) for found in nested]
        return findings

    def _compare_additional(self, old: _Schema, new: _Schema) -> list[_Finding]:
        """Compare what is allowed for undeclared properties."""
        location = "/additionalProperties"
        if new.closed and not old.closed:
            message = "additional properties are no longer allowed"
            return [_Finding(location, "additional_properties_closed", self._request, message)]
        if old.closed and not new.closed:
            message = "additional properties are now allowed"
            return [_Finding(location, "additional_properties_opened", False, message)]
        if old.closed:
            return []
        return [found.under(location) for found in self.compare(old.additional, new.additional)]

    def _compare_variants(
        self, keyword: str, old: _Variants | None, new: _Variants | None
    ) -> list[_Finding]:
        """Compare ``oneOf``/``anyOf`` variants matched by canonical identity."""
        location = f"/{keyword}"
        if old is None and new is None:
            return []
        if old is None:
            message = f"{keyword} restriction introduced"
            return [_Finding(location, "composition_narrowed", self._request, message)]
        if new is None:
            message = f"{keyword} restriction dropped"
            return [_Finding(location, "composition_widened", not self._request, message)]
        findings: list[_Finding] = []
        for key in sorted(old.keys() | new.keys()):
            if key not in new:
                kind, message = "composition_narrowed", f"{keyword} variant removed: {key}"
                findings.append(_Finding(location, kind, self._request, message))
            elif key not in old:
                kind, message = "composition_widened", f"{keyword} variant added: {key}"
                findings.append(_Finding(location, kind, not self._request, message))
            else:
                index, node = old[key]
                nested = self.compare(node, new[key][1])
                findings += [found.under(f"{location}/{index}") for found in nested]
        return findings


class _OperationComparer:
    """Compare one operation that both documents declare."""

    def __init__(self, base: _Document, candidate: _Document, route: str) -> None:
        self._base = base
        self._candidate = candidate
        self._route = route
        self._old_where = f"{base.label}: {route}"
        self._new_where = f"{candidate.label}: {route}"

    def compare(self, old: _Operation, new: _Operation) -> list[_Finding]:
        """Compare two ``(path item, operation)`` pairs."""
        return [
            *self._compare_parameters(old, new),
            *self._compare_request_body(old[1], new[1]),
            *self._compare_responses(old[1], new[1]),
        ]

    def _compare_schema(
        self, old: object, new: object, location: str, request: bool
    ) -> list[_Finding]:
        """Compare two raw schemas found at ``location``."""
        comparer = _SchemaComparer(
            self._base, self._candidate, f"{self._route} {location}", request
        )
        return [found.under(location) for found in comparer.compare(old, new)]

    def _compare_parameters(self, old: _Operation, new: _Operation) -> list[_Finding]:
        """Compare the effective parameters of two operations."""
        findings: list[_Finding] = []
        old_parameters =self._base.parameters(*old, self._old_where)
        new_parameters = self._candidate.parameters(*new, self._new_where)
        for key in sorted(old_parameters.keys() | new_parameters.keys()):
            place, name = key
            location = f"/parameters/{place}{_token(name)}"
            title = f"{place} parameter {name!r}"
            before, after = old_parameters.get(key), new_parameters.get(key)
            if after is None:
                message = f"{title} was removed"
                findings.append(_Finding(location, "parameter_removed", False, message))
                continue
            need = "required" if after.required else "optional"
            if before is None:
                kind, message = f"{need}_parameter_added", f"{need} {title} was added"
                findings.append(_Finding(location, kind, after.required, message))
                continue
            if before.required != after.required:
                kind, message = f"parameter_became_{need}", f"{title} became {need}"
                findings.append(_Finding(location, kind, after.required, message))
            findings += self._compare_schema(
                before.schema, after.schema, f"{location}/schema", request=True
            )
        return findings

    def _compare_request_body(
        self, old: _Dict, new: _Dict
    ) -> list[_Finding]:
        """Compare the presence, requiredness and content of request bodies."""
        location = "/requestBody"
        before = self._base.request_body(old, self._old_where)
        after = self._candidate.request_body(new, self._new_where)
        was_required = _flag(before or {}, "required", f"{self._old_where}: 'requestBody'")
        is_required = _flag(after or {}, "required", f"{self._new_where}: 'requestBody'")
        need = "required" if is_required else "optional"
        if before is None and after is None:
            return []
        if after is None:
            message = "request body was removed"
            return [_Finding(location, "request_body_removed", True, message)]
        if before is None:
            message = f"{need} request body was added"
            return [_Finding(location, f"{need}_request_body_added", is_required, message)]
        findings: list[_Finding] = []
        if was_required != is_required:
            message = f"request body became {need}"
            findings.append(
                _Finding(location, f"request_body_became_{need}", is_required, message)
            )
        return findings + self._compare_content(before, after, location, request=True)

    def _compare_responses(
        self, old: _Dict, new: _Dict
    ) -> list[_Finding]:
        """Compare response status codes and the content of kept responses."""
        findings: list[_Finding] = []
        before = self._base.responses(old, self._old_where)
        after = self._candidate.responses(new, self._new_where)
        for status in sorted(before.keys() | after.keys()):
            location = f"/responses/{status}"
            if status not in after:
                message = f"response status {status} was removed"
                findings.append(_Finding(location, "response_status_removed", True, message))
            elif status not in before:
                message = f"response status {status} was added"
                findings.append(_Finding(location, "response_status_added", False, message))
            else:
                findings += self._compare_content(
                    before[status], after[status], location, request=False
                )
        return findings

    def _compare_content(
        self, old: _Dict, new: _Dict, location: str, request: bool
    ) -> list[_Finding]:
        """Compare the media types of a body and the schemas of kept ones."""
        findings: list[_Finding] = []
        before = self._base.content(old, f"{self._old_where} {location}")
        after = self._candidate.content(new, f"{self._new_where} {location}")
        for media_type in sorted(before.keys() | after.keys()):
            place = f"{location}/content{_token(media_type)}"
            if media_type not in after:
                message = f"media type {media_type} was removed"
                findings.append(_Finding(place, "media_type_removed", True, message))
            elif media_type not in before:
                message = f"media type {media_type} was added"
                findings.append(_Finding(place, "media_type_added", False, message))
            else:
                findings += self._compare_schema(
                    before[media_type], after[media_type], f"{place}/schema", request
                )
        return findings


def _sort_key(change: ApiChange) -> tuple[str, int, str, str, str]:
    """Return the key that defines the report order."""
    return (
        change.path,
        _METHOD_ORDER[change.method],
        change.location,
        change.kind,
        change.message,
    )


def compare_openapi_specs(
    base: Mapping[str, object], candidate: Mapping[str, object]
) -> OpenApiDiff:
    """Compare two OpenAPI 3.x documents.

    Args:
        base: The published document, as returned by :func:`json.loads`.
        candidate: The document proposed to replace it.

    Returns:
        The changes sorted by path, method in :data:`HTTP_METHODS` order,
        location, kind and message, with the ``has_breaking_changes``
        verdict.  The arguments are not modified.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a document is not JSON-compatible, is not OpenAPI
            3.x, has a malformed part that needs to be compared, or uses a
            ``$ref`` that is not local, is unresolved or is circular.
    """
    old_document = _Document(base, "base")
    new_document = _Document(candidate, "candidate")
    old_operations = old_document.operations()
    new_operations = new_document.operations()
    changes: list[ApiChange] = []
    for path, method in old_operations.keys() | new_operations.keys():
        route = f"{method.upper()} {path}"
        old, new = old_operations.get((path, method)), new_operations.get((path, method))
        if new is None:
            findings = [_Finding("", "endpoint_removed", True, f"endpoint {route} was removed")]
        elif old is None:
            findings = [_Finding("", "endpoint_added", False, f"endpoint {route} was added")]
        else:
            findings = _OperationComparer(old_document, new_document, route).compare(old, new)
        changes += [
            ApiChange(path, method, found.location, found.kind, found.breaking, found.message)
            for found in findings
        ]
    return OpenApiDiff(tuple(sorted(changes, key=_sort_key)))
