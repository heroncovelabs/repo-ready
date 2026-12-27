"""Compare two OpenAPI 3.x documents and classify every change found.

Pure standard library.  :func:`compare_openapi_specs` takes a base and a
candidate document, as returned by :func:`json.loads`, and returns an
:class:`OpenApiDiff`: sorted :class:`OpenApiChange` records plus the
``has_breaking_changes`` verdict a release gate can act on.

Rules
-----
``request`` covers parameters and request bodies, ``response`` covers
response bodies.  "Either" means both.

===========================  =========  =======================================
Change                       Where      Breaking
===========================  =========  =======================================
endpoint removed / added                yes / no
parameter added              request    when required (path ones always are)
parameter became required    request    yes (became optional: no)
parameter removed            request    no, servers ignore it
request body added           request    when required
request body removed         request    yes
request body became required request    yes (became optional: no)
media type removed / added   either     yes / no
response status removed      response   yes (added: no)
property added               either     when required in a request
property removed             either     in responses, and in requests whose
                                        schema now forbids unknown properties
property became required     either     in requests
property became optional     either     in responses
enum narrowed / widened      either     yes / no
enum added                   either     in requests
type changed                 either     when a request accepts fewer types or a
                                        response may return more
unknown properties forbidden either     in requests
``oneOf``/``anyOf`` variant  either     removed from a request or added to a
                                        response
composition added or dropped either     yes, the two sides are not comparable
===========================  =========  =======================================

Schemas are compared recursively through ``properties``, ``items``,
``additionalProperties``, ``allOf`` (merged) and ``oneOf``/``anyOf``.  Local
``$ref`` pointers are resolved, and recursive schemas are supported.
``readOnly`` properties are ignored in requests and ``writeOnly`` ones in
responses.

Paths and media types are matched by name, so renaming a path template
parameter is a removed plus an added endpoint.  Everything else, such as
security, servers, response headers, ``format`` and length or range limits, is
outside the supported subset and is not reported.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass, field
from urllib.parse import unquote

__all__ = ["HTTP_METHODS", "OpenApiChange", "OpenApiDiff", "compare_openapi_specs"]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_ALL_TYPES = frozenset({"array", "boolean", "integer", "null", "number", "object", "string"})

#: Stand-ins for an absent (or ``true``) schema and for the ``false`` schema.
_ANY_SCHEMA: Mapping[str, object] = {}
_NO_SCHEMA: Mapping[str, object] = {"enum": []}

#: How often one pair of schemas is expanded within a single body or parameter.
#: Densely recursive documents would otherwise take exponential time.  The first
#: expansion reports every change, so the limit never affects the verdict.
_MAX_EXPANSIONS = 25


@dataclass(frozen=True)
class OpenApiChange:
    """One difference between the base and the candidate document.

    ``method`` is the lower-case HTTP method.  ``location`` is a JSON-pointer
    style position inside the operation, for example
    ``/requestBody/application~1json/properties/name``; it is empty when the
    change concerns the whole endpoint.
    """

    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        """Return the record as a JSON-serialisable dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """All changes, sorted by path, method, location, kind and message."""

    changes: tuple[OpenApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        """Whether at least one change is breaking."""
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        """Return the verdict and the records as a JSON-serialisable dictionary."""
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _expect_mapping(value: object, where: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise ValueError(f"{where} must be an object, got {type(value).__name__}")
    return value


def _child_mapping(node: Mapping, key: str, where: str) -> Mapping:
    """Return the object stored under ``key``, or an empty one when absent."""
    return _expect_mapping(node.get(key, {}), f"{where}: '{key}'")


def _child_list(node: Mapping, key: str, where: str) -> list:
    """Return the array stored under ``key``, or an empty one when absent."""
    value = node.get(key, [])
    if not isinstance(value, list):
        raise ValueError(f"{where}: '{key}' must be an array, got {type(value).__name__}")
    return value


def _join(location: str, *segments: str) -> str:
    """Append JSON-pointer escaped ``segments`` to ``location``."""
    escaped = (segment.replace("~", "~0").replace("/", "~1") for segment in segments)
    return "/".join([location, *escaped])


def _canonical(value: object, where: str) -> str:
    """Return JSON text that is equal for equal JSON values (``1`` and ``1.0``)."""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    except TypeError as error:
        raise ValueError(f"{where}: enum value is not valid JSON: {error}") from None


class _Schema:
    """A schema with its ``$ref`` and ``allOf`` parts merged.

    ``parts`` are mappings owned by the document, so their identities stay
    valid for as long as the document does.
    """

    def __init__(self, parts: list[Mapping], where: str) -> None:
        self.parts = parts
        self.where = where

    @property
    def identity(self) -> tuple[int, ...]:
        return tuple(id(part) for part in self.parts)

    def flagged(self, keyword: str) -> bool:
        return any(part.get(keyword) is True for part in self.parts)

    def types(self) -> frozenset[str]:
        """Return the accepted JSON types; ``number`` includes ``integer``."""
        accepted = _ALL_TYPES
        declared = False
        for part in self.parts:
            if "type" not in part:
                continue
            declared = True
            names = part["type"] if isinstance(part["type"], list) else [part["type"]]
            for name in names:
                if not isinstance(name, str) or name not in _ALL_TYPES:
                    raise ValueError(f"{self.where}: unknown schema type {name!r}")
            allowed = set(names)
            if "number" in allowed:
                allowed.add("integer")
            if part.get("nullable") is True:
                allowed.add("null")
            accepted = accepted & allowed
        if not declared and any("properties" in part for part in self.parts):
            return frozenset({"object"})
        if not declared and any("items" in part for part in self.parts):
            return frozenset({"array"})
        return accepted

    def enum(self) -> frozenset[str] | None:
        """Return the allowed values as JSON text, or ``None`` if unrestricted."""
        allowed: frozenset[str] | None = None
        for part in self.parts:
            restrictions = []
            if "enum" in part:
                restrictions.append(_child_list(part, "enum", self.where))
            if "const" in part:
                restrictions.append([part["const"]])
            for values in restrictions:
                texts = frozenset(_canonical(value, self.where) for value in values)
                allowed = texts if allowed is None else allowed & texts
        return allowed

    def properties(self) -> dict[str, tuple[object, ...]]:
        """Map each property to its raw schemas, one per part declaring it."""
        result: dict[str, tuple[object, ...]] = {}
        for part in self.parts:
            for name, node in _child_mapping(part, "properties", self.where).items():
                result[name] = (*result.get(name, ()), node)
        for name in self.required():
            result.setdefault(name, (_ANY_SCHEMA,))
        return result

    def required(self) -> set[str]:
        names: set[str] = set()
        for part in self.parts:
            for name in _child_list(part, "required", self.where):
                if not isinstance(name, str):
                    raise ValueError(f"{self.where}: 'required' must list strings, got {name!r}")
                names.add(name)
        return names

    def children(self, keyword: str) -> tuple[object, ...]:
        """Return the raw schemas stored under ``keyword``."""
        return tuple(part[keyword] for part in self.parts if keyword in part)

    def variants(self) -> dict[str, object]:
        """Map a stable label to each ``oneOf``/``anyOf`` alternative.

        Labels come from the reference, title or type rather than the
        position, so reordering alternatives is not a change.
        """
        result: dict[str, object] = {}
        seen: Counter[str] = Counter()
        for part in self.parts:
            for keyword in ("oneOf", "anyOf"):
                for node in _child_list(part, keyword, self.where):
                    label = "schema"
                    if isinstance(node, Mapping):
                        if "$ref" in node:
                            label = str(node["$ref"]).rsplit("/", 1)[-1]
                        else:
                            label = str(node.get("title", node.get("type", label)))
                    seen[label] += 1
                    result[label if seen[label] == 1 else f"{label}#{seen[label]}"] = node
        return result


class _Document:
    """A validated OpenAPI 3.x document that can resolve its own references."""

    def __init__(self, root: object, label: str) -> None:
        if not isinstance(root, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(root).__name__}")
        version = root.get("openapi")
        if not isinstance(version, str) or not version.startswith("3."):
            raise ValueError(f"{label}: 'openapi' must be a 3.x version string, got {version!r}")
        self.root = root
        self.label = label
        self.ref_siblings_apply = not version.startswith("3.0")

    def resolve(self, node: object, where: str) -> object:
        """Follow local ``$ref`` pointers from ``node`` to the value they name."""
        seen: set[str] = set()
        while isinstance(node, Mapping) and "$ref" in node:
            ref = node["$ref"]
            if not isinstance(ref, str) or not ref.startswith("#/"):
                raise ValueError(f"{where}: only local $ref pointers are supported, got {ref!r}")
            if ref in seen:
                raise ValueError(f"{where}: circular $ref {ref!r}")
            seen.add(ref)
            node = self._lookup(ref, where)
        return node

    def _lookup(self, ref: str, where: str) -> object:
        node: object = self.root
        for raw in ref[2:].split("/"):
            token = unquote(raw).replace("~1", "/").replace("~0", "~")
            if isinstance(node, Mapping) and token in node:
                node = node[token]
            elif isinstance(node, list) and token.isdecimal() and int(token) < len(node):
                node = node[int(token)]
            else:
                raise ValueError(f"{where}: unresolved $ref {ref!r}")
        return node

    def resolve_mapping(self, node: object, where: str) -> Mapping:
        return _expect_mapping(self.resolve(node, where), where)

    def schema(self, nodes: tuple[object, ...], where: str) -> _Schema:
        """Merge raw schema ``nodes`` with everything they reference via ``allOf``."""
        parts: list[Mapping] = []
        seen: set[int] = set()
        pending = list(reversed(nodes))
        while pending:
            node = pending.pop()
            if isinstance(node, bool):
                node = _ANY_SCHEMA if node else _NO_SCHEMA
            if not isinstance(node, Mapping):
                raise ValueError(
                    f"{where}: schema must be an object or boolean, got {type(node).__name__}"
                )
            if id(node) in seen:
                continue
            seen.add(id(node))
            if "$ref" in node:
                pending.append(self.resolve(node, where))
                if not self.ref_siblings_apply:
                    continue
            parts.append(node)
            pending.extend(reversed(_child_list(node, "allOf", where)))
        return _Schema(parts, where)

    def endpoints(self) -> dict[tuple[str, str], tuple[Mapping, Mapping]]:
        """Map ``(path, method)`` to its path item and operation."""
        result: dict[tuple[str, str], tuple[Mapping, Mapping]] = {}
        for path, node in _child_mapping(self.root, "paths", self.label).items():
            if not isinstance(path, str):
                raise ValueError(f"{self.label}: path must be a string, got {path!r}")
            if path.startswith("x-"):
                continue
            where = f"{self.label} {path}"
            item = self.resolve_mapping(node, where)
            for method in HTTP_METHODS:
                if method in item:
                    operation = _expect_mapping(item[method], f"{where} {method}")
                    result[(path, method)] = (item, operation)
        return result

    def parameters(
        self, item: Mapping, operation: Mapping, where: str
    ) -> dict[tuple[str, str], Mapping]:
        """Map ``(location, name)`` to each effective parameter of an operation."""
        result: dict[tuple[str, str], Mapping] = {}
        for owner in (item, operation):
            for node in _child_list(owner, "parameters", where):
                parameter = self.resolve_mapping(node, f"{where}: parameter")
                name, location = parameter.get("name"), parameter.get("in")
                if not isinstance(name, str) or not isinstance(location, str):
                    raise ValueError(f"{where}: parameter needs string 'name' and 'in'")
                # HTTP header names are case-insensitive.
                key = name.lower() if location == "header" else name
                result[(location, key)] = parameter
        return result

    def content(self, body: Mapping, where: str) -> dict[str, object]:
        """Map each lower-case media type of ``body`` to its raw schema."""
        return {
            str(name).lower(): _expect_mapping(media, f"{where} {name}").get("schema", _ANY_SCHEMA)
            for name, media in _child_mapping(body, "content", where).items()
        }

    def parameter_schema(self, parameter: Mapping, where: str) -> object:
        """Return a parameter's raw schema, from ``schema`` or its one media type."""
        if "schema" in parameter:
            return parameter["schema"]
        return next(iter(self.content(parameter, where).values()), _ANY_SCHEMA)

    def responses(self, operation: Mapping, where: str) -> dict[str, Mapping]:
        """Map each status code, as an upper-case string, to its response."""
        return {
            str(status).upper(): self.resolve_mapping(node, f"{where}: response {status}")
            for status, node in _child_mapping(operation, "responses", where).items()
            if not str(status).startswith("x-")
        }


def _parameter_required(parameter: Mapping) -> bool:
    return parameter["in"] == "path" or parameter.get("required") is True


def _names(texts: frozenset[str]) -> str:
    return ", ".join(sorted(texts))


@dataclass
class _OperationComparer:
    """Collects the changes between two versions of one operation."""

    base: _Document
    candidate: _Document
    path: str
    method: str
    changes: list[OpenApiChange] = field(default_factory=list)
    _expansions: Counter = field(default_factory=Counter)

    @property
    def _base_where(self) -> str:
        return f"{self.base.label} {self.method.upper()} {self.path}"

    @property
    def _candidate_where(self) -> str:
        return f"{self.candidate.label} {self.method.upper()} {self.path}"

    def _add(self, location: str, kind: str, breaking: bool, message: str) -> None:
        self.changes.append(
            OpenApiChange(self.path, self.method, location, kind, breaking, message)
        )

    def compare(
        self, old: tuple[Mapping, Mapping], new: tuple[Mapping, Mapping]
    ) -> list[OpenApiChange]:
        """Compare two ``(path item, operation)`` pairs."""
        self._compare_parameters(
            self.base.parameters(*old, self._base_where),
            self.candidate.parameters(*new, self._candidate_where),
        )
        self._compare_request_body(old[1], new[1])
        self._compare_responses(old[1], new[1])
        return self.changes

    def _compare_parameters(
        self,
        old: dict[tuple[str, str], Mapping],
        new: dict[tuple[str, str], Mapping],
    ) -> None:
        for key in sorted(old.keys() | new.keys()):
            where = _join("/parameters", *key)
            label = f"{key[0]} parameter {key[1]!r}"
            if key not in new:
                self._add(where, "parameter_removed", False, f"{label} was removed")
                continue
            required = _parameter_required(new[key])
            if key not in old:
                need = "required" if required else "optional"
                self._add(where, f"{need}_parameter_added", required, f"{need} {label} was added")
                continue
            if required != _parameter_required(old[key]):
                need = "required" if required else "optional"
                self._add(where, f"parameter_became_{need}", required, f"{label} became {need}")
            self._compare_root_schema(
                self.base.parameter_schema(old[key], self._base_where),
                self.candidate.parameter_schema(new[key], self._candidate_where),
                where,
                request=True,
            )

    def _compare_request_body(self, old_operation: Mapping, new_operation: Mapping) -> None:
        where = "/requestBody"
        in_old, in_new = "requestBody" in old_operation, "requestBody" in new_operation
        if not in_new:
            if in_old:
                self._add(where, "request_body_removed", True, "request body was removed")
            return
        new = self.candidate.resolve_mapping(
            new_operation["requestBody"], f"{self._candidate_where}: request body"
        )
        required = new.get("required") is True
        need = "required" if required else "optional"
        if not in_old:
            self._add(
                where, f"{need}_request_body_added", required, f"{need} request body was added"
            )
            return
        old = self.base.resolve_mapping(
            old_operation["requestBody"], f"{self._base_where}: request body"
        )
        if required != (old.get("required") is True):
            self._add(
                where, f"request_body_became_{need}", required, f"request body became {need}"
            )
        self._compare_content(old, new, where, request=True)

    def _compare_responses(self, old_operation: Mapping, new_operation: Mapping) -> None:
        old = self.base.responses(old_operation, self._base_where)
        new = self.candidate.responses(new_operation, self._candidate_where)
        for status in sorted(old.keys() | new.keys()):
            where = _join("/responses", status)
            if status not in new:
                self._add(where, "response_removed", True, f"response {status} was removed")
            elif status not in old:
                self._add(where, "response_added", False, f"response {status} was added")
            else:
                self._compare_content(old[status], new[status], where, request=False)

    def _compare_content(
        self, old_body: Mapping, new_body: Mapping, where: str, *, request: bool
    ) -> None:
        old = self.base.content(old_body, f"{self._base_where}: {where}")
        new = self.candidate.content(new_body, f"{self._candidate_where}: {where}")
        for media in sorted(old.keys() | new.keys()):
            location = _join(where, media)
            if media not in new:
                self._add(location, "media_type_removed", True, f"media type {media} was removed")
            elif media not in old:
                self._add(location, "media_type_added", False, f"media type {media} was added")
            else:
                self._compare_root_schema(old[media], new[media], location, request=request)

    def _compare_root_schema(
        self, old: object, new: object, where: str, *, request: bool
    ) -> None:
        self._expansions.clear()
        self._compare_schema((old,), (new,), where, request, frozenset())

    def _compare_schema(
        self,
        old_nodes: tuple[object, ...],
        new_nodes: tuple[object, ...],
        where: str,
        request: bool,
        active: frozenset,
    ) -> None:
        """Compare two schemas; ``active`` holds the pairs being compared above."""
        old = self.base.schema(old_nodes, f"{self._base_where}: {where}")
        new = self.candidate.schema(new_nodes, f"{self._candidate_where}: {where}")
        pair = (old.identity, new.identity)
        if pair in active or self._expansions[pair] >= _MAX_EXPANSIONS:
            return
        self._expansions[pair] += 1

        self._compare_enum(old.enum(), new.enum(), where, request)
        if not self._compare_types(old.types(), new.types(), where, request):
            return
        for old_child, new_child, location in self._child_pairs(old, new, where, request):
            self._compare_schema(old_child, new_child, location, request, active | {pair})

    def _compare_types(
        self, old: frozenset[str], new: frozenset[str], where: str, request: bool
    ) -> bool:
        """Report a type change; return whether the two still have a type in common."""
        if old != new:
            breaking = bool(old - new if request else new - old)
            before = "any" if old == _ALL_TYPES else _names(old)
            after = "any" if new == _ALL_TYPES else _names(new)
            self._add(where, "type_changed", breaking, f"type changed from {before} to {after}")
        return bool(old & new)

    def _compare_enum(
        self, old: frozenset[str] | None, new: frozenset[str] | None, where: str, request: bool
    ) -> None:
        if old is None:
            if new is not None:
                self._add(
                    where, "enum_added", request, f"values are now restricted to {_names(new)}"
                )
            return
        if new is None:
            self._add(where, "enum_widened", False, "values are no longer restricted")
            return
        if old - new:
            self._add(where, "enum_narrowed", True, f"enum no longer allows {_names(old - new)}")
        if new - old:
            self._add(where, "enum_widened", False, f"enum now also allows {_names(new - old)}")

    def _child_pairs(
        self, old: _Schema, new: _Schema, where: str, request: bool
    ) -> Iterator[tuple[tuple[object, ...], tuple[object, ...], str]]:
        """Report added and removed children and yield the ones to compare."""
        yield from self._property_pairs(old, new, where, request)
        yield from self._variant_pairs(old, new, where, request)
        old_items, new_items = old.children("items"), new.children("items")
        if old_items or new_items:
            yield old_items or (_ANY_SCHEMA,), new_items or (_ANY_SCHEMA,), _join(where, "items")

        old_extra = old.children("additionalProperties")
        new_extra = new.children("additionalProperties")
        location = _join(where, "additionalProperties")
        if False in old_extra:
            return
        if False in new_extra:
            self._add(
                location, "additional_properties_forbidden", request,
                "unknown properties are now forbidden",
            )
        elif old_extra or new_extra:
            yield old_extra or (_ANY_SCHEMA,), new_extra or (_ANY_SCHEMA,), location

    def _property_pairs(
        self, old: _Schema, new: _Schema, where: str, request: bool
    ) -> Iterator[tuple[tuple[object, ...], tuple[object, ...], str]]:
        old_properties = self._visible_properties(self.base, old, request)
        new_properties = self._visible_properties(self.candidate, new, request)
        old_required, new_required = old.required(), new.required()
        closed = False in new.children("additionalProperties")
        for name in sorted(old_properties.keys() | new_properties.keys()):
            location = _join(where, "properties", name)
            label = f"{'request' if request else 'response'} property {name!r}"
            required = name in new_required
            need = "required" if required else "optional"
            if name not in new_properties:
                self._add(
                    location, "property_removed", closed or not request, f"{label} was removed"
                )
                continue
            if name not in old_properties:
                self._add(
                    location, f"{need}_property_added", request and required,
                    f"{need} {label} was added",
                )
                continue
            if required != (name in old_required):
                self._add(
                    location, f"property_became_{need}", required == request,
                    f"{label} became {need}",
                )
            yield old_properties[name], new_properties[name], location

    @staticmethod
    def _visible_properties(
        document: _Document, schema: _Schema, request: bool
    ) -> dict[str, tuple[object, ...]]:
        """Return the properties that can appear in this direction."""
        hidden = "readOnly" if request else "writeOnly"
        return {
            name: nodes
            for name, nodes in schema.properties().items()
            if not document.schema(nodes, f"{schema.where}: property {name!r}").flagged(hidden)
        }

    def _variant_pairs(
        self, old: _Schema, new: _Schema, where: str, request: bool
    ) -> Iterator[tuple[tuple[object, ...], tuple[object, ...], str]]:
        old_variants, new_variants = old.variants(), new.variants()
        if bool(old_variants) != bool(new_variants):
            verb = "added" if new_variants else "removed"
            self._add(where, "composition_changed", True, f"oneOf/anyOf composition was {verb}")
            return
        for label in sorted(old_variants.keys() | new_variants.keys()):
            location = _join(where, "variants", label)
            if label not in new_variants:
                self._add(location, "variant_removed", request, f"variant {label} was removed")
            elif label not in old_variants:
                self._add(location, "variant_added", not request, f"variant {label} was added")
            else:
                yield (old_variants[label],), (new_variants[label],), location


def _sort_key(change: OpenApiChange) -> tuple[str, str, str, str, str]:
    return (change.path, change.method, change.location, change.kind, change.message)


def compare_openapi_specs(
    base: Mapping[str, object], candidate: Mapping[str, object]
) -> OpenApiDiff:
    """Return the classified changes from ``base`` to ``candidate``.

    Args:
        base: The published OpenAPI 3.x document.
        candidate: The proposed OpenAPI 3.x document.

    Returns:
        The sorted changes and the ``has_breaking_changes`` verdict.  The
        result depends only on the documents' contents, not on key order, and
        neither document is modified.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a document is not OpenAPI 3.x, a compared part of it
            is malformed, or a ``$ref`` is external, circular or unresolved.
    """
    base_document = _Document(base, "base")
    candidate_document = _Document(candidate, "candidate")
    old, new = base_document.endpoints(), candidate_document.endpoints()
    changes: list[OpenApiChange] = []
    for path, method in sorted(old.keys() | new.keys()):
        endpoint = (path, method)
        route = f"{method.upper()} {path}"
        if endpoint not in new:
            changes.append(
                OpenApiChange(path, method, "", "endpoint_removed", True, f"{route} was removed")
            )
        elif endpoint not in old:
            changes.append(
                OpenApiChange(path, method, "", "endpoint_added", False, f"{route} was added")
            )
        else:
            comparer = _OperationComparer(base_document, candidate_document, path, method)
            changes.extend(comparer.compare(old[endpoint], new[endpoint]))
    return OpenApiDiff(tuple(sorted(changes, key=_sort_key)))
