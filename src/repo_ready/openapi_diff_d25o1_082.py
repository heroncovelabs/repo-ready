"""Compare a subset of two OpenAPI 3.x documents for breaking API changes.

Pure standard library.  :func:`compare_openapi` takes the ``base`` and
``candidate`` documents as mappings and returns an :class:`OpenApiDiff`: the
sorted change records and the ``has_breaking_changes`` gate verdict.

Breaking changes:

``endpoint_removed``
    An operation (path and HTTP method) that no longer exists.
``required_parameter_added`` / ``parameter_became_required``
    A parameter the candidate requires and the base did not.
``request_body_required``
    A request body that is now required.
``request_body_removed`` / ``media_type_removed``
    A request body, or a request or response media type, that is gone.
``request_field_required``
    A request schema field that is now required, whether new or existing.
``enum_narrowed``
    An enum that lost values, or was added where any value was allowed.
``response_status_removed`` / ``response_property_removed``
    A response status code or response schema property that is gone.
``type_changed``
    Breaking only when a request accepts fewer types, or a response may
    return more types, than before (``integer`` is part of ``number``).

Non-breaking changes: ``endpoint_added``, ``optional_parameter_added``,
``parameter_removed``, ``request_body_added``, ``request_field_added``
(optional), ``request_field_removed``, ``response_status_added``,
``response_property_added`` and ``enum_widened``.

``variant_removed`` and ``variant_added`` report ``oneOf``/``anyOf``
alternatives: losing one is breaking in a request, gaining one is breaking in
a response.

Schemas are compared recursively through ``properties``, ``items`` and
``additionalProperties``.  ``allOf`` members are merged into one schema.  Each
``oneOf``/``anyOf`` alternative is merged with its sibling keywords, and the
alternatives are matched by ``$ref``, then equality, then similarity.
``readOnly`` properties are ignored in requests and ``writeOnly`` properties
in responses.  Local ``$ref`` pointers are resolved and recursive schemas are
supported.

Paths that differ only in template variable names (``/users/{id}`` and
``/users/{userId}``) are the same path; changes are reported under the
candidate's spelling.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = ["HTTP_METHODS", "ApiChange", "OpenApiDiff", "compare_openapi"]

#: Keys of a path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_EMPTY_SCHEMA: Mapping = {}

_TEMPLATE_VARIABLE = re.compile(r"\{([^{}/]*)\}")

#: The conjunction of schema objects that together describe one value.
_Parts = tuple[Mapping, ...]
#: One ``oneOf``/``anyOf`` alternative: the ``$ref`` names chosen and its parts.
_Variant = tuple[tuple[str, ...], _Parts]


@dataclass(frozen=True)
class ApiChange:
    """One difference between two OpenAPI documents.

    ``location`` names the changed element within the operation, such as
    ``parameter.query.limit``, ``response.200`` or
    ``request[application/json].user.tags[]``; it is empty for endpoints.
    """

    path: str
    method: str
    kind: str
    location: str
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes and the gate verdict."""

    changes: tuple[ApiChange, ...]
    has_breaking_changes: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "changes": [change.to_dict() for change in self.changes],
            "has_breaking_changes": self.has_breaking_changes,
        }


def _mapping(value: object, label: str) -> Mapping:
    """Return ``value`` as a mapping, treating ``None`` as empty."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object, got {type(value).__name__}")
    return value


def _resolve(document: Mapping, node: object, label: str) -> Mapping:
    """Follow local ``$ref`` pointers from ``node`` to the object they name."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{label}: only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"{label}: circular $ref {ref!r}")
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"{label}: unresolved $ref {ref!r}")
            node = node[token]
    return _mapping(node, label)


def _schema(document: Mapping, node: object, label: str) -> Mapping:
    # Boolean schemas (OpenAPI 3.1) carry no fields to compare.  Every empty
    # schema is one shared object so that recursion detection can rely on ids.
    if isinstance(node, bool):
        return _EMPTY_SCHEMA
    return _resolve(document, node, label) or _EMPTY_SCHEMA


def _types(schema: Mapping) -> frozenset[str] | None:
    """Return the declared types, or ``None`` when any type is allowed."""
    declared = schema.get("type")
    if declared is None:
        return None
    values = declared if isinstance(declared, list) else [declared]
    if not all(isinstance(value, str) for value in values):
        raise ValueError(f"schema 'type' must be a string or array of strings: {declared!r}")
    return frozenset(values)


def _covers(wide: frozenset[str] | None, narrow: frozenset[str] | None) -> bool:
    if wide is None:
        return True
    if narrow is None:
        return False
    return all(t in wide or (t == "integer" and "number" in wide) for t in narrow)


def _enum(schema: Mapping) -> set[str] | None:
    values = schema.get("enum")
    if values is None:
        return None
    if not isinstance(values, list):
        raise ValueError(f"schema 'enum' must be an array: {values!r}")
    return {json.dumps(value, sort_keys=True) for value in values}


def _parts(document: Mapping, nodes: list, label: str) -> _Parts:
    """Resolve ``nodes`` and their ``allOf`` members into distinct schemas."""
    found: dict[int, Mapping] = {}
    pending = list(nodes)
    while pending:
        schema = _schema(document, pending.pop(0), label)
        if schema is _EMPTY_SCHEMA or id(schema) in found:
            continue
        found[id(schema)] = schema
        members = schema.get("allOf", [])
        if not isinstance(members, list):
            raise ValueError(f"{label}: schema 'allOf' must be an array")
        pending.extend(members)
    return tuple(found.values())


def _ref_key(node: object) -> tuple[str, ...]:
    return (node["$ref"],) if isinstance(node, Mapping) and "$ref" in node else ()


def _variants(
    document: Mapping,
    parts: _Parts,
    label: str,
    expanded: frozenset[tuple[int, str]] = frozenset(),
) -> list[_Variant]:
    """Expand every ``oneOf``/``anyOf`` in ``parts`` into its alternatives."""
    for schema in parts:
        for keyword in ("oneOf", "anyOf"):
            marker = (id(schema), keyword)
            if keyword not in schema or marker in expanded:
                continue
            alternatives = schema[keyword]
            if not isinstance(alternatives, list) or not alternatives:
                raise ValueError(f"{label}: schema {keyword!r} must be a non-empty array")
            result: list[_Variant] = []
            for alternative in alternatives:
                merged = _parts(document, [*parts, alternative], label)
                for key, chosen in _variants(document, merged, label, expanded | {marker}):
                    result.append((_ref_key(alternative) + key, chosen))
            return result
    return [((), parts)]


def _property_names(parts: _Parts) -> set[str]:
    return {name for part in parts for name in _mapping(part.get("properties"), "'properties'")}


def _declared_types(parts: _Parts) -> frozenset[str] | None:
    """Return the types every part allows, or ``None`` when any is allowed."""
    result: frozenset[str] | None = None
    for part in parts:
        types = _types(part)
        if types is None:
            continue
        if result is None:
            result = types
        else:
            result = frozenset(
                t for t in result | types if _covers(result, {t}) and _covers(types, {t})
            )
    return result


def _allowed_values(parts: _Parts) -> set[str] | None:
    """Return the enum values every part allows, or ``None`` without an enum."""
    enums = [values for values in map(_enum, parts) if values is not None]
    return set.intersection(*enums) if enums else None


def _similarity(old: _Variant, new: _Variant) -> tuple[bool, int] | None:
    """Score how alike two variants are; ``None`` when they cannot correspond."""
    if old[0] and new[0]:
        return None
    old_types, new_types = _declared_types(old[1]), _declared_types(new[1])
    if not (
        _covers(old_types, new_types)
        or _covers(new_types, old_types)
        or old_types & new_types
    ):
        return None
    old_names, new_names = _property_names(old[1]), _property_names(new[1])
    if old_names and new_names and not old_names & new_names:
        return None
    return old_types == new_types, len(old_names & new_names)


def _match(old: list[_Variant], new: list[_Variant]) -> dict[int, int]:
    """Map indexes of ``old`` variants to the corresponding ``new`` ones."""
    matches: dict[int, int] = {}
    free = list(range(len(new)))
    def own(variant: _Variant) -> list[Mapping]:
        # The schema declaring the alternatives differs whenever any of them does.
        return [p for p in variant[1] if "oneOf" not in p and "anyOf" not in p]

    for same in (
        lambda a, b: bool(a[0]) and a[0] == b[0],
        lambda a, b: bool(own(a)) and own(a) == own(b),
    ):
        for i, variant in enumerate(old):
            if i in matches:
                continue
            found = next((j for j in free if same(variant, new[j])), None)
            if found is not None:
                matches[i] = found
                free.remove(found)
    for i, variant in enumerate(old):
        if i in matches:
            continue
        scores = [(score, -j) for j in free if (score := _similarity(variant, new[j])) is not None]
        if scores:
            matches[i] = -max(scores)[1]
            free.remove(matches[i])
    return matches


class _Comparator:
    """Collect the changes between two documents."""

    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []
        self.path = ""
        self.method = ""
        self.renamed: dict[str, str] = {}

    def add(self, kind: str, location: str, breaking: bool, detail: str) -> None:
        subject = f"{self.method.upper()} {self.path}"
        if location:
            subject = f"{subject} {location}"
        self.changes.append(
            ApiChange(self.path, self.method, kind, location, breaking, f"{subject}: {detail}")
        )

    def run(self) -> None:
        old_paths = _mapping(self.base.get("paths"), "base 'paths'")
        new_paths = _mapping(self.candidate.get("paths"), "candidate 'paths'")
        for old_path, new_path in self.path_pairs(old_paths, new_paths):
            path = old_path if new_path is None else new_path
            old_item = _resolve(self.base, old_paths.get(old_path), f"base {old_path}")
            new_item = _resolve(self.candidate, new_paths.get(new_path), f"candidate {new_path}")
            self.renamed = dict(
                zip(
                    _TEMPLATE_VARIABLE.findall(str(old_path)),
                    _TEMPLATE_VARIABLE.findall(str(new_path)),
                )
            )
            for method in HTTP_METHODS:
                self.path, self.method = path, method
                old, new = old_item.get(method), new_item.get(method)
                if old is None and new is None:
                    continue
                if new is None:
                    self.add("endpoint_removed", "", True, "endpoint was removed")
                elif old is None:
                    self.add("endpoint_added", "", False, "endpoint was added")
                else:
                    old = _mapping(old, f"base {method} {path}")
                    new = _mapping(new, f"candidate {method} {path}")
                    self.parameters(old_item, old, new_item, new)
                    self.request_body(old, new)
                    self.responses(old, new)

    def path_pairs(
        self, old_paths: Mapping, new_paths: Mapping
    ) -> list[tuple[str | None, str | None]]:
        """Pair paths by exact key first, then by template shape."""
        old = sorted(p for p in old_paths if not str(p).startswith("x-"))
        new = sorted(p for p in new_paths if not str(p).startswith("x-"))
        pairs: list[tuple[str | None, str | None]] = [(p, p) for p in old if p in new]
        unmatched = [p for p in new if p not in old]
        for path in (p for p in old if p not in new):
            shape = _TEMPLATE_VARIABLE.sub("{}", str(path))
            found = next(
                (p for p in unmatched if _TEMPLATE_VARIABLE.sub("{}", str(p)) == shape), None
            )
            if found is not None:
                unmatched.remove(found)
            pairs.append((path, found))
        return pairs + [(None, p) for p in unmatched]

    def _parameter_map(
        self, document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], tuple[bool, Mapping]]:
        """Map ``(in, name)`` to ``(required, parameter)``; operation entries win."""
        result: dict[tuple[str, str], tuple[bool, Mapping]] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            if declared is None:
                continue
            if not isinstance(declared, list):
                raise ValueError(f"{self.path}: 'parameters' must be an array")
            for entry in declared:
                parameter = _resolve(document, entry, f"{self.path} parameter")
                name, location = parameter.get("name"), parameter.get("in")
                if not isinstance(name, str) or not isinstance(location, str):
                    raise ValueError(f"{self.path}: parameter needs string 'name' and 'in'")
                required = location == "path" or parameter.get("required") is True
                result[(location, name)] = (required, parameter)
        return result

    def parameters(
        self, old_item: Mapping, old: Mapping, new_item: Mapping, new: Mapping
    ) -> None:
        before = {
            (where, self.renamed.get(name, name) if where == "path" else name): value
            for (where, name), value in self._parameter_map(self.base, old_item, old).items()
        }
        after = self._parameter_map(self.candidate, new_item, new)
        for key in sorted(set(before) | set(after)):
            location = f"parameter.{key[0]}.{key[1]}"
            if key not in after:
                self.add("parameter_removed", location, False, "parameter was removed")
                continue
            required, parameter = after[key]
            if key not in before:
                kind = "required_parameter_added" if required else "optional_parameter_added"
                self.add(kind, location, required, "parameter was added")
                continue
            was_required, old_parameter = before[key]
            if required and not was_required:
                self.add("parameter_became_required", location, True, "parameter is now required")
            self.schema(
                [old_parameter.get("schema")], [parameter.get("schema")], location, True, set()
            )

    def request_body(self, old: Mapping, new: Mapping) -> None:
        before = _resolve(self.base, old.get("requestBody"), f"{self.path} requestBody")
        after = _resolve(self.candidate, new.get("requestBody"), f"{self.path} requestBody")
        required = after.get("required") is True
        if required and before.get("required") is not True:
            self.add("request_body_required", "request", True, "request body is now required")
        elif after and not before:
            self.add("request_body_added", "request", False, "optional request body was added")
        if before and not after:
            self.add("request_body_removed", "request", True, "request body was removed")
        elif before:
            self.content(before, after, "request", True)

    def responses(self, old: Mapping, new: Mapping) -> None:
        before, after = (
            {
                str(status): response
                for status, response in _mapping(
                    operation.get("responses"), f"{self.path} 'responses'"
                ).items()
                if not str(status).startswith("x-")
            }
            for operation in (old, new)
        )
        for status in sorted(set(before) | set(after)):
            location = f"response.{status}"
            if status not in after:
                self.add("response_status_removed", location, True, "status code was removed")
            elif status not in before:
                self.add("response_status_added", location, False, "status code was added")
            else:
                self.content(
                    _resolve(self.base, before[status], f"{self.path} {location}"),
                    _resolve(self.candidate, after[status], f"{self.path} {location}"),
                    location,
                    False,
                )

    def content(self, old: Mapping, new: Mapping, prefix: str, request: bool) -> None:
        before = _mapping(old.get("content"), f"{self.path} {prefix} content")
        after = _mapping(new.get("content"), f"{self.path} {prefix} content")
        for media in sorted(before):
            location = f"{prefix}[{media}]"
            old_schema = _mapping(before[media], f"{self.path} {location}").get("schema")
            if media in after:
                new_schema = _mapping(after[media], f"{self.path} {location}").get("schema")
                self.schema([old_schema], [new_schema], location, request, set())
                continue
            self.add("media_type_removed", location, True, "media type was removed")
            if not request:
                # Also name each response property lost with the media type.
                start = len(self.changes)
                self.schema([old_schema], [], location, False, set())
                self.changes[start:] = [
                    change
                    for change in self.changes[start:]
                    if change.kind == "response_property_removed"
                ]

    def schema(
        self,
        old_nodes: list,
        new_nodes: list,
        location: str,
        request: bool,
        active: set[tuple[frozenset[int], frozenset[int]]],
    ) -> None:
        """Compare two schemas, each given as the nodes that must all hold.

        ``active`` holds the pairs currently being compared.
        """
        label = f"{self.path} {location}"
        old = _parts(self.base, old_nodes, label)
        new = _parts(self.candidate, new_nodes, label)
        old_variants = _variants(self.base, old, label)
        new_variants = _variants(self.candidate, new, label)
        composed = any("oneOf" in part or "anyOf" in part for part in old + new)
        if not (composed and old and new):
            for _, old_parts in old_variants:
                for _, new_parts in new_variants:
                    self._compare(old_parts, new_parts, location, request, active)
            return
        # A side without alternatives can still be matched by its ``$ref``.
        if len(old_variants) == 1 and not old_variants[0][0] and len(old_nodes) == 1:
            old_variants = [(_ref_key(old_nodes[0]), old_variants[0][1])]
        if len(new_variants) == 1 and not new_variants[0][0] and len(new_nodes) == 1:
            new_variants = [(_ref_key(new_nodes[0]), new_variants[0][1])]
        matches = _match(old_variants, new_variants)
        for index, (key, parts) in enumerate(old_variants):
            if index in matches:
                matched = new_variants[matches[index]][1]
                self._compare(parts, matched, location, request, active)
            else:
                name = " ".join(key) or f"inline {index + 1}"
                detail = f"alternative {name} was removed"
                self.add("variant_removed", location, request, detail)
        for index, (key, _) in enumerate(new_variants):
            if index not in matches.values():
                name = " ".join(key) or f"inline {index + 1}"
                detail = f"alternative {name} was added"
                self.add("variant_added", location, not request, detail)

    def _compare(
        self,
        old: _Parts,
        new: _Parts,
        location: str,
        request: bool,
        active: set[tuple[frozenset[int], frozenset[int]]],
    ) -> None:
        """Compare two merged schemas whose alternatives are already chosen."""
        pair = (frozenset(map(id, old)), frozenset(map(id, new)))
        if pair in active:
            return
        active.add(pair)
        self._types_and_enum(old, new, location, request)
        self._properties(old, new, location, request, active)
        for keyword, suffix in (("items", "[]"), ("additionalProperties", "{}")):
            before, after = (
                [part[keyword] for part in side if isinstance(part.get(keyword), Mapping)]
                for side in (old, new)
            )
            if before or after:
                self.schema(before, after, location + suffix, request, active)
        active.discard(pair)

    def _types_and_enum(self, old: _Parts, new: _Parts, location: str, request: bool) -> None:
        old_types, new_types = _declared_types(old), _declared_types(new)
        if old_types != new_types:
            compatible = (
                _covers(new_types, old_types) if request else _covers(old_types, new_types)
            )
            self.add("type_changed", location, not compatible, "type changed")
        old_enum, new_enum = _allowed_values(old), _allowed_values(new)
        if new_enum is not None and (old_enum is None or old_enum - new_enum):
            removed = ", ".join(sorted((old_enum or set()) - new_enum))
            detail = f"enum removed {removed}" if old_enum is not None else "enum was added"
            self.add("enum_narrowed", location, True, detail)
        elif old_enum is not None and (new_enum is None or new_enum - old_enum):
            self.add("enum_widened", location, False, "enum was widened")

    def _fields(
        self, document: Mapping, parts: _Parts, location: str, request: bool
    ) -> tuple[dict[str, list], set[str]]:
        """Return the properties and required names visible in this direction."""
        label = f"{self.path} {location}"
        properties: dict[str, list] = {}
        required: set[str] = set()
        for part in parts:
            declared = _mapping(part.get("properties"), f"{label} 'properties'")
            for name, node in declared.items():
                properties.setdefault(name, []).append(node)
            names = part.get("required", [])
            if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
                raise ValueError(f"{label}: schema 'required' must be an array of strings")
            required.update(names)
        flag = "readOnly" if request else "writeOnly"
        hidden = {
            name
            for name, nodes in properties.items()
            if any(part.get(flag) is True for part in _parts(document, nodes, label))
        }
        visible = {name: nodes for name, nodes in properties.items() if name not in hidden}
        return visible, required - hidden

    def _properties(
        self,
        old: _Parts,
        new: _Parts,
        location: str,
        request: bool,
        active: set[tuple[frozenset[int], frozenset[int]]],
    ) -> None:
        before, was_required = self._fields(self.base, old, location, request)
        after, now_required = self._fields(self.candidate, new, location, request)
        newly_required = now_required - was_required if request else set()
        for name in sorted(set(before) | set(after) | newly_required):
            child = f"{location}.{name}"
            if name in newly_required:
                self.add("request_field_required", child, True, "field is now required")
            if name in before and name in after:
                self.schema(before[name], after[name], child, request, active)
            elif name in before:
                if request:
                    self.add("request_field_removed", child, False, "field was removed")
                else:
                    self.add("response_property_removed", child, True, "property was removed")
            elif name in after and name not in newly_required:
                if request:
                    self.add("request_field_added", child, False, "optional field was added")
                else:
                    self.add("response_property_added", child, False, "property was added")


def _sort_key(change: ApiChange) -> tuple:
    return (
        change.path,
        HTTP_METHODS.index(change.method),
        change.location,
        change.kind,
        change.message,
    )


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare the ``base`` and ``candidate`` OpenAPI documents.

    Args:
        base: The previous document.
        candidate: The proposed document.

    Returns:
        The changes sorted by path, method, location and kind, with
        ``has_breaking_changes`` true when any of them is breaking.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a compared part of a document is malformed, or a
            ``$ref`` is not local, is circular or cannot be resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    comparator = _Comparator(base, candidate)
    comparator.run()
    # Alternatives sharing a field can report the same change more than once.
    changes = tuple(sorted(set(comparator.changes), key=_sort_key))
    return OpenApiDiff(changes, any(change.breaking for change in changes))
