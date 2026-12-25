"""Compare two OpenAPI 3.x documents and classify breaking and non-breaking changes.

Pure standard library.  :func:`diff_openapi` compares a ``base`` document with a
``candidate`` document over the subset of OpenAPI that most clients depend on:

* endpoints: every path and HTTP method pair,
* parameters: identified by location (``in``) and ``name``,
* request bodies: the schema of each media type both documents declare,
* responses: status codes and the schema of each media type both declare.

Schemas are compared recursively through ``properties`` and array ``items``;
local ``$ref`` pointers such as ``#/components/schemas/User`` are resolved, and
recursive schemas are compared once per pair of references.

Classification (:data:`BREAKING` or :data:`NON_BREAKING`):

``endpoint_removed`` / ``endpoint_added``
    A path and method pair disappeared (breaking) or appeared (non-breaking).
``required_parameter_added`` / ``parameter_became_required``
    A parameter is now required that was absent or optional before (breaking).
``optional_parameter_added`` / ``parameter_removed``
    Non-breaking: existing requests remain valid.
``required_request_field_added`` / ``request_field_became_required``
    A request schema field is now required that was absent or optional (breaking).
``optional_request_field_added`` / ``request_field_removed``
    Non-breaking: existing requests remain valid.
``response_removed`` / ``response_added``
    A response status code disappeared (breaking) or appeared (non-breaking).
``response_property_removed`` / ``response_property_added``
    A response schema property disappeared (breaking) or appeared (non-breaking).
``enum_narrowed`` / ``enum_widened``
    Allowed ``enum`` values were removed (breaking) or added (non-breaking).
``type_changed``
    A schema's ``type`` changed (breaking).

Change records are sorted by path, method, location and kind, so the result
depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "Change",
    "DiffResult",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non_breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True, order=True)
class Change:
    """One difference between two OpenAPI documents.

    ``location`` names where in the operation the change is, for example
    ``parameters.query.limit``, ``requestBody.application/json.address.zip``
    or ``responses.200.application/json.items[].id``; it is empty for
    endpoint-level changes.  Field order is the sort order.
    """

    path: str
    method: str
    location: str
    kind: str
    severity: str
    message: str

    @property
    def is_breaking(self) -> bool:
        return self.severity == BREAKING

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class DiffResult:
    """Sorted change records and the gate verdict derived from them."""

    changes: tuple[Change, ...]

    @property
    def breaking_changes(self) -> tuple[Change, ...]:
        return tuple(change for change in self.changes if change.is_breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.is_breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _resolve(document: Mapping, node: object) -> tuple[object, str | None]:
    """Follow local ``$ref`` pointers; return the target and the last ref followed."""
    ref_followed = None
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"circular $ref {ref!r}")
        seen.add(ref)
        ref_followed = ref
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"unresolved $ref {ref!r}")
            node = node[token]
    return node, ref_followed


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []
        self.path = ""
        self.method = ""

    def record(self, location: str, kind: str, severity: str, message: str) -> None:
        self.changes.append(Change(self.path, self.method, location, kind, severity, message))

    def run(self) -> DiffResult:
        base_paths = _mapping(self.base.get("paths"))
        candidate_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(set(base_paths) | set(candidate_paths)):
            base_item = _mapping(_resolve(self.base, base_paths.get(path))[0])
            candidate_item = _mapping(_resolve(self.candidate, candidate_paths.get(path))[0])
            for method in HTTP_METHODS:
                self.path, self.method = path, method
                route = f"{method.upper()} {path}"
                if method in base_item and method not in candidate_item:
                    self.record("", "endpoint_removed", BREAKING, f"{route} was removed")
                elif method in candidate_item and method not in base_item:
                    self.record("", "endpoint_added", NON_BREAKING, f"{route} was added")
                elif method in base_item:
                    self.compare_operation(base_item, candidate_item)
        return DiffResult(tuple(sorted(self.changes)))

    def compare_operation(self, base_item: Mapping, candidate_item: Mapping) -> None:
        base_op = _mapping(base_item[self.method])
        candidate_op = _mapping(candidate_item[self.method])
        self.compare_parameters(
            self.parameters(self.base, base_item, base_op),
            self.parameters(self.candidate, candidate_item, candidate_op),
        )
        base_body = _mapping(_resolve(self.base, base_op.get("requestBody"))[0])
        candidate_body = _mapping(_resolve(self.candidate, candidate_op.get("requestBody"))[0])
        self.compare_content(base_body, candidate_body, "requestBody", request=True)
        self.compare_responses(
            _mapping(base_op.get("responses")), _mapping(candidate_op.get("responses"))
        )

    @staticmethod
    def parameters(document: Mapping, item: Mapping, operation: Mapping) -> dict:
        """Map ``(in, name)`` to the effective parameter; operation overrides path item."""
        result = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared or ():
                parameter = _mapping(_resolve(document, entry)[0])
                result[(parameter.get("in", ""), parameter.get("name", ""))] = parameter
        return result

    def compare_parameters(self, base: dict, candidate: dict) -> None:
        for key in sorted(set(base) | set(candidate)):
            location = f"parameters.{key[0]}.{key[1]}"
            label = f"{key[0]} parameter {key[1]!r}"
            old, new = base.get(key), candidate.get(key)
            if new is None:
                self.record(location, "parameter_removed", NON_BREAKING, f"{label} was removed")
                continue
            new_required = key[0] == "path" or new.get("required") is True
            if old is None:
                if new_required:
                    self.record(
                        location, "required_parameter_added", BREAKING,
                        f"required {label} was added",
                    )
                else:
                    self.record(
                        location, "optional_parameter_added", NON_BREAKING,
                        f"optional {label} was added",
                    )
                continue
            old_required = key[0] == "path" or old.get("required") is True
            if new_required and not old_required:
                self.record(
                    location, "parameter_became_required", BREAKING, f"{label} became required"
                )
            self.compare_schema(old.get("schema"), new.get("schema"), location, True, set())

    def compare_responses(self, base: Mapping, candidate: Mapping) -> None:
        # YAML loaders may parse status codes as integers.
        base = {str(status): response for status, response in base.items()}
        candidate = {str(status): response for status, response in candidate.items()}
        for status in sorted(set(base) | set(candidate)):
            location = f"responses.{status}"
            old, new = base.get(status), candidate.get(status)
            if new is None:
                self.record(
                    location, "response_removed", BREAKING, f"response {status} was removed"
                )
            elif old is None:
                self.record(
                    location, "response_added", NON_BREAKING, f"response {status} was added"
                )
            else:
                self.compare_content(
                    _mapping(_resolve(self.base, old)[0]),
                    _mapping(_resolve(self.candidate, new)[0]),
                    location,
                    request=False,
                )

    def compare_content(
        self, base: Mapping, candidate: Mapping, location: str, request: bool
    ) -> None:
        base_content = _mapping(base.get("content"))
        candidate_content = _mapping(candidate.get("content"))
        for media_type in sorted(set(base_content) & set(candidate_content)):
            self.compare_schema(
                _mapping(base_content[media_type]).get("schema"),
                _mapping(candidate_content[media_type]).get("schema"),
                f"{location}.{media_type}",
                request,
                set(),
            )

    def compare_schema(
        self, base: object, candidate: object, location: str, request: bool, seen: set
    ) -> None:
        base, base_ref = _resolve(self.base, base)
        candidate, candidate_ref = _resolve(self.candidate, candidate)
        if base_ref is not None and candidate_ref is not None:
            if (base_ref, candidate_ref) in seen:
                return
            seen = seen | {(base_ref, candidate_ref)}
        base, candidate = _mapping(base), _mapping(candidate)

        old_type, new_type = base.get("type"), candidate.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.record(
                location, "type_changed", BREAKING,
                f"type changed from {old_type!r} to {new_type!r}",
            )
            return

        self.compare_enum(base.get("enum"), candidate.get("enum"), location)

        base_props = _mapping(base.get("properties"))
        candidate_props = _mapping(candidate.get("properties"))
        base_required = set(base.get("required") or ())
        candidate_required = set(candidate.get("required") or ())
        for name in sorted(set(base_props) | set(candidate_props)):
            field = f"{location}.{name}"
            if name not in candidate_props:
                if request:
                    self.record(
                        field, "request_field_removed", NON_BREAKING,
                        f"request field {name!r} was removed",
                    )
                else:
                    self.record(
                        field, "response_property_removed", BREAKING,
                        f"response property {name!r} was removed",
                    )
            elif name not in base_props:
                if not request:
                    self.record(
                        field, "response_property_added", NON_BREAKING,
                        f"response property {name!r} was added",
                    )
                elif name in candidate_required:
                    self.record(
                        field, "required_request_field_added", BREAKING,
                        f"required request field {name!r} was added",
                    )
                else:
                    self.record(
                        field, "optional_request_field_added", NON_BREAKING,
                        f"optional request field {name!r} was added",
                    )
            else:
                if request and name in candidate_required and name not in base_required:
                    self.record(
                        field, "request_field_became_required", BREAKING,
                        f"request field {name!r} became required",
                    )
                self.compare_schema(
                    base_props[name], candidate_props[name], field, request, seen
                )

        if "items" in base and "items" in candidate:
            self.compare_schema(
                base["items"], candidate["items"], f"{location}[]", request, seen
            )

    def compare_enum(self, base: object, candidate: object, location: str) -> None:
        if not isinstance(base, list) or not isinstance(candidate, list):
            return
        removed = [value for value in base if value not in candidate]
        added = [value for value in candidate if value not in base]
        if removed:
            self.record(
                location, "enum_narrowed", BREAKING,
                f"enum values removed: {sorted(map(repr, removed))}",
            )
        if added:
            self.record(
                location, "enum_widened", NON_BREAKING,
                f"enum values added: {sorted(map(repr, added))}",
            )


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffResult:
    """Compare OpenAPI document ``candidate`` against ``base``.

    Args:
        base: The current published document, as a mapping.
        candidate: The proposed document, as a mapping.

    Returns:
        A :class:`DiffResult` whose ``changes`` are sorted by path, method,
        location and kind, and whose ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When either document is not a mapping.
        ValueError: When a ``$ref`` is not local, is circular or cannot be resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return _Differ(base, candidate).run()
