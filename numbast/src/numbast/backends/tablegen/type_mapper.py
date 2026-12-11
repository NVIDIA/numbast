# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""C/C++ type spellings -> MLIR type references.

Not an emitter: the shared mapper both ``.td`` renderers consume. The ops
renderer *references* types while rendering, which is what populates the
registries the types renderer then declares.

This is the piece with no counterpart in the existing backends. Numba emission
maps a spelling to a *Numba* type via a flat lookup (``to_numba_type_str``);
TableGen emission has to decide between a builtin (``I32``), a named opaque
handle type minted for this dialect (``Acme_StreamType``), a modelled struct, or
the dialect's catch-all pointer type.

Deciding that needs context the spelling alone does not carry -- which record
tags are complete, which names are enums, and what the dialect is called -- so
the mapper is stateful and also accumulates the handle types it mints.
"""

import enum
import re
from dataclasses import dataclass

__all__ = [
    "Classification",
    "DuplicateRecordNameError",
    "TypeKind",
    "TypeMapper",
    "UnsupportedTypeError",
]


class TypeKind(enum.Enum):
    """What a C spelling turns out to be, before anything is named.

    Seven outcomes, because that is how many distinct things the dialect can
    do with a spelling -- ignore it, use a builtin, mint a handle, point at a
    record, hold a record, fall back to the opaque pointer, or refuse.

    :attr:`RECORD` and :attr:`RECORD_BY_VALUE` are the same C declaration
    reached two ways, and they are not interchangeable: one is memory the
    caller owns and the callee reads or writes, the other is a value. Only
    three records in ``cuda.h`` are ever passed both ways, but conflating
    them makes the dialect state the wrong calling convention for whichever
    one it guesses against.

    :attr:`OPAQUE` and :attr:`UNSUPPORTED` are both "nothing better is
    available" and are kept apart because only one of them is an answer. A
    pointer the dialect cannot name is still a pointer, and the floor
    describes it correctly. A *value* the dialect cannot name is not a
    pointer at all, and describing it as one gets its size, its lifetime and
    its calling convention wrong at once.
    """

    VOID = "void"
    BUILTIN = "builtin"
    HANDLE = "handle"
    RECORD = "record"
    RECORD_BY_VALUE = "record_by_value"
    OPAQUE = "opaque"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True)
class Classification:
    """What a spelling is, and what it is a kind *of*.

    ``subject`` is the normalised spelling the kind applies to -- the pointee
    for a handle or a pointer to a record, the spelling itself otherwise. It
    is what naming consumes. ``builtin`` carries the MLIR type for
    :attr:`TypeKind.BUILTIN` and is empty for every other kind.
    """

    kind: TypeKind
    subject: str
    builtin: str = ""


class AmbiguousAnonymousRecordError(Exception):
    """Several unnamed nested records under one parent cannot be told apart.

    Raised rather than guessed at: the alternative is two distinct layouts
    sharing one dialect type, which miscompiles silently.
    """


class UnsupportedTypeError(Exception):
    """A by-value C type the dialect has no way to represent.

    Not a pointer that could not be named -- that is what the opaque
    pointer type is for, and it describes such a pointer accurately. This
    is a value whose type nothing in the parse describes. Emitting the
    pointer type for it would claim the op takes a pointer where the C
    function takes a value, which the lowering then honours.

    A record the recipe declared opaque does not reach here: it has a
    definition, so it classifies as a record and ``Opaque Structs`` is
    applied while modelling it.

    Carries the trail of where it was found, outermost first, because the
    spelling alone does not locate it in a header with hundreds of entry
    points, and a type reached through a record's fields is not named in
    any signature at all.
    """

    def __init__(self, spelling: str, where: tuple = ()):
        self.spelling = spelling
        self.where = where
        found = " at " + " -> ".join(where) if where else ""
        super().__init__(
            f"no dialect type can represent {spelling!r} passed by "
            f"value{found}: the parsed header declares no definition for "
            f"it, and a value of an undefined type has no size. Behind a "
            f"pointer the same type would be an opaque handle; by value "
            f"the definition has to be visible to the parse."
        )

    def at(self, where: str) -> "UnsupportedTypeError":
        """The same failure, with one more enclosing location named."""
        return UnsupportedTypeError(self.spelling, (where, *self.where))


class DuplicateRecordNameError(Exception):
    """Two different C records generate one dialect record name.

    Record naming is lossy by design -- a prefix is stripped, an ``_st``
    suffix is dropped, and words are recased -- so distinct declarations can
    arrive at the same name. Both then describe one TableGen type, and the
    layout the lowering uses for it is whichever was modelled first.

    Reported here rather than left to :class:`DuplicateTypeMnemonicError`
    downstream, which sees only the names that survived and so cannot say
    which two declarations produced them.
    """


# normalised spelling -> (byte width, unsigned)
_SCALARS: dict[str, tuple[int, bool]] = {
    "bool": (1, True),
    "char": (1, False),
    "signed char": (1, False),
    "unsigned char": (1, True),
    "short": (2, False),
    "unsigned short": (2, True),
    "int": (4, False),
    "unsigned int": (4, True),
    "long": (8, False),
    "unsigned long": (8, True),
    "long long": (8, False),
    "unsigned long long": (8, True),
    "size_t": (8, True),
    # Clang canonicalises some spellings with an explicit "int".
    "long int": (8, False),
    "unsigned long int": (8, True),
    "long long int": (8, False),
    "unsigned long long int": (8, True),
    "short int": (2, False),
    "unsigned short int": (2, True),
}

# normalised spelling -> MLIR builtin float type. Separate from _SCALARS,
# which carries integer widths, but consulted everywhere _SCALARS is: a
# spelling known to be a scalar in one place and not the other falls past the
# scalar guard onto the handle rule, which mints an opaque type named after
# the scalar.
_FLOATS: dict[str, str] = {
    "float": "F32",
    "double": "F64",
}

# Fixed-width typedefs clang does not always canonicalise to a primitive.
_ALIASES: dict[str, str] = {
    "int8_t": "signed char",
    "uint8_t": "unsigned char",
    "int16_t": "short",
    "uint16_t": "unsigned short",
    "int32_t": "int",
    "uint32_t": "unsigned int",
    "int64_t": "long long",
    "uint64_t": "unsigned long long",
    # Library-specific fixed-width typedefs clang does not expand. Without
    # these they look like unknown record names and get modelled as types.
    "cuuint32_t": "unsigned int",
    "cuuint64_t": "unsigned long long",
}


def _norm(spelling: str) -> str:
    """Strip qualifiers/whitespace noise so a spelling can be looked up.

    Matched on word boundaries, because a plain ``replace`` also eats the
    substring inside an identifier: ``constraint_t`` came back as
    ``raint_t``, which then missed every lookup and was named as though it
    were an undeclared type. Nothing in ``cuda.h`` is spelled that way, so
    the damage was latent -- but since a by-value spelling nothing describes
    is now refused rather than floored, the next header that does would stop
    generation instead of quietly getting the wrong type.
    """
    s = re.sub(r"\b(?:const|volatile)\b", " ", spelling)
    s = re.sub(r"\s+", " ", s).strip()
    return _ALIASES.get(s, s)


def _has_call_syntax(spelling: str) -> bool:
    """Is this a function type or a pointer to one, rather than a record?

    Modelling one would mint a type named after the whole signature
    (``VoidVoidType``, ``VoidCuasyncnotificationinfostVoidType``). A bare
    function type carries no ``(*``, so testing for a function *pointer* is
    not enough on its own.
    """
    return "(" in spelling or ")" in spelling


def _is_array_field(spelling: str) -> bool:
    """``char reserved[64]`` / ``int tail[]`` -- fixed or flexible array."""
    return re.search(r"\[\d*\]$", spelling) is not None


def _is_nested_type_reference(spelling: str) -> bool:
    """Is this field's type declared inside another record?

    Broader than :func:`_names_unnamed_record`: a qualified spelling also
    covers *tagged* nested types, which are unambiguous and resolved by name
    rather than by position.
    """
    return "::" in spelling


def _names_unnamed_record(spelling: str) -> bool:
    """Does this field's type refer to a record declared inline, with no tag?

    Clang spells those ``Parent::(unnamed union at file:line:col)``, and older
    releases ``(anonymous ...)``; both are accepted so the check does not turn
    on a clang version.
    """
    return "::" in spelling and (
        "(unnamed" in spelling or "(anonymous" in spelling
    )


def _is_pointer(spelling: str) -> bool:
    return spelling.rstrip().endswith("*") or spelling.rstrip().endswith("&")


def _spells_words_with_separators(name: str) -> bool:
    """Are this name's word boundaries marked by something besides capitals?

    ``RESOURCE_DESC`` and ``GREEN_CTX`` are; ``accessPolicyWindow`` is not.
    Decides whether the parts need case-normalising or whether the name
    already carries its own capitalisation.
    """
    return "_" in name or name.isupper()


def _recase_words(name: str) -> str:
    """``RESOURCE_DESC`` -> ``ResourceDesc``: recase each underscored part."""
    return "".join(p[:1].upper() + p[1:].lower() for p in name.split("_") if p)


def _capitalise_initial(name: str) -> str:
    """``stream`` -> ``Stream``, leaving any interior capitals alone."""
    return name[:1].upper() + name[1:]


def _without_suffix(name: str, suffix: str) -> str:
    return name[: -len(suffix)] if name.endswith(suffix) else name


def _without_any_prefix(name: str, prefixes) -> str:
    """Strip the first matching prefix.

    Order matters and is the caller's: ``struct_prefixes`` is given longest
    first so ``CUDA_`` is tried before ``CU``, since stripping ``CU`` from
    ``CUDA_RESOURCE_DESC`` would leave ``DA_RESOURCE_DESC``.
    """
    for prefix in prefixes:
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name


def _pointee(spelling: str) -> str:
    """Strip exactly one level of pointer/reference."""
    s = spelling.rstrip()
    if s.endswith("*") or s.endswith("&"):
        s = s[:-1]
    return _norm(s)


def _undecorated(name: str) -> str:
    """``Child_st * *`` -> ``Child_st``: the bare name a spelling refers to."""
    return name.rstrip("*& ").strip()


def _declaration_identity(rec, c_name: str) -> str:
    """What makes this record *this* record, independent of its name.

    Clang's qualified name carries the enclosing scope, and for a record
    declared inline with no tag it carries the source location too, so two
    unnamed unions under one parent are distinct here even though neither
    has a name to tell them apart by. Falls back to the synthesised C name
    for a record that reports no qualified name at all.
    """
    return getattr(rec, "qual_name", "") or c_name


class TypeMapper:
    """Map C spellings to MLIR type refs for one dialect.

    Parameters
    ----------
    cpp_class_prefix:
        TableGen record prefix, e.g. ``"Acme"`` -> ``Acme_PtrType``.
    handle_prefix:
        Prefix stripped when naming a minted handle type, e.g. ``"CU"`` so
        ``CUstream`` becomes ``stream`` / ``Acme_StreamType``.
    records:
        Name -> declaration, for the *complete* structs and unions in this
        translation unit, as :func:`header_facts` indexes them. Membership
        answers whether a tag has a body; the declaration is what lets the
        closure recurse into its fields.
    enums:
        Name -> declaration, for the enums. Membership says the spelling is
        an enum; the declaration says which integer it is built on.
    """

    def __init__(
        self,
        cpp_class_prefix: str,
        *,
        handle_prefix: str = "",
        struct_prefixes: list | None = None,
        records: dict | None = None,
        enums: dict | None = None,
        typedefs=None,
        opaque_structs=(),
    ):
        self.prefix = cpp_class_prefix
        self.handle_prefix = handle_prefix
        # Tried in order, longest first, so CUDA_ beats CU.
        self.struct_prefixes = list(struct_prefixes or [])
        self.records = dict(records or {})
        self.enums = dict(enums or {})
        self.opaque_structs = set(opaque_structs)
        # Declarations already modelled, identified as declarations rather
        # than by the name each generated: see _declaration_identity.
        self._modeled: set[str] = set()
        # The collision check: dialect record name -> the one declaration
        # entitled to it.
        self._claimed: dict[str, str] = {}
        # TypedefFacts indexing the library's public names; without it handle
        # types get named after internal tags (Stream_st, not Stream).
        self.typedefs = typedefs
        # Minted handle types: C++ record name -> mnemonic.
        self.handles: dict[str, str] = {}
        # Referenced struct types: C name -> record name. ``structs`` holds
        # the pointer spelling, which is what all but three records in
        # ``cuda.h`` are ever used as; ``struct_values`` holds the separate
        # type minted for one passed by value.
        self.structs: dict[str, str] = {}
        self.struct_values: dict[str, str] = {}

    # -- naming -----------------------------------------------------------

    def _public(self, c_name: str) -> str:
        """Resolve an internal tag to its public typedef, when recovered."""
        return (
            self.typedefs.public(c_name)
            if self.typedefs is not None
            else c_name
        )

    @staticmethod
    def _camel(name: str) -> str:
        """``RESOURCE_DESC`` -> ``ResourceDesc``; ``stream`` -> ``Stream``."""
        name = re.sub(r"[^A-Za-z0-9_]", "", name)
        if not name:
            return ""
        if _spells_words_with_separators(name):
            return _recase_words(name)
        return _capitalise_initial(name)

    def _handle_record_name(self, c_name: str) -> str:
        """``CUstream_st`` -> ``Stream`` (with ``handle_prefix='CU'``)."""
        name = self._public(c_name)
        if self.handle_prefix:
            name = _without_any_prefix(name, [self.handle_prefix])
        return self._camel(name)

    def _struct_record_name(self, c_name: str) -> str:
        """``CUDA_RESOURCE_DESC_st`` -> ``ResourceDesc``.

        Uses ``struct_prefixes`` rather than ``handle_prefix``: a record's
        prefix vocabulary differs from a handle's, and stripping only ``CU``
        from ``CUDA_RESOURCE_DESC`` would leave ``DA_RESOURCE_DESC``.
        """
        name = _without_suffix(self._public(c_name), "_st")
        return self._camel(_without_any_prefix(name, self.struct_prefixes))

    def ptr_type(self) -> str:
        return f"{self.prefix}_PtrType"

    def handle_type(self, c_name: str) -> str:
        """Mint (or reuse) a named handle type for ``c_name``."""
        record = self._handle_record_name(c_name)
        if not record:
            return self.ptr_type()
        self.handles.setdefault(record, record.lower())
        return f"{self.prefix}_{record}Type"

    def struct_value_type(self, c_name: str) -> str:
        """Type ref for a record the callee takes *by value*.

        A second type beside the one :meth:`struct_type` mints, because the
        two describe different things: ``CUmemLocation *`` is storage the
        caller owns, ``CUmemLocation`` is a value. Modelling still goes
        through :meth:`struct_type`, so the record's field closure is pulled
        in once and both spellings refer to the same declaration.

        Only reached for a record the header really does pass by value --
        three of them in ``cuda.h``, each of which is also passed by pointer
        somewhere else. A record passed *only* by value would also get the
        pointer type, declared and unused; nothing in ``cuda.h`` does that,
        and emitting a spare declaration is cheaper than a second closure.
        """
        ref = self.struct_type(c_name)
        if not ref.endswith("Type") or ref == self.ptr_type():
            return ref  # nothing nameable; struct_type already fell back
        record = ref[len(self.prefix) + 1 : -len("Type")]
        self.struct_values.setdefault(c_name, record)
        return f"{self.prefix}_{record}ValueType"

    def struct_type(self, c_name: str) -> str:
        """Type ref for a named record, modelling it transitively if possible."""
        rec = self.records.get(c_name)
        if rec is not None:
            return self.model_record(rec)

        if _has_call_syntax(c_name):
            return self.ptr_type()

        record = self._struct_record_name(c_name)
        if not record:
            return self.ptr_type()
        self.structs.setdefault(c_name, record)
        return f"{self.prefix}_{record}Type"

    # -- transitive record closure ----------------------------------------

    def model_record(
        self, rec, parent: str = "", field: str = "", field_index: int = 0
    ) -> str:
        """Model a record and, recursively, every record its fields name.

        A dialect must declare not only the structs that appear in op
        signatures but everything reachable from them by field access.
        """
        if self._is_declared_opaque(rec):
            return self.ptr_type()

        c_name, record = self._record_name_for(rec, parent, field, field_index)
        if not record:
            return self.ptr_type()

        ref = f"{self.prefix}_{record}Type"
        identity = _declaration_identity(rec, c_name)
        if identity in self._modeled:
            return ref  # already done; also guards recursive records
        self._reject_name_collision(record, identity)
        self._modeled.add(identity)
        self.structs.setdefault(c_name, record)

        self._walk_fields(rec, record)
        return ref

    def _reject_name_collision(self, record: str, identity: str) -> None:
        """Refuse to let two declarations share one dialect record name.

        Only reachable because the guard above is keyed on the declaration:
        keyed on the generated name, a second declaration arriving at a
        taken name looked like the first one coming round again and was
        skipped, taking its fields -- and so any record reachable only
        through it -- out of the dialect silently.
        """
        claimed_by = self._claimed.setdefault(record, identity)
        if claimed_by != identity:
            raise DuplicateRecordNameError(
                f"{self.prefix}_{record}Type would be generated for two "
                f"different records: {claimed_by!r} and {identity!r}"
            )

    def _is_declared_opaque(self, rec) -> bool:
        """Did the recipe ask for this record to stay an opaque pointer?

        Matched against both the tag and the tag without its ``_st`` suffix,
        so a recipe can name either spelling.
        """
        if not rec.name:
            return False
        return (
            rec.name in self.opaque_structs
            or _without_suffix(rec.name, "_st") in self.opaque_structs
        )

    def _record_name_for(self, rec, parent, field, field_index):
        """The C name and the dialect record name for a record being modelled.

        A tagged record is named from its tag. An anonymous one is named
        after the field that holds it, ``<Parent><Field>``. C also allows the
        *field* to be anonymous -- an inline ``union { ... };`` with no member
        name -- and then there is nothing to name it after, so its 0-based
        field index is used instead: ``<Parent>F<index>``, as the reference
        dialect spells it.

        The index is not decoration. Without it an anonymous field's record
        name collapses to the parent's own, and TableGen accepts the
        duplicate; the mnemonics then collide and the dialect aborts the
        process when it is registered. :class:`DuplicateTypeMnemonicError` is
        the backstop.
        """
        if rec.name:
            return rec.name, self._struct_record_name(rec.name)

        suffix = field if field else f"F{field_index}"
        # Composed onto the parent rather than camel-cased from
        # ``f"{parent}_{suffix}"``: the parent is already a record name, and
        # re-casing it lowercases everything after its first letter, so a
        # multi-word parent comes back as a case-variant of itself
        # (``DevResource`` -> ``DevresourceF2``).
        return f"{parent}_{suffix}", parent + self._camel(suffix)

    def _walk_fields(self, rec, record: str) -> None:
        """Follow every field of ``rec`` that reaches another record."""
        fields = list(rec.fields)
        # Which fields name an unnamed record, in order; a field's position in
        # this list is what picks its record out of the parent's unnamed ones.
        anonymous = [
            i
            for i, f in enumerate(fields)
            if _names_unnamed_record(f.type_.name)
        ]
        for index, f in enumerate(fields):
            ordinal = anonymous.index(index) if index in anonymous else 0
            self._model_field(f, rec, record, index, ordinal)

    def _model_field(
        self,
        f,
        parent_rec,
        parent_record: str,
        field_index: int,
        anon_ordinal: int,
    ) -> None:
        """Pull a field's type into the closure if it names a record."""
        spelling = f.type_.name.strip()

        if _is_array_field(spelling):
            return  # opaque floor

        if _is_nested_type_reference(spelling):
            # Clang spells an inline anonymous record
            # ``Parent::(anonymous union at file:line)``, so this must be
            # tested *before* any paren-based check.
            nested = self._resolve_nested(spelling, parent_rec, anon_ordinal)
            if nested is not None:
                self.model_record(
                    nested,
                    parent=parent_record,
                    field=f.name,
                    field_index=field_index,
                )
            return

        if _has_call_syntax(spelling):
            return  # callback field: opaque pointer, nothing to declare

        norm = _norm(spelling)
        if norm in self.records:
            self.model_record(
                self.records[norm], parent=parent_record, field=f.name
            )
            return

        # A field reaches a record through any number of pointers, but map()
        # only recognises one: deeper, classify() calls it a plain opaque
        # pointer and names nothing. The closure would stop here and lose the
        # record together with everything reachable through it --
        # ``CUcheckpointCheckpointArgs_st.customStorageInfo_out`` is a
        # ``CUcheckpointCustomStorageInfo **``, and dropping it also drops the
        # ``CUcheckpointCustomStoragePerDeviceData`` behind it.
        bare = _undecorated(norm)
        if bare != norm and bare in self.records:
            self.model_record(
                self.records[bare], parent=parent_record, field=f.name
            )
            return

        # Pointers, handles and scalars need no declaration beyond what map()
        # already mints. A field is the one place an unrepresentable type can
        # turn up without being named in any signature, so it says so.
        try:
            self.map(spelling)
        except UnsupportedTypeError as unsupported:
            raise unsupported.at(f"{parent_record}.{f.name}") from None

    @staticmethod
    def _resolve_nested(spelling: str, parent_rec, anon_ordinal: int):
        """Find the nested record a qualified field type refers to.

        ``anon_ordinal`` counts how many *earlier* fields of this parent also
        named an unnamed record. A parent can hold several -- ``cuda.h``'s
        ``CUmemcpy3DOperand_st`` has a union whose ``ptr`` and ``array``
        fields are two different unnamed structs -- and ``Record`` exposes no
        source location to tell them apart, so position is the only signal
        there is. It is a sound one: clang reports unnamed nested records in
        declaration order, which is the order the fields naming them appear.
        """
        nested = parent_rec.nested_records

        # A qualified spelling can also name a *tagged* nested type, which is
        # unambiguous and takes precedence over any positional guess. The tail
        # is undecorated first: a field may hold a *pointer* to a nested
        # record, and ``Parent::Child *`` matches no tag with the ``*`` still
        # on it. Left on, the lookup fails, the parent has no unnamed nested
        # records to fall back to, and the child is dropped from the dialect
        # with nothing said. An unnamed record's tail ends in ``)`` and is
        # unaffected.
        tail = _undecorated(spelling.rsplit("::", 1)[-1])
        for r in nested:
            if r.name and r.name == tail:
                return r

        anon = [r for r in nested if not r.name]
        if not anon:
            return None
        if anon_ordinal < len(anon):
            return anon[anon_ordinal]
        raise AmbiguousAnonymousRecordError(
            f"{parent_rec.name or '<anonymous>'} names an unnamed record at "
            f"position {anon_ordinal} but reports only {len(anon)}: "
            f"{spelling!r}"
        )

    # -- mapping ----------------------------------------------------------

    def _enum_width(self, name: str) -> str:
        """The MLIR integer an enum lowers to, read from the header.

        C leaves the underlying type of an enum without a fixed base to the
        implementation, and clang reports the one it picked, so the width is
        a fact about this translation unit rather than a convention. Routed
        back through :meth:`classify` so an enum and the C integer type it
        is built on cannot disagree about what they lower to.

        Falls back to ``I32`` when no declaration is indexed under the name
        or its underlying type is not one this recognises. That is what
        every enum got unconditionally before, and it stays the answer for
        all 121 of ``cuda.h``'s.
        """
        underlying = getattr(self.enums.get(name), "underlying_type", None)
        if underlying is None:
            return "I32"
        decided = self.classify(underlying.unqualified_non_ref_type_name)
        return decided.builtin or "I32"

    def classify(self, spelling: str) -> Classification:
        """What ``spelling`` is, without naming or minting anything.

        Reads the header facts and nothing else: calling this twice on one
        mapper gives the same answer whatever happened in between. Separating
        it from :meth:`map` is what makes a misclassification visible as
        itself rather than only as a type that came out oddly named.
        """
        if _has_call_syntax(spelling):
            return Classification(TypeKind.OPAQUE, spelling)

        # Normalise before testing for a pointer, not after. A qualifier can
        # sit on either side of the ``*`` -- ``const T *`` and ``T * const``
        # are both pointers -- and only the first survives a test against the
        # raw spelling. ``T * const`` fell through to the by-value path and
        # was refused outright.
        spelling = _norm(spelling)

        if _is_pointer(spelling):
            pointee = _pointee(spelling)
            if pointee.endswith("*"):
                # pointer-to-pointer; out-handle cases are routed through the
                # intent plan instead, so this is a plain opaque pointer.
                return Classification(TypeKind.OPAQUE, pointee)
            if pointee in self.records:
                return Classification(TypeKind.RECORD, pointee)
            if (
                pointee in _SCALARS
                or pointee in _FLOATS
                or pointee in self.enums
                or pointee
                in (
                    "void",
                    "char",
                )
            ):
                return Classification(TypeKind.OPAQUE, pointee)
            # A record tag we have no complete definition for: an opaque handle.
            return Classification(TypeKind.HANDLE, pointee)

        norm = spelling  # already normalised above
        if norm == "void":
            return Classification(TypeKind.VOID, norm)
        if norm in _FLOATS:
            return Classification(TypeKind.BUILTIN, norm, _FLOATS[norm])
        if norm in _SCALARS:
            width, _ = _SCALARS[norm]
            return Classification(TypeKind.BUILTIN, norm, f"I{width * 8}")
        if norm in self.enums:
            return Classification(
                TypeKind.BUILTIN, norm, self._enum_width(norm)
            )
        if norm in self.records:
            return Classification(TypeKind.RECORD_BY_VALUE, norm)
        # Everything above described the spelling. Reaching here means
        # nothing did, and it is being passed by value.
        return Classification(TypeKind.UNSUPPORTED, norm)

    def map(self, spelling: str) -> str:
        """The MLIR type a C type spelling becomes.

        Parameters
        ----------
        spelling:
            One C type as clang printed it, which is what ast_canopy hands
            over: ``"unsigned int"``, ``"CUstream_st *"``,
            ``"void (*)(void *)"``. Qualifiers, whitespace and fixed-width
            aliases are normalised here, so callers pass it through
            untouched.

        Returns
        -------
        str
            A TableGen type reference: an MLIR builtin (``"I32"``,
            ``"F64"``), a type this dialect declares
            (``"CUDA_StreamType"``), or the opaque floor
            (``"CUDA_PtrType"``) for a *pointer* that cannot be named.
            Empty string for ``void`` -- that is how a caller spells "no
            result", not a failure.

        Raises
        ------
        UnsupportedTypeError
            The spelling is passed by value and nothing describes it. The
            floor is not reused here: it would silently turn a value into
            a pointer. Neither ``cuda.h`` nor ``driverlike.h`` reaches
            this, in a signature or through a record's fields.

        Side effects
        ------------
        The return value is only half the output. Naming a handle or a
        record also records it in ``handles`` or ``structs``, which is how
        the dialect learns the type has to be declared; a record further
        pulls in every record reachable through its fields, so one call
        can add many. Builtins and the floor add nothing. Entries are only
        ever added, and the *return value* never depends on what was asked
        before -- only on how much the registries have already grown.

        Examples
        --------
        With ``cpp_class_prefix="CUDA"`` and ``handle_prefix="CU"``, each
        from a fresh mapper over ``cuda.h``::

            map("unsigned int")              ->  "I32"
            map("void *")                    ->  "CUDA_PtrType"
            map("CUstream_st * *")           ->  "CUDA_PtrType"
            map("CUstream_st *")             ->  "CUDA_StreamType"
            map("CUmemAllocationProp_st *")  ->  "CUDA_MemallocationpropV1Type"

        The first three declare nothing. The fourth adds one handle. The
        fifth adds five records -- itself plus the four its fields reach,
        three of which have no name anywhere in the header.

        The last two are the same syntax and differ only in what the
        header said: ``CUstream_st`` is never defined, so it can only be
        an opaque handle, while ``CUmemAllocationProp_st`` has a body and
        is modelled.
        """
        what = self.classify(spelling)
        if what.kind is TypeKind.VOID:
            return ""
        if what.kind is TypeKind.BUILTIN:
            return what.builtin
        if what.kind is TypeKind.UNSUPPORTED:
            raise UnsupportedTypeError(spelling)
        if what.kind is TypeKind.OPAQUE:
            return self.ptr_type()
        if what.kind is TypeKind.HANDLE:
            return self.handle_type(what.subject)
        if what.kind is TypeKind.RECORD_BY_VALUE:
            return self.struct_value_type(what.subject)
        return self.struct_type(what.subject)

    def map_pointee(self, spelling: str) -> str:
        """MLIR type of what a pointer parameter points *at*.

        Used for out-parameters, where ``T *out`` is lifted to a result of
        type ``T``.
        """
        spelling = _norm(spelling)
        if not _is_pointer(spelling):
            return self.map(spelling)
        return self.map(_pointee(spelling))
