# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the mapper decides a spelling is, before anything is named.

``expected/`` pins the names. These pin the decision behind them, which is a
different thing: a spelling can be classified wrongly and still come out with
a plausible-looking name, and then the only evidence is a type in the
vocabulary with no C declaration behind it.
"""

from types import SimpleNamespace

import pytest

from numbast.backends.tablegen.type_mapper import (
    TypeKind,
    TypeMapper,
    UnsupportedTypeError,
    _norm,
)


def _record(name: str = "AcmePlace_st"):
    """A record declaration with no fields, which is all naming reads."""
    return SimpleNamespace(
        name=name, qual_name=name, fields=[], nested_records=[], is_union=False
    )


def _enum(underlying: str):
    """An enum declaration, reduced to the one field the mapper reads.

    ``cuda.h`` builds every one of its enums on a 32-bit integer, so the
    widths that are not 32 have no header to come from and are stood up
    here instead.
    """
    return SimpleNamespace(
        underlying_type=SimpleNamespace(
            unqualified_non_ref_type_name=underlying
        )
    )


#: Enough header facts to exercise every branch: one complete record, three
#: enums of different widths, and -- by their absence -- one incomplete tag.
MAPPER = TypeMapper(
    "Acme",
    handle_prefix="Acme",
    struct_prefixes=["Acme"],
    records={"AcmeDesc_st": SimpleNamespace(name="AcmeDesc_st", fields=[])},
    enums={
        "AcmeResult_enum": _enum("unsigned int"),
        "AcmeTiny_enum": _enum("unsigned char"),
        "AcmeWide_enum": _enum("long long"),
        # No declaration behind it: the width is unknowable, not 8-bit.
        "AcmeUnknown_enum": None,
    },
)


@pytest.mark.parametrize(
    "spelling,kind,subject",
    [
        # Scalars and enums resolve to builtins the dialect need not declare.
        ("unsigned int", TypeKind.BUILTIN, "unsigned int"),
        ("float", TypeKind.BUILTIN, "float"),
        ("AcmeResult_enum", TypeKind.BUILTIN, "AcmeResult_enum"),
        ("void", TypeKind.VOID, "void"),
        # A tag with a body is one record reached two ways, and the two are
        # not the same thing: behind a pointer it is memory the caller owns,
        # by value it is a value. A record type denotes the pointer, which is
        # what the header overwhelmingly uses it as.
        ("AcmeDesc_st *", TypeKind.RECORD, "AcmeDesc_st"),
        ("AcmeDesc_st", TypeKind.RECORD_BY_VALUE, "AcmeDesc_st"),
        # A tag with no body, behind a pointer, is an opaque handle. This is
        # the only signal the header gives that it is one.
        ("AcmeStream_st *", TypeKind.HANDLE, "AcmeStream_st"),
        # The floor: nothing here can be given a meaningful name.
        ("void *", TypeKind.OPAQUE, "void"),
        ("char *", TypeKind.OPAQUE, "char"),
        ("AcmeStream_st * *", TypeKind.OPAQUE, "AcmeStream_st *"),
        ("void (*)(void *)", TypeKind.OPAQUE, "void (*)(void *)"),
        # Floats are known by spelling rather than from the integer-width
        # table, so a pointer to one has to be recognised against both. Against
        # only the table it reaches the handle rule and mints !acme.float, a
        # type whose actual meaning is "pointer to float".
        ("float *", TypeKind.OPAQUE, "float"),
        ("double *", TypeKind.OPAQUE, "double"),
        # By value and unrecognised. Distinct from the floor above: the
        # floor describes a pointer correctly, and nothing describes this.
        ("AcmeStream_st", TypeKind.UNSUPPORTED, "AcmeStream_st"),
        ("some_opaque_t", TypeKind.UNSUPPORTED, "some_opaque_t"),
    ],
)
def test_spelling_classifies_as(spelling, kind, subject):
    what = MAPPER.classify(spelling)
    assert what.kind is kind
    assert what.subject == subject


@pytest.mark.parametrize(
    "spelling,builtin",
    [
        ("AcmeResult_enum", "I32"),
        ("AcmeTiny_enum", "I8"),
        ("AcmeWide_enum", "I64"),
        # Nothing to read the width from. I32 is the right guess -- it is
        # what C picks for an enum that fits -- but it is a guess, and
        # pinning it says so.
        ("AcmeUnknown_enum", "I32"),
    ],
)
def test_enum_lowers_to_its_underlying_integer(spelling, builtin):
    """An enum is as wide as the header says, not as wide as enums usually are.

    C leaves the underlying type of an enum without a fixed base to the
    implementation; clang reports the one it chose. Lowering every enum to
    ``I32`` regardless is right for ``cuda.h`` and wrong by ABI for any
    header that has an enum too large for an ``int``, which is a miscompile
    rather than a naming problem.
    """
    assert MAPPER.classify(spelling).builtin == builtin


def test_enum_and_its_underlying_type_agree():
    """Not independently decided: the enum branch defers to the scalar one.

    Two tables that have to say the same thing eventually will not.
    """
    assert (
        MAPPER.classify("AcmeWide_enum").builtin
        == MAPPER.classify("long long").builtin
    )


def test_unrepresentable_value_is_refused_not_floored():
    """The whole point of separating UNSUPPORTED from OPAQUE.

    ``AcmeStream_st`` has no definition anywhere, so by value it has no
    size, and the pointer type the floor would hand back describes
    something of a different size with a different calling convention. The
    generated op would compile and the lowering would honour it.
    """
    mapper = TypeMapper("Acme", handle_prefix="Acme")

    # Behind a pointer it is a handle, and the dialect declares one.
    assert mapper.map("AcmeStream_st *").startswith("Acme_")
    assert mapper.handles

    with pytest.raises(UnsupportedTypeError) as excinfo:
        mapper.map("AcmeStream_st")

    assert excinfo.value.spelling == "AcmeStream_st"
    # Says why, not only that it happened: the same tag was fine one line
    # above, and the message has to account for the difference.
    assert "by value" in str(excinfo.value)
    assert "no definition" in str(excinfo.value)


def test_a_refusal_says_where_it_was_found():
    """A spelling alone does not locate the problem in a real header."""
    bare = UnsupportedTypeError("widget_t")
    assert " at " not in str(bare)

    located = bare.at("AcmeDesc_st.widget").at("acmeStreamConfigure(desc)")
    # Outermost first, so the trail reads from the entry point inwards.
    assert located.where == (
        "acmeStreamConfigure(desc)",
        "AcmeDesc_st.widget",
    )
    assert "at acmeStreamConfigure(desc) -> AcmeDesc_st.widget" in str(located)
    assert located.spelling == "widget_t"


def test_classifying_mints_nothing():
    """Deciding is separable from naming, and stays that way.

    The registries are the mapper's second output, so a classification that
    quietly added to them would make the decision untestable in isolation --
    and would put types in the dialect that no signature asked for.
    """
    mapper = TypeMapper(
        "Acme", handle_prefix="Acme", records={"AcmeDesc_st": None}
    )

    for spelling in ("AcmeStream_st *", "AcmeDesc_st *", "float *"):
        mapper.classify(spelling)

    assert mapper.handles == {}
    assert mapper.structs == {}


def test_a_record_by_value_and_by_pointer_get_different_types():
    """The same C declaration, two calling conventions, two types.

    ``cuda.h`` passes ``CUmemLocation`` both ways. Collapsing them onto one
    type makes the dialect state the wrong convention for whichever side it
    guesses against, and no verifier can catch it because there is nothing
    left to compare.
    """
    mapper = TypeMapper(
        "Acme", struct_prefixes=["Acme"], records={"AcmePlace_st": _record()}
    )

    assert mapper.map("AcmePlace_st *") == "Acme_PlaceType"
    assert mapper.map("AcmePlace_st") == "Acme_PlaceValueType"

    # One declaration, so one modelled record; the value variant is tracked
    # beside it rather than as a second record to walk.
    assert mapper.structs == {"AcmePlace_st": "Place"}
    assert mapper.struct_values == {"AcmePlace_st": "Place"}


def test_by_value_naming_does_not_mint_a_type_nobody_asked_for():
    """Asking only for the pointer leaves the value variant undeclared."""
    mapper = TypeMapper(
        "Acme", struct_prefixes=["Acme"], records={"AcmePlace_st": _record()}
    )

    mapper.map("AcmePlace_st *")

    assert mapper.struct_values == {}


@pytest.mark.parametrize(
    "spelling,normalised",
    [
        # Qualifiers go, wherever they sit.
        ("const int", "int"),
        ("int volatile", "int"),
        ("const AcmeDesc_st *", "AcmeDesc_st *"),
        # Identifiers that merely contain one stay whole. Stripped as a bare
        # substring, `constraint_t` came back as `raint_t` and then missed
        # every lookup, so it was named as though the header never declared
        # it.
        ("constraint_t", "constraint_t"),
        ("volatile_flags_t", "volatile_flags_t"),
        ("AcmeConstraint_t", "AcmeConstraint_t"),
    ],
)
def test_qualifiers_are_stripped_as_whole_words(spelling, normalised):
    assert _norm(spelling) == normalised


@pytest.mark.parametrize(
    "spelling",
    ["AcmeDesc_st *", "const AcmeDesc_st *", "AcmeDesc_st * const"],
)
def test_a_qualifier_does_not_hide_a_pointer(spelling):
    """A qualifier sits on either side of the ``*`` and neither one matters.

    The pointer test used to run against the raw spelling, so a trailing
    qualifier read as a by-value type -- which, now that an unrepresentable
    value is refused rather than floored, stops generation outright.
    """
    mapper = TypeMapper(
        "Acme",
        struct_prefixes=["Acme"],
        records={"AcmeDesc_st": _record("AcmeDesc_st")},
    )

    assert mapper.map(spelling) == "Acme_DescType"


def test_a_trailing_qualifier_does_not_hide_a_pointee_either():
    """``map_pointee`` strips the pointer, so it has the same exposure."""
    mapper = TypeMapper("Acme", struct_prefixes=["Acme"])

    assert mapper.map_pointee("int * const") == "I32"
    assert mapper.map_pointee("int *") == "I32"
